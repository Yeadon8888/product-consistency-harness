"""Pluggable provider protocols, typed requests/results, and atomic ReceiptLedger.

Design invariants:
- Paid API calls are gated behind `HarnessConfig.budget.require_live_allowed(provider)`
  and `BudgetGuardConfig.check_budget(...)`.
- Every live call records an atomic pre-submit JSON receipt (`state="pending"`)
  BEFORE issuing network/subprocess work.
- A receipt in `state="submission_unknown"` (or an unresolved crashed `"pending"`)
  MUST NEVER be silently resubmitted; `SubmissionUnknownError` is raised instead.
- Secrets are never serialized into receipts, logs, or exception strings.
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence, runtime_checkable

from consistency_harness.config import (
    BudgetExceededError,
    HarnessConfig,
    HypiHubForbiddenError,
    LiveApiDisabledError,
    UnauthorizedProviderError,
)
from consistency_harness.models import (
    CameraMotion,
    Defect,
    ProductBible,
    ProviderName,
    ProviderReceipt,
    ReceiptStage,
    ReceiptState,
    RepairLevel,
    ShotSpec,
    ShotStrategy,
    VlmProviderName,
)

ReceiptLedgerState = Literal[
    "pending",
    "accepted",
    "succeeded",
    "failed",
    "submission_unknown",
]

# ---------------------------------------------------------------------------
# Provider Exceptions
# ---------------------------------------------------------------------------


class ProviderError(RuntimeError):
    """Base exception raised by media/VLM providers."""

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        retryable: bool = False,
        receipt_id: str | None = None,
    ) -> None:
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.receipt_id = receipt_id
        super().__init__(message)


class SubmissionUnknownError(ProviderError):
    """Raised when a paid submission outcome is uncertain and must NOT be retried."""


class DuplicateSubmissionError(ProviderError):
    """Raised when an idempotency key conflicts with an existing ledger entry."""


class ProviderConfigurationError(ProviderError):
    """Raised when a provider lacks required credentials, config, or binary."""


class UnsupportedModelError(ProviderError):
    """Raised when a requested model ID is withdrawn or unsupported."""


class CapabilityMismatchError(ProviderError):
    """Raised when a request violates a provider's live-verified capability schema (zero silent drops)."""


# ---------------------------------------------------------------------------
# Typed Request / Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class StagedAsset:
    """Publicly accessible ephemeral asset hosted for remote video APIs."""

    url: str
    local_path: str | None = None
    cleanup_token: str | None = None
    object_key: str | None = None
    content_md5: str | None = None
    provider: str = "r2"
    cached: bool = False


@dataclass
class ImageGenRequest:
    """Request payload for Stage 3 keyframe / canonical image generation."""

    prompt: str
    output_path: Path | str
    model: str | None = None
    negative_prompt: str = ""
    reference_image_paths: list[Path | str] = field(default_factory=list)
    aspect_ratio: str = "9:16"
    resolution: str = "2K"
    size: str | None = None
    seed: int | None = None
    product_bible: ProductBible | None = None
    shot: ShotSpec | None = None
    shot_id: str | None = None
    candidate_id: str | None = None
    attempt_number: int = 1
    repair_level: RepairLevel | str | None = None
    defect_scenario: str | None = None
    keyframe_role: str = "start"
    idempotency_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_shot_id(self) -> str | None:
        if self.shot_id:
            return self.shot_id
        if self.shot is not None:
            return self.shot.shot_id
        return None


@dataclass
class ImageGenResult:
    """Result from keyframe / canonical image generation."""

    image_path: Path
    provider: ProviderName
    model: str
    width: int
    height: int
    cost_cny: float = 0.0
    receipt_id: str | None = None
    external_task_id: str | None = None
    mime_type: str = "image/png"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class VideoGenRequest:
    """Request payload for Stage 4 shot video generation."""

    prompt: str
    output_path: Path | str
    model: str | None = None
    negative_prompt: str = ""
    strategy: ShotStrategy | str = ShotStrategy.FIRST_LAST_FRAME_LOCK
    duration_sec: float = 5.0
    aspect_ratio: str = "9:16"
    resolution: str = "768p"
    fps: int = 24
    camera_motion: CameraMotion | str = CameraMotion.MICRO_PUSH
    motion_amplitude: float = 0.25
    first_frame_path: Path | str | None = None
    last_frame_path: Path | str | None = None
    reference_image_paths: list[Path | str] = field(default_factory=list)
    reference_image_urls: list[str] = field(default_factory=list)
    reference_video_urls: list[str] = field(default_factory=list)
    audio_urls: list[str] = field(default_factory=list)
    audio_paths: list[Path | str] = field(default_factory=list)
    background_image_path: Path | str | None = None
    alpha_cutout_path: Path | str | None = None
    seed: int | None = None
    watermark: bool = False
    fast_mode: bool = False
    allow_last_frame_fallback: bool = False
    product_bible: ProductBible | None = None
    shot: ShotSpec | None = None
    shot_id: str | None = None
    candidate_id: str | None = None
    attempt_number: int = 1
    repair_level: RepairLevel | str | None = None
    defect_scenario: str | None = None
    idempotency_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_shot_id(self) -> str | None:
        if self.shot_id:
            return self.shot_id
        if self.shot is not None:
            return self.shot.shot_id
        return None


@dataclass
class VideoGenResult:
    """Result from video generation or local composite rendering."""

    video_path: Path
    provider: ProviderName
    model: str
    duration_sec: float
    width: int
    height: int
    fps: float = 24.0
    cost_cny: float = 0.0
    receipt_id: str | None = None
    external_task_id: str | None = None
    remote_url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class VLMAuditRequest:
    """Request payload for Layer C side-by-side VLM visual consistency audit."""

    prompt: str
    reference_image_paths: list[Path | str] = field(default_factory=list)
    candidate_image_paths: list[Path | str] = field(default_factory=list)
    video_path: Path | str | None = None
    video_url: str | None = None
    model: str | None = None
    product_bible: ProductBible | None = None
    shot: ShotSpec | None = None
    shot_id: str | None = None
    candidate_id: str | None = None
    artifact_type: str = "video_shot"
    max_tokens: int = 2048
    rubric_version: str = "1.0"
    idempotency_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_shot_id(self) -> str | None:
        if self.shot_id:
            return self.shot_id
        if self.shot is not None:
            return self.shot.shot_id
        return None


@dataclass
class VLMAuditResult:
    """Structured VLM audit findings and per-dimension consistency scores."""

    provider: VlmProviderName
    model: str
    summary: str
    dimension_scores: dict[str, float] = field(default_factory=dict)
    defects: list[Defect] = field(default_factory=list)
    raw_text: str = ""
    raw_json: dict[str, Any] | None = None
    cost_cny: float = 0.0
    frames_inspected: int = 0
    rubric_version: str = "1.0"
    receipt_id: str | None = None
    finish_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# Ergonomic aliases matching docs/architecture.md
ImageResult = ImageGenResult
VideoResult = VideoGenResult
VLMAuditRaw = VLMAuditResult


# ---------------------------------------------------------------------------
# Pluggable Provider Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class ImageProvider(Protocol):
    provider_name: ProviderName

    def generate_keyframe(self, request: ImageGenRequest) -> ImageGenResult:
        """Generate a keyframe or canonical reference image."""


@runtime_checkable
class VideoProvider(Protocol):
    provider_name: ProviderName

    def generate_video(self, request: VideoGenRequest) -> VideoGenResult:
        """Generate or composite a shot video clip."""


@runtime_checkable
class VLMProvider(Protocol):
    provider_name: VlmProviderName

    def audit_visual(self, request: VLMAuditRequest) -> VLMAuditResult:
        """Audit candidate frames/video side-by-side against canonical references."""


@runtime_checkable
class AssetHost(Protocol):
    def stage_file(
        self,
        local_path: Path | str,
        *,
        key_prefix: str | None = None,
    ) -> StagedAsset:
        """Upload a local media file to an ephemeral public URL."""

    def cleanup(self, cleanup_token: str) -> bool:
        """Delete a previously staged ephemeral asset if supported."""


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def compute_request_digest(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint for a request dictionary."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_idempotency_key(
    *,
    provider: ProviderName | str,
    model: str,
    stage: ReceiptStage | str,
    request_digest: str,
    shot_id: str | None = None,
    candidate_id: str | None = None,
    attempt_number: int = 1,
) -> str:
    """Create a schema-valid ASCII idempotency key (8..128 chars)."""
    parts = [
        str(provider),
        str(stage),
        shot_id or "global",
        candidate_id or f"a{attempt_number}",
        re.sub(r"[^a-zA-Z0-9_-]+", "-", model)[:24],
        request_digest[:16],
    ]
    key = "_".join(p for p in parts if p)
    key = re.sub(r"[^a-zA-Z0-9_.:-]+", "_", key)[:120]
    if len(key) < 8:
        key = f"idem_{request_digest[:16]}"
    return key


def resolve_dimensions(
    aspect_ratio: str = "9:16",
    resolution: str = "768p",
    size: str | None = None,
) -> tuple[int, int]:
    """Resolve even-valued `(width, height)` dimensions suitable for H.264 `yuv420p`."""
    if size:
        m = re.match(r"^\s*(\d+)\s*[xX*]\s*(\d+)\s*$", size)
        if m:
            w, h = int(m.group(1)), int(m.group(2))
            return (_make_even(max(64, w)), _make_even(max(64, h)))

    res_key = (resolution or "768p").strip().lower()
    short_side_map = {
        "480p": 480,
        "720p": 720,
        "768p": 768,
        "960p": 960,
        "1080p": 1080,
        "1k": 1024,
        "2k": 1536,
        "4k": 2160,
    }
    short_side = short_side_map.get(res_key, 768)

    ar = (aspect_ratio or "9:16").strip()
    ratio_map = {
        "9:16": (9, 16),
        "16:9": (16, 9),
        "1:1": (1, 1),
        "4:5": (4, 5),
        "3:4": (3, 4),
        "4:3": (4, 3),
        "2:3": (2, 3),
        "3:2": (3, 2),
    }
    rw, rh = ratio_map.get(ar, (9, 16))
    if rw <= rh:
        width = short_side
        height = int(round(short_side * rh / rw))
    else:
        height = short_side
        width = int(round(short_side * rw / rh))
    return (_make_even(max(64, width)), _make_even(max(64, height)))


def _make_even(n: int) -> int:
    return n if n % 2 == 0 else n + 1


def image_file_to_data_uri(path: Path | str) -> str:
    """Encode a local image file as a single-line `data:image/...;base64,...` URI."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    raw = file_path.read_bytes()
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        mime = mimetypes.guess_type(str(file_path))[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def video_file_to_data_uri(
    path: Path | str,
    *,
    max_bytes: int = 20 * 1024 * 1024,
) -> str:
    """Encode a local MP4 video file as `data:video/mp4;base64,...`, enforcing size and MP4 header."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Video file not found: {file_path}")
    size = file_path.stat().st_size
    if size <= 0 or size > max_bytes:
        raise ValueError(
            f"Video file size {size} bytes exceeds allowed inline limit ({max_bytes} bytes)."
        )
    raw = file_path.read_bytes()
    if len(raw) < 12 or raw[4:8] != b"ftyp":
        raise ValueError(f"File is not a valid MP4 container (missing ftyp box): {file_path}")
    return f"data:video/mp4;base64,{base64.b64encode(raw).decode('ascii')}"


def redact_secrets(text: str, secrets: Sequence[str | None]) -> str:
    """Scrub secret strings from text before raising errors or writing diagnostics."""
    result = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            result = result.replace(secret, "[REDACTED]")
    return result


def enforce_live_api_guard(config: HarnessConfig, provider: ProviderName | str) -> None:
    """Enforce HypiHub ban, live API authorization, and base-stack allowlist."""
    if hasattr(config, "check_hypihub_forbidden") and callable(
        getattr(config, "check_hypihub_forbidden")
    ):
        config.check_hypihub_forbidden(str(provider))
    if hasattr(config, "require_live_api") and callable(getattr(config, "require_live_api")):
        getattr(config, "require_live_api")(provider)
    config.budget.require_live_allowed(provider)
    if hasattr(config, "validate_provider_allowed") and callable(
        getattr(config, "validate_provider_allowed")
    ):
        config.validate_provider_allowed(provider)


# ---------------------------------------------------------------------------
# Atomic Pre-Submit ReceiptLedger
# ---------------------------------------------------------------------------

_SHOT_ID_RE = re.compile(r"^shot_[0-9]{2,3}(_[a-z0-9]+)?$")
_RECEIPT_ID_RE = re.compile(r"^rcpt_[a-zA-Z0-9_-]{3,63}$")


@dataclass
class LedgerReceipt:
    """Single atomic receipt record tracked in `ReceiptLedger`."""

    receipt_id: str
    idempotency_key: str
    request_digest: str
    provider: str
    model: str
    stage: str
    state: ReceiptLedgerState
    shot_id: str | None = None
    candidate_id: str | None = None
    external_task_id: str | None = None
    estimated_cost_cny: float = 0.0
    cost_cny: float = 0.0
    output_path: str | None = None
    remote_url: str | None = None
    error_message: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_provider_receipt(self) -> ProviderReceipt:
        """Convert to a schema-valid `models.ProviderReceipt` for `IterationState`."""
        state_map = {
            "pending": ReceiptState.PENDING,
            "accepted": ReceiptState.ACCEPTED,
            "succeeded": ReceiptState.COMPLETED,
            "completed": ReceiptState.COMPLETED,
            "failed": ReceiptState.FAILED,
            "submission_unknown": ReceiptState.SUBMISSION_UNKNOWN,
        }
        valid_shot_id = (
            self.shot_id if self.shot_id and _SHOT_ID_RE.match(self.shot_id) else None
        )
        rid = self.receipt_id
        if not _RECEIPT_ID_RE.match(rid):
            rid = f"rcpt_{hashlib.sha256(rid.encode()).hexdigest()[:16]}"
        return ProviderReceipt(
            receipt_id=rid,
            idempotency_key=self.idempotency_key[:128],
            provider=ProviderName(self.provider),
            model=self.model or "unknown",
            stage=ReceiptStage(self.stage),
            shot_id=valid_shot_id,
            candidate_id=self.candidate_id,
            external_task_id=self.external_task_id,
            state=state_map[self.state],
            cost_cny=max(0.0, float(self.cost_cny)),
            created_at=datetime.fromisoformat(self.created_at.replace("Z", "+00:00")),
            updated_at=datetime.fromisoformat(self.updated_at.replace("Z", "+00:00")),
        )


class ReceiptLedger:
    """Atomic file-backed pre-submit idempotency and budget ledger.

    Lifecycle for any paid provider call:
      1. `record, should_submit = ledger.pre_submit(...)`
         - Blocks live providers when `allow_live_apis=False` or `dry_run=True`.
         - Refuses resubmission of `submission_unknown` or crashed `pending` tasks.
         - Returns `(existing, False)` on idempotent `succeeded` or `accepted` hits.
         - Enforces `BudgetGuardConfig.max_total_spend_cny` conservatively.
         - Atomically writes `state="pending"` to disk BEFORE network/subprocess I/O.
      2. If async task submitted -> `ledger.mark_accepted(key, external_task_id=...)`.
      3. If submission outcome is uncertain (timeout / connection drop) ->
         `ledger.mark_submission_unknown(key, error_message=...)`.
      4. On completion -> `ledger.mark_succeeded(key, cost_cny=..., output_path=...)`.
      5. On confirmed server rejection (e.g. HTTP 400/422 or terminal task failure) ->
         `ledger.mark_failed(key, error_message=...)`.
    """

    def __init__(
        self,
        config: HarnessConfig,
        ledger_path: Path | str | None = None,
    ) -> None:
        self.config = config
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self._records: dict[str, LedgerReceipt] = {}
        if self.ledger_path is not None and self.ledger_path.is_file():
            self._load()

    def _load(self) -> None:
        assert self.ledger_path is not None
        raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        entries = raw.get("receipts", []) if isinstance(raw, dict) else []
        for entry in entries:
            if not isinstance(entry, dict) or "idempotency_key" not in entry:
                continue
            rec = LedgerReceipt(
                receipt_id=str(entry["receipt_id"]),
                idempotency_key=str(entry["idempotency_key"]),
                request_digest=str(entry.get("request_digest", "")),
                provider=str(entry["provider"]),
                model=str(entry["model"]),
                stage=str(entry["stage"]),
                state=entry["state"],
                shot_id=entry.get("shot_id"),
                candidate_id=entry.get("candidate_id"),
                external_task_id=entry.get("external_task_id"),
                estimated_cost_cny=float(entry.get("estimated_cost_cny", 0.0)),
                cost_cny=float(entry.get("cost_cny", 0.0)),
                output_path=entry.get("output_path"),
                remote_url=entry.get("remote_url"),
                error_message=entry.get("error_message"),
                created_at=str(entry.get("created_at", utc_now_iso())),
                updated_at=str(entry.get("updated_at", utc_now_iso())),
            )
            self._records[rec.idempotency_key] = rec

    def _save_atomic(self) -> None:
        if self.ledger_path is None:
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0.0",
            "updated_at": utc_now_iso(),
            "spent_cny": round(self.spent_cny, 6),
            "receipts": [asdict(rec) for rec in self._records.values()],
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.ledger_path.name}.",
            dir=str(self.ledger_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.ledger_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    @property
    def spent_cny(self) -> float:
        """Conservative total CNY spent + committed across active/unknown receipts."""
        total = 0.0
        for rec in self._records.values():
            if rec.state == "succeeded":
                total += rec.cost_cny
            elif rec.state in ("pending", "accepted", "submission_unknown"):
                total += max(rec.cost_cny, rec.estimated_cost_cny)
            elif rec.state == "failed":
                total += rec.cost_cny
        return round(total, 6)

    @property
    def remaining_cny(self) -> float:
        return max(0.0, round(self.config.budget.max_total_spend_cny - self.spent_cny, 6))

    def get(self, idempotency_key: str) -> LedgerReceipt | None:
        return self._records.get(idempotency_key)

    def all_records(self) -> list[LedgerReceipt]:
        return list(self._records.values())

    def to_provider_receipts(self) -> list[ProviderReceipt]:
        return [rec.to_provider_receipt() for rec in self._records.values()]

    def pre_submit(
        self,
        *,
        provider: ProviderName | str,
        model: str,
        stage: ReceiptStage | str,
        request_digest: str,
        estimated_cost_cny: float,
        idempotency_key: str | None = None,
        shot_id: str | None = None,
        candidate_id: str | None = None,
        attempt_number: int = 1,
        allow_retry_failed: bool = False,
    ) -> tuple[LedgerReceipt, bool]:
        """Validate live guard, idempotency, and budget, then atomically persist `pending`.

        Returns:
            `(receipt, should_submit)` where `should_submit=False` indicates the task
            was already `accepted` (resume polling) or `succeeded` (idempotent hit).

        Raises:
            LiveApiDisabledError: When calling a non-local provider with live APIs disabled.
            SubmissionUnknownError: When an existing receipt is `submission_unknown` or
                an unresolved crashed `pending`.
            DuplicateSubmissionError: When an idempotency key collides with a different
                request digest or an already-failed attempt without a fresh key.
            BudgetExceededError: When `spent_cny + estimated_cost_cny > max_total_spend_cny`.
        """
        provider_enum = ProviderName(provider)
        stage_enum = ReceiptStage(stage)
        enforce_live_api_guard(self.config, provider_enum)

        key = idempotency_key or build_idempotency_key(
            provider=provider_enum,
            model=model,
            stage=stage_enum,
            request_digest=request_digest,
            shot_id=shot_id,
            candidate_id=candidate_id,
            attempt_number=attempt_number,
        )

        existing = self._records.get(key)
        if existing is not None:
            if existing.state == "submission_unknown":
                raise SubmissionUnknownError(
                    f"Refusing to resubmit idempotency_key='{key}' (receipt '{existing.receipt_id}'): "
                    "previous submission outcome is 'submission_unknown'. Inspect provider logs "
                    "or task history before creating a new request.",
                    provider=provider_enum.value,
                    receipt_id=existing.receipt_id,
                )
            if existing.state == "pending":
                raise SubmissionUnknownError(
                    f"Refusing to resubmit idempotency_key='{key}' (receipt '{existing.receipt_id}'): "
                    "receipt is still in 'pending' state from an interrupted run. Verify upstream "
                    "status before retrying.",
                    provider=provider_enum.value,
                    receipt_id=existing.receipt_id,
                )
            if existing.request_digest and existing.request_digest != request_digest:
                raise DuplicateSubmissionError(
                    f"Idempotency key '{key}' already belongs to a different request digest "
                    f"({existing.request_digest[:12]} != {request_digest[:12]}).",
                    provider=provider_enum.value,
                    receipt_id=existing.receipt_id,
                )
            if existing.state == "succeeded":
                return (existing, False)
            if existing.state == "accepted":
                return (existing, False)
            if existing.state == "failed" and not allow_retry_failed:
                raise DuplicateSubmissionError(
                    f"Previous attempt for idempotency_key='{key}' failed ({existing.error_message}). "
                    "Supply a fresh idempotency_key or set allow_retry_failed=True to retry.",
                    provider=provider_enum.value,
                    receipt_id=existing.receipt_id,
                )

        # Budget guard (even local ¥0 providers pass trivially with estimated_cost_cny=0)
        self.config.budget.check_budget(self.spent_cny, max(0.0, float(estimated_cost_cny)))

        now = utc_now_iso()
        receipt_id = (
            existing.receipt_id
            if existing is not None
            else f"rcpt_{uuid.uuid4().hex[:16]}"
        )
        rec = LedgerReceipt(
            receipt_id=receipt_id,
            idempotency_key=key,
            request_digest=request_digest,
            provider=provider_enum.value,
            model=model,
            stage=stage_enum.value,
            state="pending",
            shot_id=shot_id,
            candidate_id=candidate_id,
            estimated_cost_cny=max(0.0, float(estimated_cost_cny)),
            cost_cny=0.0,
            created_at=existing.created_at if existing is not None else now,
            updated_at=now,
        )
        self._records[key] = rec
        self._save_atomic()
        return (rec, True)

    def mark_accepted(
        self,
        idempotency_key: str,
        *,
        external_task_id: str,
        estimated_cost_cny: float | None = None,
    ) -> LedgerReceipt:
        rec = self._require_record(idempotency_key)
        rec.state = "accepted"
        rec.external_task_id = external_task_id
        if estimated_cost_cny is not None:
            rec.estimated_cost_cny = max(0.0, float(estimated_cost_cny))
        rec.updated_at = utc_now_iso()
        self._save_atomic()
        return rec

    def mark_succeeded(
        self,
        idempotency_key: str,
        *,
        cost_cny: float | None = None,
        external_task_id: str | None = None,
        output_path: Path | str | None = None,
        remote_url: str | None = None,
    ) -> LedgerReceipt:
        rec = self._require_record(idempotency_key)
        rec.state = "succeeded"
        rec.cost_cny = max(
            0.0,
            float(cost_cny if cost_cny is not None else rec.estimated_cost_cny),
        )
        if external_task_id is not None:
            rec.external_task_id = external_task_id
        if output_path is not None:
            rec.output_path = str(output_path)
        if remote_url is not None:
            rec.remote_url = remote_url
        rec.error_message = None
        rec.updated_at = utc_now_iso()
        self._save_atomic()
        return rec

    def mark_failed(
        self,
        idempotency_key: str,
        *,
        error_message: str,
        cost_cny: float = 0.0,
        external_task_id: str | None = None,
    ) -> LedgerReceipt:
        rec = self._require_record(idempotency_key)
        rec.state = "failed"
        rec.error_message = error_message[:1000]
        rec.cost_cny = max(0.0, float(cost_cny))
        if external_task_id is not None:
            rec.external_task_id = external_task_id
        rec.updated_at = utc_now_iso()
        self._save_atomic()
        return rec

    def mark_submission_unknown(
        self,
        idempotency_key: str,
        *,
        error_message: str,
    ) -> LedgerReceipt:
        rec = self._require_record(idempotency_key)
        rec.state = "submission_unknown"
        rec.error_message = error_message[:1000]
        rec.updated_at = utc_now_iso()
        self._save_atomic()
        return rec

    def _require_record(self, idempotency_key: str) -> LedgerReceipt:
        rec = self._records.get(idempotency_key)
        if rec is None:
            raise KeyError(f"Unknown receipt idempotency_key: {idempotency_key!r}")
        return rec


__all__ = [
    "BudgetExceededError",
    "HypiHubForbiddenError",
    "LiveApiDisabledError",
    "UnauthorizedProviderError",
    "CapabilityMismatchError",
    "ProviderError",
    "SubmissionUnknownError",
    "DuplicateSubmissionError",
    "ProviderConfigurationError",
    "UnsupportedModelError",
    "ReceiptLedgerState",
    "StagedAsset",
    "ImageGenRequest",
    "ImageGenResult",
    "ImageResult",
    "VideoGenRequest",
    "VideoGenResult",
    "VideoResult",
    "VLMAuditRequest",
    "VLMAuditResult",
    "VLMAuditRaw",
    "ImageProvider",
    "VideoProvider",
    "VLMProvider",
    "AssetHost",
    "LedgerReceipt",
    "ReceiptLedger",
    "utc_now_iso",
    "compute_request_digest",
    "build_idempotency_key",
    "resolve_dimensions",
    "image_file_to_data_uri",
    "video_file_to_data_uri",
    "redact_secrets",
    "enforce_live_api_guard",
]
