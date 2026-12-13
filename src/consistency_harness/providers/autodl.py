"""AutoDL Hosted ComfyUI live-verified production adapter (`VideoProvider`).

Aligned 1:1 with `config/base_stack.yaml` and `docs/base_stack_verification.md`:
- Default workflow: `minimax_h3_zm_u24` (`H3多图多音频生视频(升级画质)`).
- Fast edition (`高速版`): `minimax_h3_zm_u08` (`H3多图多音频生视频(高速版)`) —
  invoked ONLY when `fast_mode=True` / `--fast` (or explicit `model="minimax_h3_zm_u08"`).
- Legacy `AUTODL_WORKFLOW_ID` env overrides in `~/.config/autodl/credentials.env`
  are explicitly IGNORED in favor of `config/base_stack.yaml`.
- Exact flat payload keys:
  - `prompt` (required, 1..20000 chars)
  - `ref_image_0`..`ref_image_8` (1..9 images, `ref_image_0` required, HTTP/HTTPS URLs)
  - `ref_audio_0`..`ref_audio_2` (0..3 audio clips, HTTP/HTTPS URLs)
  - `duration` (integer 1..15 seconds)
  - `resolution` (`480p竖` | `768p竖` | `480p横` | `768p横` | `480p(1:1)` | `768p(1:1)`)
  - `seed` (optional integer)
- Honest Capability Guard (ZERO silent drops or downgrades -> `CapabilityMismatchError`):
  - Rejects `0` or `>9` images, `>3` audios, duration outside `1..15` or non-integer,
    unsupported resolution (e.g. 1080p/4K), local files without configured `AssetHost`,
    and native `last_frame` lock requests unless caller explicitly acknowledges
    `allow_last_frame_fallback=True`.
- Anti-Duplicate Billing & Idempotency:
  - Atomically persists `pending` receipt BEFORE `POST`, persists `task_id` (`accepted`)
    BEFORE polling, marks `submission_unknown` on timeout/5xx (never blind-resubmits),
    normalizes poll status case-insensitively (`SUCCESS`/`completed`/`succeeded` vs
    `FAILED`/`failed`/`error`/`cancelled`), strips auth headers on cross-origin download,
    and downloads promptly before 24h result URL TTL expires.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from consistency_harness.config import BaseStackSpec, HarnessConfig
from consistency_harness.inspector.frame_sampler import probe_video
from consistency_harness.models import ProviderName, ReceiptStage, ShotStrategy
from consistency_harness.providers.base import (
    AssetHost,
    CapabilityMismatchError,
    ProviderConfigurationError,
    ProviderError,
    ReceiptLedger,
    StagedAsset,
    SubmissionUnknownError,
    VideoGenRequest,
    VideoGenResult,
    compute_request_digest,
    redact_secrets,
    resolve_dimensions,
)

AUTODL_DEFAULT_WORKFLOW_ID = "minimax_h3_zm_u24"
AUTODL_FAST_WORKFLOW_ID = "minimax_h3_zm_u08"

_IN_PROGRESS_STATUSES: frozenset[str] = frozenset(
    {"queued", "running", "pending", "processing", "submitted", "in_progress", ""}
)
_TERMINAL_SUCCESS_STATUSES: frozenset[str] = frozenset({"success", "completed", "succeeded"})
_TERMINAL_FAILURE_STATUSES: frozenset[str] = frozenset({"failed", "error", "cancelled", "canceled"})

_PORTRAIT_ASPECTS: frozenset[str] = frozenset({"9:16", "3:4", "4:5", "2:3"})
_LANDSCAPE_ASPECTS: frozenset[str] = frozenset({"16:9", "4:3", "3:2"})
_SQUARE_ASPECTS: frozenset[str] = frozenset({"1:1"})

_RESOLUTION_DIMENSIONS: dict[str, tuple[int, int]] = {
    "480p竖": (480, 854),
    "768p竖": (768, 1366),
    "480p横": (854, 480),
    "768p横": (1366, 768),
    "480p(1:1)": (480, 480),
    "768p(1:1)": (768, 768),
}


def resolve_autodl_workflow_id(
    request: VideoGenRequest,
    config: HarnessConfig | None = None,
) -> str:
    """Resolve `minimax_h3_zm_u24` (default) vs `minimax_h3_zm_u08` (ONLY when fast_mode=True)."""
    spec = config.base_stack if config is not None else BaseStackSpec()
    default_wf = spec.autodl_default_workflow_id
    fast_wf = spec.autodl_fast_workflow_id

    explicit_model = (request.model or "").strip()
    is_fast = bool(
        request.fast_mode
        or request.metadata.get("fast_mode")
        or (config is not None and (config.fast_mode or config.autodl.fast_mode))
        or (bool(fast_wf) and explicit_model == fast_wf)
    )
    if explicit_model and explicit_model not in {default_wf, fast_wf}:
        # Only u24 / u08 are authorized live-verified video workflows in base_stack.yaml
        if explicit_model in {"auto", "autodl", "autodl_comfyui"}:
            return spec.workflow(is_fast)
        raise CapabilityMismatchError(
            f"Unsupported AutoDL workflow_id '{explicit_model}'. "
            f"Authorized workflows are '{default_wf}' (default) and '{fast_wf}' (高速版/fast_mode only).",
            provider=ProviderName.AUTODL.value,
        )
    return spec.workflow(is_fast)


def map_autodl_resolution(
    resolution: str,
    aspect_ratio: str = "9:16",
    *,
    allowed_values: list[str] | None = None,
) -> str:
    """Map `(resolution, aspect_ratio)` to exact AutoDL Chinese enum without silent downgrade."""
    allowed = set(allowed_values or _RESOLUTION_DIMENSIONS.keys())
    raw_res = (resolution or "768p").strip()

    if raw_res in allowed:
        return raw_res

    res_low = raw_res.lower()
    if res_low not in {"480p", "768p"}:
        raise CapabilityMismatchError(
            f"The selected workflow supports only 480p and 768p resolutions ({sorted(allowed)}), "
            f"not '{resolution}'. Refusing to silently downgrade resolution.",
            provider=ProviderName.AUTODL.value,
        )

    ar = (aspect_ratio or "9:16").strip()
    if ar in _PORTRAIT_ASPECTS:
        mapped = f"{res_low}竖"
    elif ar in _LANDSCAPE_ASPECTS:
        mapped = f"{res_low}横"
    elif ar in _SQUARE_ASPECTS:
        mapped = f"{res_low}(1:1)"
    else:
        raise CapabilityMismatchError(
            f"The selected workflow does not support aspect_ratio='{aspect_ratio}'. "
            f"Allowed resolutions: {sorted(allowed)}.",
            provider=ProviderName.AUTODL.value,
        )

    if mapped not in allowed:
        raise CapabilityMismatchError(
            f"Mapped AutoDL resolution '{mapped}' is not in allowed schema values {sorted(allowed)}.",
            provider=ProviderName.AUTODL.value,
        )
    return mapped


def estimate_autodl_video_cost_cny(
    duration_sec: float,
    resolution: str = "768p",
    *,
    peak: bool = True,
    base_stack: BaseStackSpec | None = None,
) -> float:
    """Estimate AutoDL ComfyUI video generation cost in CNY from `config/base_stack.yaml`."""
    spec = base_stack or BaseStackSpec()
    tier = "480p" if "480" in str(resolution).lower() else "768p"
    tier_prices = spec.autodl_pricing_cny_per_sec.get(
        tier,
        {"peak_08_00_to_24_00": 0.050, "offpeak_00_00_to_08_00": 0.040},
    )
    rate = float(
        tier_prices["peak_08_00_to_24_00"]
        if peak
        else tier_prices["offpeak_00_00_to_08_00"]
    )
    return round(max(0.0, float(duration_sec)) * rate, 4)


def _is_http_url(value: str) -> bool:
    parsed = urlparse(value.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _resolve_media_url(
    item: Path | str,
    *,
    media_kind: str,
    asset_host: AssetHost | None,
    staged_records: list[StagedAsset],
) -> str:
    raw = str(item).strip()
    if _is_http_url(raw):
        return raw
    if raw.startswith("data:"):
        raise CapabilityMismatchError(
            f"AutoDL {media_kind} inputs require reachable HTTP/HTTPS URLs (Base64 Data URIs are unsupported). "
            "Configure an AssetHost (e.g. R2 uploader) or pass public HTTPS URLs.",
            provider=ProviderName.AUTODL.value,
        )
    local_path = Path(raw)
    if not local_path.is_file():
        raise FileNotFoundError(f"AutoDL {media_kind} file not found: {local_path}")
    if asset_host is None:
        raise CapabilityMismatchError(
            f"AutoDL {media_kind} input '{local_path.name}' is a local file, but AutoDL Hosted ComfyUI "
            "requires publicly reachable HTTP/HTTPS URLs and no AssetHost is configured. "
            "Configure R2/presigned-URL staging or supply HTTPS reference URLs (refusing to pass local paths or silently drop).",
            provider=ProviderName.AUTODL.value,
        )
    staged = asset_host.stage_file(local_path)
    if not _is_http_url(staged.url):
        raise CapabilityMismatchError(
            f"AssetHost returned non-HTTP(S) URL for '{local_path.name}': {staged.url!r}",
            provider=ProviderName.AUTODL.value,
        )
    staged_records.append(staged)
    return staged.url


def build_autodl_video_payload(
    request: VideoGenRequest,
    *,
    base_stack: BaseStackSpec | None = None,
    asset_host: AssetHost | None = None,
) -> tuple[dict[str, Any], list[StagedAsset], dict[str, Any]]:
    """Build exact flat AutoDL ComfyUI JSON payload with strict zero-silent-drop capability checks.

    Returns `(payload, staged_assets, diagnostics)`.
    """
    spec = base_stack or BaseStackSpec()
    staged_assets: list[StagedAsset] = []
    diagnostics: dict[str, Any] = {"last_frame_fallback_used": False}

    # 1. Prompt validation (1..20000 chars)
    prompt_text = (request.prompt or "").strip()
    if request.negative_prompt:
        prompt_text = f"{prompt_text}\nNegative constraints: {request.negative_prompt.strip()}"
    if not (1 <= len(prompt_text) <= 20000):
        raise CapabilityMismatchError(
            f"AutoDL prompt length must be 1..20000 chars (got {len(prompt_text)}).",
            provider=ProviderName.AUTODL.value,
        )

    # 2. Honest last_frame capability check (u24/u08 have NO native last_frame slot!)
    wants_last_frame = request.last_frame_path is not None
    allow_last_fallback = bool(
        request.allow_last_frame_fallback or request.metadata.get("allow_last_frame_fallback", False)
    )
    if wants_last_frame and not allow_last_fallback:
        raise CapabilityMismatchError(
            "The selected AutoDL-compatible workflow does NOT expose a native "
            "last_frame / end-frame lock parameter (honest capability diff per config/base_stack.yaml). "
            "Either set allow_last_frame_fallback=True to explicitly pass the end keyframe as an "
            "additional ref_image_* slot, or use local_composite / L5 hybrid assembly.",
            provider=ProviderName.AUTODL.value,
        )

    # 3. Reference Images (1..9, flat ref_image_0..8, HTTP/HTTPS URLs ONLY)
    raw_images: list[Path | str] = []
    seen_img_keys: set[str] = set()

    def _add_img(candidate: Path | str | None) -> None:
        if candidate is None:
            return
        k = str(candidate).strip()
        if not k or k in seen_img_keys:
            return
        seen_img_keys.add(k)
        raw_images.append(candidate)

    for u in request.reference_image_urls:
        _add_img(u)
    _add_img(request.first_frame_path)
    for p in request.reference_image_paths:
        _add_img(p)
    if wants_last_frame and allow_last_fallback:
        _add_img(request.last_frame_path)
        diagnostics["last_frame_fallback_used"] = True

    if len(raw_images) < spec.autodl_min_ref_images:
        raise CapabilityMismatchError(
            f"AutoDL workflow requires at least {spec.autodl_min_ref_images} reference image "
            "(ref_image_0 is required), got 0.",
            provider=ProviderName.AUTODL.value,
        )
    if len(raw_images) > spec.autodl_max_ref_images:
        raise CapabilityMismatchError(
            f"AutoDL workflow supports at most {spec.autodl_max_ref_images} reference images "
            f"(ref_image_0..ref_image_{spec.autodl_max_ref_images - 1}), got {len(raw_images)}. "
            "Refusing to silently drop reference images.",
            provider=ProviderName.AUTODL.value,
        )

    resolved_image_urls = [
        _resolve_media_url(img, media_kind="ref_image", asset_host=asset_host, staged_records=staged_assets)
        for img in raw_images
    ]

    # 4. Reference Audios (0..3, flat ref_audio_0..2, HTTP/HTTPS URLs ONLY)
    raw_audios: list[Path | str] = []
    seen_aud_keys: set[str] = set()
    for a in [*request.audio_urls, *request.audio_paths]:
        k = str(a).strip()
        if k and k not in seen_aud_keys:
            seen_aud_keys.add(k)
            raw_audios.append(a)

    if len(raw_audios) > spec.autodl_max_ref_audios:
        raise CapabilityMismatchError(
            f"AutoDL workflow supports at most {spec.autodl_max_ref_audios} reference audio clips "
            f"(ref_audio_0..ref_audio_{spec.autodl_max_ref_audios - 1}), got {len(raw_audios)}. "
            "Refusing to silently drop audio clips.",
            provider=ProviderName.AUTODL.value,
        )

    resolved_audio_urls = [
        _resolve_media_url(aud, media_kind="ref_audio", asset_host=asset_host, staged_records=staged_assets)
        for aud in raw_audios
    ]

    # 5. Duration (strict integer seconds 1..15 — never silently clamp or truncate!)
    raw_dur = float(request.duration_sec)
    if not math.isfinite(raw_dur) or abs(raw_dur - round(raw_dur)) > 1e-6:
        raise CapabilityMismatchError(
            f"AutoDL duration must be an integer number of seconds in "
            f"[{spec.autodl_min_duration_sec}..{spec.autodl_max_duration_sec}], got {request.duration_sec!r}. "
            "Refusing to silently round/truncate duration.",
            provider=ProviderName.AUTODL.value,
        )
    duration_int = int(round(raw_dur))
    if not (spec.autodl_min_duration_sec <= duration_int <= spec.autodl_max_duration_sec):
        raise CapabilityMismatchError(
            f"AutoDL duration must be between {spec.autodl_min_duration_sec} and "
            f"{spec.autodl_max_duration_sec} seconds (got {duration_int}s). "
            "Split long scenes into multiple atomic shots rather than silently clamping.",
            provider=ProviderName.AUTODL.value,
        )

    # 6. Resolution (exact Chinese enum string — never silently downgrade!)
    mapped_res = map_autodl_resolution(
        request.resolution,
        request.aspect_ratio,
        allowed_values=spec.autodl_allowed_resolutions,
    )

    # Assemble flat payload matching verified AutoDL ComfyUI schema
    payload: dict[str, Any] = {
        "prompt": prompt_text,
        "duration": duration_int,
        "resolution": mapped_res,
    }
    for idx, url in enumerate(resolved_image_urls):
        payload[f"ref_image_{idx}"] = url
    for idx, url in enumerate(resolved_audio_urls):
        payload[f"ref_audio_{idx}"] = url
    if request.seed is not None:
        payload["seed"] = int(request.seed)

    diagnostics["ref_image_count"] = len(resolved_image_urls)
    diagnostics["ref_audio_count"] = len(resolved_audio_urls)
    diagnostics["mapped_resolution"] = mapped_res
    return (payload, staged_assets, diagnostics)


def _extract_autodl_result_url(body: dict[str, Any]) -> str | None:
    """Extract output video URL from `data.results[]` (object or string items)."""
    data = body.get("data")
    if isinstance(data, dict):
        results = data.get("results")
        if isinstance(results, list):
            for item in results:
                if isinstance(item, str) and item.startswith(("http://", "https://")):
                    return item
                if isinstance(item, dict):
                    url = item.get("url") or item.get("video_url") or item.get("file_url")
                    if isinstance(url, str) and url.startswith(("http://", "https://")):
                        return url
        for direct_key in ("url", "video_url", "output"):
            val = data.get(direct_key)
            if isinstance(val, str) and val.startswith(("http://", "https://")):
                return val
    top_results = body.get("results")
    if isinstance(top_results, list):
        for item in top_results:
            if isinstance(item, str) and item.startswith(("http://", "https://")):
                return item
            if isinstance(item, dict) and isinstance(item.get("url"), str):
                return item["url"]
    return None


def _extract_autodl_status(body: dict[str, Any]) -> str:
    data = body.get("data")
    if isinstance(data, dict) and data.get("status") is not None:
        return str(data["status"]).strip().lower()
    if body.get("status") is not None:
        return str(body["status"]).strip().lower()
    return ""


def _extract_autodl_task_id(body: dict[str, Any]) -> str | None:
    data = body.get("data")
    if isinstance(data, dict):
        for key in ("task_id", "id"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    for key in ("task_id", "id"):
        val = body.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


class AutoDLVideoProvider:
    """Live AutoDL Hosted ComfyUI video adapter implementing `VideoProvider`."""

    provider_name: ProviderName = ProviderName.AUTODL

    def __init__(
        self,
        config: HarnessConfig,
        *,
        ledger: ReceiptLedger | None = None,
        asset_host: AssetHost | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        poll_interval_sec: float | None = None,
        max_poll_wait_sec: float | None = None,
        cleanup_staged_assets: bool = True,
        timeout_sec: float = 120.0,
    ) -> None:
        self.config = config
        self.ledger = ledger or ReceiptLedger(config)
        self.asset_host = asset_host
        self._transport = transport
        self._external_client = client
        self._sleep = sleep_fn
        self.poll_interval_sec = max(
            float(config.base_stack.autodl_min_poll_interval_sec),
            float(
                poll_interval_sec
                if poll_interval_sec is not None
                else config.base_stack.autodl_min_poll_interval_sec
            ),
        )
        self.max_poll_wait_sec = float(
            max_poll_wait_sec
            if max_poll_wait_sec is not None
            else config.base_stack.autodl_max_poll_wait_sec
        )
        self.cleanup_staged_assets = bool(cleanup_staged_assets)
        self.timeout_sec = float(timeout_sec)

    @property
    def base_url(self) -> str:
        return self.config.autodl.base_url.rstrip("/")

    def _require_token(self) -> str:
        secret = self.config.autodl.api_key
        if secret is None or not secret.get_secret_value().strip():
            raise ProviderConfigurationError(
                "AutoDL ComfyUI token (AUTODL_COMFYUI_TOKEN in ~/.config/autodl/credentials.env) "
                "is not configured.",
                provider=ProviderName.AUTODL.value,
            )
        return secret.get_secret_value().strip()

    def _auth_headers(self, token: str) -> dict[str, str]:
        # Official AutoDL ComfyUI docs omit 'Bearer ' prefix; verified HTTP 200 live
        return {
            "Authorization": self.config.base_stack.authorization("video", token),
            "Content-Type": "application/json",
        }

    def _make_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        return httpx.Client(transport=self._transport, timeout=self.timeout_sec, follow_redirects=False)

    def _download_video_safely(self, client: httpx.Client, url: str, token: str, out_path: Path) -> None:
        base_host = urlparse(self.base_url).netloc.lower()
        current_url = url
        for _ in range(5):
            cur_host = urlparse(current_url).netloc.lower()
            headers = {"Authorization": self.config.base_stack.authorization("video", token)} if (cur_host and cur_host == base_host) else {}
            resp = client.get(current_url, headers=headers)
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    break
                current_url = loc
                continue
            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:300], [token])
                raise ProviderError(
                    f"AutoDL result download failed (HTTP {resp.status_code}; note 24h TTL): {safe_body}",
                    provider=ProviderName.AUTODL.value,
                    status_code=resp.status_code,
                    retryable=resp.status_code in (429, 502, 503, 504),
                )
            if not resp.content:
                raise ProviderError(
                    "AutoDL result video download returned empty content.",
                    provider=ProviderName.AUTODL.value,
                )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(resp.content)
            return

        raise ProviderError(
            "Too many redirects while downloading AutoDL video result.",
            provider=ProviderName.AUTODL.value,
        )

    def generate_video(self, request: VideoGenRequest) -> VideoGenResult:
        """Submit, persist `task_id` before polling, poll case-insensitively, and download video."""
        spec = self.config.base_stack
        workflow_id = resolve_autodl_workflow_id(request, self.config)

        # Validate capability limits & build flat wire payload BEFORE spending/submitting!
        # Enforce live guard BEFORE staging any assets to remote storage!
        self.config.check_hypihub_forbidden(ProviderName.AUTODL.value)
        self.config.require_channel_access("video")
        self.config.budget.require_live_allowed(ProviderName.AUTODL)
        self.config.validate_provider_allowed(ProviderName.AUTODL)

        token = self._require_token()

        # Resolve configured AssetHost only if available (don't pass an unconfigured host)
        effective_host = self.asset_host
        if effective_host is not None and hasattr(effective_host, "config"):
            r2_cfg = getattr(getattr(effective_host, "config", None), "r2", None)
            if r2_cfg is not None and not r2_cfg.configured:
                effective_host = None

        payload, staged_assets, diag = build_autodl_video_payload(
            request,
            base_stack=spec,
            asset_host=effective_host,
        )

        est_cost = estimate_autodl_video_cost_cny(
            duration_sec=payload["duration"],
            resolution=payload["resolution"],
            peak=True,
            base_stack=spec,
        )
        out_path = Path(request.output_path)

        digest = compute_request_digest(
            {
                "provider": ProviderName.AUTODL.value,
                "workflow_id": workflow_id,
                "route": spec.profile_digest,
                **payload,
            }
        )

        client = self._make_client()
        close_client = self._external_client is None
        try:
            rec, should_submit = self.ledger.pre_submit(
                provider=ProviderName.AUTODL,
                model=workflow_id,
                stage=ReceiptStage.VIDEO,
                request_digest=digest,
                estimated_cost_cny=est_cost,
                idempotency_key=request.idempotency_key,
                shot_id=request.resolved_shot_id(),
                candidate_id=request.candidate_id,
                attempt_number=request.attempt_number,
            )

            # Idempotent hit on previously succeeded clip
            if not should_submit and rec.state == "succeeded" and rec.output_path and Path(rec.output_path).is_file():
                w, h = _RESOLUTION_DIMENSIONS.get(
                    payload["resolution"],
                    resolve_dimensions(request.aspect_ratio, request.resolution),
                )
                return VideoGenResult(
                    video_path=Path(rec.output_path),
                    provider=ProviderName.AUTODL,
                    model=workflow_id,
                    duration_sec=float(payload["duration"]),
                    width=w,
                    height=h,
                    fps=float(request.fps),
                    cost_cny=rec.cost_cny,
                    receipt_id=rec.receipt_id,
                    external_task_id=rec.external_task_id,
                    remote_url=rec.remote_url,
                    metadata={
                        "idempotent_hit": True,
                        "workflow_id": workflow_id,
                        "resolution": payload["resolution"],
                        "result_url_ttl_hours": spec.autodl_result_url_ttl_hours,
                        **diag,
                    },
                )

            task_id = rec.external_task_id if (not should_submit and rec.state == "accepted") else None

            if task_id is None:
                submit_path = spec.autodl_submit_path.format(workflow_id=workflow_id)
                submit_url = f"{self.base_url}{submit_path}"
                try:
                    submit_resp = client.post(
                        submit_url,
                        headers=self._auth_headers(token),
                        json=payload,
                    )
                except httpx.HTTPError as exc:
                    safe_msg = redact_secrets(str(exc), [token])
                    self.ledger.mark_submission_unknown(rec.idempotency_key, error_message=safe_msg)
                    raise SubmissionUnknownError(
                        f"AutoDL submit outcome unknown (DO NOT blindly resubmit): {safe_msg}",
                        provider=ProviderName.AUTODL.value,
                        receipt_id=rec.receipt_id,
                    ) from exc

                if submit_resp.status_code >= 500:
                    safe_body = redact_secrets(submit_resp.text[:400], [token])
                    self.ledger.mark_submission_unknown(
                        rec.idempotency_key,
                        error_message=f"HTTP {submit_resp.status_code}: {safe_body}",
                    )
                    raise SubmissionUnknownError(
                        f"AutoDL submit returned HTTP {submit_resp.status_code} (outcome unknown — "
                        f"NEVER blindly resubmit): {safe_body}",
                        provider=ProviderName.AUTODL.value,
                        status_code=submit_resp.status_code,
                        receipt_id=rec.receipt_id,
                    )

                if submit_resp.status_code >= 400:
                    safe_body = redact_secrets(submit_resp.text[:400], [token])
                    self.ledger.mark_failed(
                        rec.idempotency_key,
                        error_message=f"HTTP {submit_resp.status_code}: {safe_body}",
                    )
                    raise ProviderError(
                        f"AutoDL submit rejected (HTTP {submit_resp.status_code}, workflow={workflow_id}): {safe_body}",
                        provider=ProviderName.AUTODL.value,
                        status_code=submit_resp.status_code,
                        retryable=submit_resp.status_code == 429,
                        receipt_id=rec.receipt_id,
                    )

                submit_body = submit_resp.json()
                task_id = _extract_autodl_task_id(submit_body)
                if not task_id:
                    safe_body = redact_secrets(str(submit_body)[:400], [token])
                    self.ledger.mark_failed(
                        rec.idempotency_key,
                        error_message=f"AutoDL response missing task_id: {safe_body}",
                    )
                    raise ProviderError(
                        f"AutoDL submit response missing data.task_id (workflow={workflow_id}): {safe_body}",
                        provider=ProviderName.AUTODL.value,
                        receipt_id=rec.receipt_id,
                    )

                # CRITICAL ANTI-DUPLICATE BILLING INVARIANT: persist task_id BEFORE polling!
                self.ledger.mark_accepted(rec.idempotency_key, external_task_id=task_id)

            # Poll result until terminal state
            poll_path = spec.autodl_poll_path.format(task_id=task_id)
            poll_url = f"{self.base_url}{poll_path}"
            waited = 0.0
            remote_video_url: str | None = None

            while True:
                try:
                    poll_resp = client.get(poll_url, headers={"Authorization": self.config.base_stack.authorization("video", token)})
                except httpx.HTTPError as exc:
                    safe_msg = redact_secrets(str(exc), [token])
                    raise ProviderError(
                        f"AutoDL poll network error (task_id={task_id}): {safe_msg}",
                        provider=ProviderName.AUTODL.value,
                        retryable=True,
                        receipt_id=rec.receipt_id,
                    ) from exc

                if poll_resp.status_code >= 400:
                    safe_body = redact_secrets(poll_resp.text[:400], [token])
                    raise ProviderError(
                        f"AutoDL poll failed (HTTP {poll_resp.status_code}, task_id={task_id}): {safe_body}",
                        provider=ProviderName.AUTODL.value,
                        status_code=poll_resp.status_code,
                        retryable=poll_resp.status_code in (429, 500, 502, 503, 504),
                        receipt_id=rec.receipt_id,
                    )

                poll_body = poll_resp.json()
                status = _extract_autodl_status(poll_body)

                if status in _TERMINAL_SUCCESS_STATUSES:
                    remote_video_url = _extract_autodl_result_url(poll_body)
                    if not remote_video_url:
                        self.ledger.mark_failed(
                            rec.idempotency_key,
                            error_message=f"Task {task_id} succeeded without result URL.",
                            external_task_id=task_id,
                        )
                        raise ProviderError(
                            f"AutoDL task '{task_id}' succeeded but returned no video URL in data.results.",
                            provider=ProviderName.AUTODL.value,
                            receipt_id=rec.receipt_id,
                        )
                    break

                if status in _TERMINAL_FAILURE_STATUSES:
                    data_obj = poll_body.get("data") if isinstance(poll_body.get("data"), dict) else {}
                    err_msg = str(
                        data_obj.get("error")
                        or data_obj.get("msg")
                        or poll_body.get("msg")
                        or poll_body.get("message")
                        or status
                    )
                    self.ledger.mark_failed(
                        rec.idempotency_key,
                        error_message=f"Task {task_id} failed ({status}): {err_msg}",
                        external_task_id=task_id,
                    )
                    raise ProviderError(
                        f"AutoDL task '{task_id}' failed (workflow={workflow_id}, status={status}): {err_msg}",
                        provider=ProviderName.AUTODL.value,
                        retryable=False,
                        receipt_id=rec.receipt_id,
                    )

                if waited >= self.max_poll_wait_sec:
                    raise ProviderError(
                        f"AutoDL task '{task_id}' still '{status or 'running'}' after {waited:.0f}s "
                        "(task_id persisted in receipt ledger for safe resume).",
                        provider=ProviderName.AUTODL.value,
                        retryable=True,
                        receipt_id=rec.receipt_id,
                    )

                self._sleep(self.poll_interval_sec)
                waited += self.poll_interval_sec

            # Prompt download (24h result URL TTL)
            assert remote_video_url is not None
            self._download_video_safely(client, remote_video_url, token, out_path)

            probed = probe_video(out_path)
            fallback_w, fallback_h = _RESOLUTION_DIMENSIONS.get(
                payload["resolution"],
                resolve_dimensions(request.aspect_ratio, request.resolution),
            )
            width = probed.width if probed.valid_stream and probed.width > 0 else fallback_w
            height = probed.height if probed.valid_stream and probed.height > 0 else fallback_h
            fps_out = probed.fps if probed.valid_stream and probed.fps > 0 else float(request.fps)
            dur_out = (
                probed.duration_sec
                if probed.valid_stream and probed.duration_sec > 0
                else float(payload["duration"])
            )

            self.ledger.mark_succeeded(
                rec.idempotency_key,
                cost_cny=est_cost,
                external_task_id=task_id,
                output_path=out_path,
                remote_url=remote_video_url,
            )

            return VideoGenResult(
                video_path=out_path,
                provider=ProviderName.AUTODL,
                model=workflow_id,
                duration_sec=dur_out,
                width=width,
                height=height,
                fps=fps_out,
                cost_cny=est_cost,
                receipt_id=rec.receipt_id,
                external_task_id=task_id,
                remote_url=remote_video_url,
                metadata={
                    "workflow_id": workflow_id,
                    "fast_mode": workflow_id == spec.autodl_fast_workflow_id,
                    "resolution": payload["resolution"],
                    "result_url_ttl_hours": spec.autodl_result_url_ttl_hours,
                    **diag,
                },
            )
        finally:
            if close_client:
                client.close()
            if self.cleanup_staged_assets and effective_host is not None:
                for staged in staged_assets:
                    if staged.cleanup_token:
                        try:
                            effective_host.cleanup(staged.cleanup_token)
                        except Exception:
                            pass


__all__ = [
    "AUTODL_DEFAULT_WORKFLOW_ID",
    "AUTODL_FAST_WORKFLOW_ID",
    "resolve_autodl_workflow_id",
    "map_autodl_resolution",
    "estimate_autodl_video_cost_cny",
    "build_autodl_video_payload",
    "AutoDLVideoProvider",
]
