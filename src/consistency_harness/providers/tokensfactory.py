"""TokensFactory production adapter (Video, Sync Image, Multimodal VLM, TTS).

Strictly adheres to `docs/local_capabilities.md` and `tokensfactory-media` API contracts:
- Blocks withdrawn model IDs immediately (`veo-3-1`, `veo-omni-flash`, `nano-banana-pro`,
  `nano-banana-2_sync`, `nano-banana-pro_sync`, `seedance2.0-900`).
- Enforces `allow_live_apis=True`, `BudgetGuardConfig`, atomic pre-submit `ReceiptLedger`,
  and NEVER silently resubmits `submission_unknown` tasks.
- Enforces `>= 20s` video task polling interval (`GET /v1/videos/{task_id}`).
- NEVER forwards TokensFactory Bearer tokens to third-party media download domains or
  cross-origin redirects.
- Uses string `video_url` (never nested dict) for `gemini-3.8-flash` / `gemini-4-hydrogen`
  video audits and rejects Low text-only variants for media analysis.
"""

from __future__ import annotations

import base64
import json
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit

import httpx
from PIL import Image

from consistency_harness.config import HarnessConfig
from consistency_harness.models import (
    Defect,
    DefectCategory,
    DefectSource,
    ProviderName,
    ReceiptStage,
    RepairLevel,
    Severity,
    VlmProviderName,
)
from consistency_harness.providers.base import (
    ImageGenRequest,
    ImageGenResult,
    ProviderConfigurationError,
    ProviderError,
    ReceiptLedger,
    SubmissionUnknownError,
    UnsupportedModelError,
    VideoGenRequest,
    VideoGenResult,
    VLMAuditRequest,
    VLMAuditResult,
    compute_request_digest,
    image_file_to_data_uri,
    redact_secrets,
    video_file_to_data_uri,
)

WITHDRAWN_MODELS: frozenset[str] = frozenset(
    {
        "veo-3-1",
        "veo-omni-flash",
        "nano-banana-pro",
        "nano-banana-2_sync",
        "nano-banana-pro_sync",
        "seedance2.0-900",
    }
)

VERIFIED_VLM_MEDIA_MODELS: frozenset[str] = frozenset(
    {
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
    }
)

EDIT_CAPABLE_IMAGE_MODELS: frozenset[str] = frozenset(
    {
        "nano-banana-2.1",
        "nano-banana-2",
        "gpt-image-2",
        "gpt-image-2-c",
        "gpt-image-2.5-flare",
        "gpt-image-2.5-sunburst",
        "muse-image",
    }
)

IMAGE_UNIT_COSTS_CNY: dict[str, float] = {
    "nano-banana-2.1": 0.30,
    "nano-banana-2": 0.25,
    "gpt-image-2": 0.06,
    "gpt-image-2.5": 0.06,
    "gpt-image-2.6": 0.06,
    "gpt-image-2-c": 0.20,
    "muse-image": 0.20,
}

TERMINAL_SUCCESS_STATES: frozenset[str] = frozenset({"completed", "succeeded", "success"})
TERMINAL_FAILURE_STATES: frozenset[str] = frozenset({"failed", "failure", "cancelled", "canceled"})

USER_AGENT = "Mozilla/5.0 TokensFactory-Media/1.1"
MIN_POLL_INTERVAL_SEC = 20.0
MAX_INLINE_VIDEO_BYTES = 20 * 1024 * 1024


def estimate_tokensfactory_video_cost_cny(
    model: str,
    duration_sec: float,
    resolution: str = "768p",
) -> float:
    """Compute pre-discount CNY estimate per `docs/local_capabilities.md`."""
    secs = max(1, int(round(duration_sec)))
    res = (resolution or "768p").lower()
    if model == "wan3":
        return 11.00
    if model == "muse-video":
        return 0.60
    if model == "seedance2.5":
        return round(1.65 * secs, 4)
    if model in ("seedance2.0-full", "seedance2.0-933"):
        return round(0.60 * secs, 4)
    if model in ("minimax-H3-first-last", "minimax-H3-fast", "minimax-H3-cinema", "minimax-H3"):
        if "960" in res and model == "minimax-H3-cinema":
            rate = 0.23
        elif "480" in res:
            rate = 0.10
        else:
            rate = 0.13
        return round(rate * secs, 4)
    if model == "minimax_h3_zm_titi":
        return round(0.25 * secs, 4)
    if model == "minimax_h3_zm_titim":
        return round(0.28 * secs, 4)
    return round(0.25 * secs, 4)


def _media_ref_to_uri(ref: Path | str) -> str:
    text = str(ref).strip()
    if text.startswith(("http://", "https://", "data:")):
        return text
    return image_file_to_data_uri(text)


def _extract_result_url(task: dict[str, Any]) -> str | None:
    for key in ("download_url", "video_url", "image_url", "result_url", "url"):
        val = task.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    metadata = task.get("metadata")
    if isinstance(metadata, dict):
        urls = metadata.get("result_urls")
        if isinstance(urls, list) and urls and isinstance(urls[0], str):
            return urls[0].strip()
    data = task.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        u = data[0].get("url")
        if isinstance(u, str) and u.strip():
            return u.strip()
    if isinstance(data, dict):
        u = data.get("url") or data.get("output")
        if isinstance(u, str) and u.strip():
            return u.strip()
    return None


def parse_vlm_json_response(
    raw_text: str,
    *,
    provider: VlmProviderName,
    model: str,
    frames_inspected: int = 1,
    rubric_version: str = "1.0",
    cost_cny: float = 0.0,
    receipt_id: str | None = None,
    finish_reason: str | None = None,
) -> VLMAuditResult:
    """Parse structured JSON (including fenced markdown JSON) from VLM text into `VLMAuditResult`."""
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    json_candidate = fenced.group(1) if fenced else cleaned
    if not json_candidate.startswith("{"):
        brace_start = json_candidate.find("{")
        brace_end = json_candidate.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            json_candidate = json_candidate[brace_start : brace_end + 1]

    parsed: dict[str, Any] | None = None
    try:
        loaded = json.loads(json_candidate)
        if isinstance(loaded, dict):
            parsed = loaded
    except ValueError:
        parsed = None

    scores: dict[str, float] = {}
    defects: list[Defect] = []
    summary = cleaned[:500] if cleaned else "No VLM summary returned."

    if parsed is not None:
        summary = str(parsed.get("summary") or summary)
        raw_scores = parsed.get("dimension_scores")
        if isinstance(raw_scores, dict):
            for key in (
                "brand_logo_text",
                "geometry_silhouette",
                "color_material",
                "detail_zone_ownership",
                "temporal_stability",
            ):
                val = raw_scores.get(key)
                if isinstance(val, dict) and "score" in val:
                    val = val["score"]
                if isinstance(val, (int, float)):
                    scores[key] = max(0.0, min(100.0, float(val)))

        raw_defects = parsed.get("defects")
        if isinstance(raw_defects, list):
            for idx, item in enumerate(raw_defects, start=1):
                if not isinstance(item, dict):
                    continue
                try:
                    cat = DefectCategory(str(item.get("category", "SHAPE_MUTATION")).upper())
                except ValueError:
                    cat = DefectCategory.SHAPE_MUTATION
                try:
                    sev = Severity(str(item.get("severity", "major")).lower())
                except ValueError:
                    sev = Severity.MAJOR
                try:
                    rep = RepairLevel(
                        str(item.get("recommended_repair_level", "L1_PROMPT_PATCH"))
                    )
                except ValueError:
                    rep = RepairLevel.L1_PROMPT_PATCH

                raw_bbox = item.get("bbox_norm")
                bbox: tuple[float, float, float, float] | None = None
                if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
                    try:
                        bbox = tuple(
                            max(0.0, min(1.0, float(c))) for c in raw_bbox
                        )  # type: ignore[assignment]
                    except (ValueError, TypeError):
                        bbox = None

                raw_did = str(item.get("defect_id") or f"def_vlm_{idx:02d}")
                if not re.match(r"^def_[a-z0-9_-]{1,48}$", raw_did):
                    raw_did = f"def_vlm_{idx:02d}_{cat.value.lower()[:16]}"

                defects.append(
                    Defect(
                        defect_id=raw_did,
                        category=cat,
                        severity=sev,
                        hard_fail=bool(item.get("hard_fail", sev == Severity.CRITICAL)),
                        source=DefectSource.VLM,
                        timestamp_sec=max(0.0, float(item.get("timestamp_sec", 0.0))),
                        frame_index=max(0, int(item.get("frame_index", 0))),
                        bbox_norm=bbox,
                        evidence_frame_path=item.get("evidence_frame_path"),
                        reference_asset_id=item.get("reference_asset_id"),
                        expected=str(item.get("expected") or "Match canonical product reference"),
                        observed=str(item.get("observed") or "Deviation observed by VLM"),
                        root_cause_hypothesis=str(
                            item.get("root_cause_hypothesis")
                            or "Visual consistency drift detected during VLM audit."
                        ),
                        recommended_repair_level=rep,
                        confidence=max(0.0, min(1.0, float(item.get("confidence", 0.85)))),
                    )
                )

    return VLMAuditResult(
        provider=provider,
        model=model,
        summary=summary,
        dimension_scores=scores,
        defects=defects,
        raw_text=raw_text,
        raw_json=parsed,
        cost_cny=cost_cny,
        frames_inspected=frames_inspected,
        rubric_version=rubric_version,
        receipt_id=receipt_id,
        finish_reason=finish_reason,
    )


def build_tokensfactory_video_payload(request: VideoGenRequest) -> dict[str, Any]:
    """Build exact validated JSON body for `POST /v1/videos` per TokensFactory contract."""
    model = (request.model or "minimax-H3-first-last").strip()
    if model in WITHDRAWN_MODELS:
        raise UnsupportedModelError(
            f"TokensFactory model '{model}' is withdrawn and must not be called.",
            provider=ProviderName.TOKENSFACTORY.value,
        )

    prompt = (request.prompt or "").strip()
    if model not in ("wan2.2-motion", "minimax_h3_zm_titi", "minimax_h3_zm_titim") and not prompt:
        raise ValueError(f"Model '{model}' requires a non-empty prompt.")

    duration = int(round(request.duration_sec))
    aspect_ratio = (request.aspect_ratio or "9:16").strip()
    resolution = (request.resolution or "768p").strip()

    if model == "minimax-H3-first-last":
        if not request.first_frame_path or not request.last_frame_path:
            raise ValueError("minimax-H3-first-last requires both first_frame_path and last_frame_path.")
        if request.reference_video_urls or request.audio_urls:
            raise ValueError("minimax-H3-first-last does not accept reference_videos or audio_urls.")
        if not (1 <= duration <= 15):
            raise ValueError(f"minimax-H3-first-last duration must be 1..15s, got {duration}.")
        suffix_map = {"9:16": "竖", "16:9": "横", "1:1": "(1:1)"}
        if aspect_ratio not in suffix_map:
            raise ValueError(f"minimax-H3-first-last aspect_ratio must be 9:16, 16:9, or 1:1 (got {aspect_ratio}).")
        base_res = "480p" if resolution.startswith("480") else "768p"
        tf_res = f"{base_res}{suffix_map[aspect_ratio]}"
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "duration": duration,
            "resolution": tf_res,
            "first_frame": _media_ref_to_uri(request.first_frame_path),
            "last_frame": _media_ref_to_uri(request.last_frame_path),
        }
        if request.seed is not None:
            if not (1 <= int(request.seed) <= 999_999_999_999_999):
                raise ValueError("minimax-H3-first-last seed must be 1..999999999999999 (zero is invalid).")
            payload["seed"] = int(request.seed)
        return payload

    # Collect ordered image references (first_frame first if provided, then reference_image_paths)
    ordered_imgs: list[str] = []
    if request.first_frame_path:
        ordered_imgs.append(_media_ref_to_uri(request.first_frame_path))
    for img_ref in request.reference_image_paths:
        uri = _media_ref_to_uri(img_ref)
        if uri not in ordered_imgs:
            ordered_imgs.append(uri)

    if model in ("minimax-H3-fast", "minimax-H3-cinema"):
        if not (1 <= duration <= 15):
            raise ValueError(f"{model} duration must be 1..15s, got {duration}.")
        if not (1 <= len(ordered_imgs) <= 9):
            raise ValueError(f"{model} requires 1..9 reference images, got {len(ordered_imgs)}.")
        if request.reference_video_urls:
            raise ValueError(f"{model} rejects reference_videos.")
        if len(request.audio_urls) > 3:
            raise ValueError(f"{model} accepts at most 3 audio_urls.")
        if aspect_ratio not in ("9:16", "16:9"):
            raise ValueError(f"{model} supports aspect_ratio 9:16 or 16:9, got {aspect_ratio}.")
        allowed_res = ("480p", "768p") if model == "minimax-H3-fast" else ("480p", "768p", "960p")
        norm_res = resolution.lower() if resolution.lower() in allowed_res else "768p"
        payload = {
            "model": model,
            "prompt": prompt,
            "duration": duration,
            "resolution": norm_res,
            "aspect_ratio": aspect_ratio,
            "images": ordered_imgs,
        }
        if request.audio_urls:
            payload["audio_urls"] = list(request.audio_urls)
        if request.seed is not None:
            payload["seed"] = int(request.seed)  # seed 0 preserved per contract
        return payload

    if model == "minimax-H3":
        if duration not in (10, 15):
            raise ValueError(f"minimax-H3 requires duration 10 or 15, got {duration}.")
        if not (1 <= len(ordered_imgs) <= 9):
            raise ValueError(f"minimax-H3 requires 1..9 images, got {len(ordered_imgs)}.")
        if request.reference_video_urls:
            raise ValueError("minimax-H3 does not accept reference_videos.")
        if aspect_ratio not in ("9:16", "16:9"):
            raise ValueError("minimax-H3 supports aspect_ratio 9:16 or 16:9.")
        payload = {
            "model": model,
            "prompt": prompt,
            "duration": duration,
            "resolution": "768p",
            "aspect_ratio": aspect_ratio,
            "images": ordered_imgs,
        }
        if request.audio_urls:
            payload["audio_urls"] = list(request.audio_urls[:3])
        return payload

    if model in ("seedance2.5", "seedance2.0-full", "seedance2.0-933", "wan3"):
        if model == "seedance2.5":
            if not (5 <= duration <= 30):
                raise ValueError(f"seedance2.5 requires integer duration 5..30, got {duration}.")
            max_imgs, max_vids, max_auds = 30, 10, 10
        elif model == "wan3":
            if not (5 <= duration <= 30):
                raise ValueError(f"wan3 requires duration 5..30, got {duration}.")
            if request.reference_video_urls and duration > 15:
                raise ValueError("wan3 duration with reference_videos must be <= 15s.")
            max_imgs, max_vids, max_auds = 10, 5, 5
        else:
            if duration not in (10, 15):
                raise ValueError(f"{model} requires duration 10 or 15, got {duration}.")
            max_imgs, max_vids, max_auds = 9, 3, 3

        if len(ordered_imgs) > max_imgs:
            raise ValueError(f"{model} allows at most {max_imgs} images (never silently truncated).")
        if len(request.reference_video_urls) > max_vids:
            raise ValueError(f"{model} allows at most {max_vids} reference_videos.")
        if len(request.audio_urls) > max_auds:
            raise ValueError(f"{model} allows at most {max_auds} audio_urls.")

        payload = {
            "model": model,
            "prompt": prompt,
            "duration": duration,
            "resolution": "720p",
            "aspect_ratio": aspect_ratio,
        }
        if ordered_imgs:
            payload["images"] = ordered_imgs
        if request.reference_video_urls:
            payload["reference_videos"] = list(request.reference_video_urls)
        if request.audio_urls:
            payload["audio_urls"] = list(request.audio_urls)
        return payload

    if model == "muse-video":
        if duration != 10:
            raise ValueError(f"muse-video requires fixed duration=10s, got {duration}.")
        if len(ordered_imgs) > 4:
            raise ValueError("muse-video accepts at most 4 images (never silently truncated).")
        if request.reference_video_urls or request.audio_urls:
            raise ValueError("muse-video does not support reference_videos or audio_urls.")
        if aspect_ratio not in ("9:16", "16:9"):
            raise ValueError("muse-video size must be 9:16 or 16:9.")
        payload = {
            "model": model,
            "prompt": prompt,
            "duration": 10,
            "resolution": "720p",
            "size": aspect_ratio,
        }
        if ordered_imgs:
            payload["images"] = ordered_imgs
        return payload

    if model == "wan2.2-motion":
        if len(ordered_imgs) != 1 or len(request.reference_video_urls) != 1 or request.audio_urls:
            raise ValueError("wan2.2-motion requires exactly 1 image and 1 reference_video, no audio.")
        tf_res = "832*464px(横版)" if aspect_ratio == "16:9" else "464*832px(竖版)"
        payload = {
            "model": model,
            "ref_image": ordered_imgs[0],
            "ref_video": request.reference_video_urls[0],
            "resolution": tf_res,
        }
        if request.seed is not None and request.seed >= 1:
            payload["seed"] = int(request.seed)
        return payload

    raise UnsupportedModelError(
        f"Unsupported TokensFactory video model: '{model}'.",
        provider=ProviderName.TOKENSFACTORY.value,
    )


class TokensFactoryProvider:
    """Live TokensFactory adapter implementing Image, Video, and VLM protocols."""

    provider_name: ProviderName = ProviderName.TOKENSFACTORY
    vlm_provider_name: VlmProviderName = VlmProviderName.TOKENSFACTORY

    def __init__(
        self,
        config: HarnessConfig,
        *,
        ledger: ReceiptLedger | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        poll_interval_sec: float | None = None,
        max_polls: int = 90,
        timeout_sec: float = 120.0,
    ) -> None:
        self.config = config
        self.ledger = ledger or ReceiptLedger(config)
        self._transport = transport
        self._external_client = client
        self._sleep = sleep_fn
        self.poll_interval_sec = max(
            MIN_POLL_INTERVAL_SEC,
            float(
                poll_interval_sec
                if poll_interval_sec is not None
                else config.tokensfactory.min_poll_interval_sec
            ),
        )
        self.max_polls = max(1, int(max_polls))
        self.timeout_sec = float(timeout_sec)

    @property
    def base_url(self) -> str:
        return self.config.tokensfactory.base_url.rstrip("/")

    def _require_api_key(self) -> str:
        secret = self.config.tokensfactory.api_key
        if secret is None or not secret.get_secret_value().strip():
            raise ProviderConfigurationError(
                "TOKENSFACTORY_API_KEY is not configured.",
                provider=ProviderName.TOKENSFACTORY.value,
            )
        return secret.get_secret_value().strip()

    def _headers(self, api_key: str, *, json_body: bool = True) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "User-Agent": USER_AGENT,
        }
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _make_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        return httpx.Client(
            transport=self._transport,
            timeout=self.timeout_sec,
            follow_redirects=False,
        )

    def _download_media_safely(
        self,
        client: httpx.Client,
        url: str,
        output_path: Path,
        api_key: str,
    ) -> None:
        """Download completed media without leaking Bearer tokens to third-party origins."""
        base_parts = urlsplit(self.base_url)
        current_url = urljoin(self.base_url + "/", url)
        for _hop in range(6):
            parts = urlsplit(current_url)
            if parts.scheme not in ("http", "https"):
                raise ProviderError(
                    f"Refusing non-HTTP(S) media download URL: {parts.scheme}",
                    provider=ProviderName.TOKENSFACTORY.value,
                )
            same_origin = (parts.scheme, parts.netloc) == (base_parts.scheme, base_parts.netloc)
            headers = {"User-Agent": USER_AGENT}
            if same_origin:
                headers["Authorization"] = f"Bearer {api_key}"

            resp = client.get(current_url, headers=headers, follow_redirects=False)
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    break
                current_url = urljoin(current_url, loc)
                continue
            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:300], [api_key])
                raise ProviderError(
                    f"Media download failed (HTTP {resp.status_code}): {safe_body}",
                    provider=ProviderName.TOKENSFACTORY.value,
                    status_code=resp.status_code,
                )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(resp.content)
            return

        raise ProviderError(
            "Exceeded maximum redirect hops while downloading TokensFactory media.",
            provider=ProviderName.TOKENSFACTORY.value,
        )

    # ------------------------------------------------------------------
    # ImageProvider: Sync Image Generation / Single-File Edit
    # ------------------------------------------------------------------

    def generate_keyframe(self, request: ImageGenRequest) -> ImageGenResult:
        """Generate or single-file-edit a sync keyframe via TokensFactory."""
        model = (request.model or "nano-banana-2.1").strip()
        if model in WITHDRAWN_MODELS:
            raise UnsupportedModelError(
                f"TokensFactory model '{model}' is withdrawn and must not be called.",
                provider=ProviderName.TOKENSFACTORY.value,
            )

        out_path = Path(request.output_path)
        size = request.size or "1024x1024"
        unit_cost = IMAGE_UNIT_COSTS_CNY.get(model, 0.30)

        use_edit = (
            len(request.reference_image_paths) == 1
            and model in EDIT_CAPABLE_IMAGE_MODELS
            and Path(request.reference_image_paths[0]).is_file()
        )
        fingerprint = {
            "endpoint": "/v1/images/edits" if use_edit else "/v1/images/generations",
            "model": model,
            "prompt": request.prompt,
            "size": size,
            "refs": [str(p) for p in request.reference_image_paths],
        }
        digest = compute_request_digest(fingerprint)

        rec, should_submit = self.ledger.pre_submit(
            provider=ProviderName.TOKENSFACTORY,
            model=model,
            stage=ReceiptStage.KEYFRAME,
            request_digest=digest,
            estimated_cost_cny=unit_cost,
            idempotency_key=request.idempotency_key,
            shot_id=request.resolved_shot_id(),
            candidate_id=request.candidate_id,
            attempt_number=request.attempt_number,
        )

        if not should_submit and rec.state == "succeeded" and rec.output_path and Path(rec.output_path).is_file():
            with Image.open(rec.output_path) as im:
                w, h = im.size
            return ImageGenResult(
                image_path=Path(rec.output_path),
                provider=ProviderName.TOKENSFACTORY,
                model=model,
                width=w,
                height=h,
                cost_cny=rec.cost_cny,
                receipt_id=rec.receipt_id,
                metadata={"idempotent_hit": True},
            )

        api_key = self._require_api_key()
        client = self._make_client()
        close_client = self._external_client is None
        try:
            try:
                if use_edit:
                    ref_path = Path(request.reference_image_paths[0])
                    mime = "image/png" if ref_path.suffix.lower() == ".png" else "image/jpeg"
                    with ref_path.open("rb") as fh:
                        resp = client.post(
                            f"{self.base_url}/v1/images/edits",
                            headers=self._headers(api_key, json_body=False),
                            data={
                                "model": model,
                                "prompt": request.prompt,
                                "n": "1",
                                "size": size,
                                "response_format": "b64_json",
                            },
                            files={"image": (ref_path.name, fh, mime)},
                        )
                else:
                    payload = {
                        "model": model,
                        "prompt": request.prompt,
                        "n": 1,
                        "size": size,
                        "response_format": "b64_json",
                    }
                    resp = client.post(
                        f"{self.base_url}/v1/images/generations",
                        headers=self._headers(api_key, json_body=True),
                        json=payload,
                    )
            except httpx.HTTPError as exc:
                safe_msg = redact_secrets(str(exc), [api_key])
                self.ledger.mark_submission_unknown(rec.idempotency_key, error_message=safe_msg)
                raise SubmissionUnknownError(
                    f"TokensFactory image request outcome unknown: {safe_msg}",
                    provider=ProviderName.TOKENSFACTORY.value,
                    receipt_id=rec.receipt_id,
                ) from exc

            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:400], [api_key])
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message=f"HTTP {resp.status_code}: {safe_body}",
                )
                raise ProviderError(
                    f"TokensFactory image generation failed (HTTP {resp.status_code}): {safe_body}",
                    provider=ProviderName.TOKENSFACTORY.value,
                    status_code=resp.status_code,
                    retryable=resp.status_code in (429, 502, 503, 504),
                    receipt_id=rec.receipt_id,
                )

            parsed = resp.json()
            data_list = parsed.get("data") if isinstance(parsed, dict) else None
            if not isinstance(data_list, list) or not data_list or not isinstance(data_list[0], dict):
                self.ledger.mark_failed(rec.idempotency_key, error_message="Empty image data array")
                raise ProviderError(
                    "TokensFactory image response contained no data[] entries.",
                    provider=ProviderName.TOKENSFACTORY.value,
                    receipt_id=rec.receipt_id,
                )

            first_item = data_list[0]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if first_item.get("b64_json"):
                img_bytes = base64.b64decode(first_item["b64_json"])
                with Image.open(BytesIO(img_bytes)) as im:
                    im.convert("RGB").save(out_path, format="PNG")
            elif first_item.get("url"):
                self._download_media_safely(client, str(first_item["url"]), out_path, api_key)
            else:
                self.ledger.mark_failed(rec.idempotency_key, error_message="Missing b64_json and url")
                raise ProviderError(
                    "TokensFactory image entry had neither b64_json nor url.",
                    provider=ProviderName.TOKENSFACTORY.value,
                    receipt_id=rec.receipt_id,
                )

            with Image.open(out_path) as im:
                w, h = im.size
            self.ledger.mark_succeeded(
                rec.idempotency_key,
                cost_cny=unit_cost,
                output_path=out_path,
            )
            return ImageGenResult(
                image_path=out_path,
                provider=ProviderName.TOKENSFACTORY,
                model=model,
                width=w,
                height=h,
                cost_cny=unit_cost,
                receipt_id=rec.receipt_id,
                metadata={"endpoint": fingerprint["endpoint"]},
            )
        finally:
            if close_client:
                client.close()

    # ------------------------------------------------------------------
    # VideoProvider: Async Submit + Idempotent Receipt + >=20s Poll + Download
    # ------------------------------------------------------------------

    def generate_video(self, request: VideoGenRequest) -> VideoGenResult:
        """Submit async video job to TokensFactory, poll >=20s, and download safely."""
        model = (request.model or "minimax-H3-first-last").strip()
        payload = build_tokensfactory_video_payload(request)
        est_cost = estimate_tokensfactory_video_cost_cny(
            model,
            float(payload.get("duration", request.duration_sec)),
            str(payload.get("resolution", request.resolution)),
        )
        digest = compute_request_digest(payload)
        out_path = Path(request.output_path)

        rec, should_submit = self.ledger.pre_submit(
            provider=ProviderName.TOKENSFACTORY,
            model=model,
            stage=ReceiptStage.VIDEO,
            request_digest=digest,
            estimated_cost_cny=est_cost,
            idempotency_key=request.idempotency_key,
            shot_id=request.resolved_shot_id(),
            candidate_id=request.candidate_id,
            attempt_number=request.attempt_number,
        )

        if not should_submit and rec.state == "succeeded" and rec.output_path and Path(rec.output_path).is_file():
            return VideoGenResult(
                video_path=Path(rec.output_path),
                provider=ProviderName.TOKENSFACTORY,
                model=model,
                duration_sec=float(payload.get("duration", request.duration_sec)),
                width=0,
                height=0,
                fps=float(request.fps),
                cost_cny=rec.cost_cny,
                receipt_id=rec.receipt_id,
                external_task_id=rec.external_task_id,
                remote_url=rec.remote_url,
                metadata={"idempotent_hit": True},
            )

        api_key = self._require_api_key()
        client = self._make_client()
        close_client = self._external_client is None
        try:
            task_id = rec.external_task_id
            if should_submit:
                try:
                    submit_resp = client.post(
                        f"{self.base_url}/v1/videos",
                        headers=self._headers(api_key, json_body=True),
                        json=payload,
                    )
                except httpx.HTTPError as exc:
                    safe_msg = redact_secrets(str(exc), [api_key])
                    self.ledger.mark_submission_unknown(rec.idempotency_key, error_message=safe_msg)
                    raise SubmissionUnknownError(
                        f"TokensFactory video POST outcome unknown (never auto-resubmitting): {safe_msg}",
                        provider=ProviderName.TOKENSFACTORY.value,
                        receipt_id=rec.receipt_id,
                    ) from exc

                if submit_resp.status_code >= 400:
                    safe_body = redact_secrets(submit_resp.text[:400], [api_key])
                    if submit_resp.status_code in (502, 504, 524):
                        self.ledger.mark_submission_unknown(
                            rec.idempotency_key,
                            error_message=f"HTTP {submit_resp.status_code}: {safe_body}",
                        )
                        raise SubmissionUnknownError(
                            f"TokensFactory POST returned uncertain gateway error HTTP {submit_resp.status_code}; "
                            "receipt preserved as submission_unknown.",
                            provider=ProviderName.TOKENSFACTORY.value,
                            status_code=submit_resp.status_code,
                            receipt_id=rec.receipt_id,
                        )
                    self.ledger.mark_failed(
                        rec.idempotency_key,
                        error_message=f"HTTP {submit_resp.status_code}: {safe_body}",
                    )
                    raise ProviderError(
                        f"TokensFactory video submit failed (HTTP {submit_resp.status_code}): {safe_body}",
                        provider=ProviderName.TOKENSFACTORY.value,
                        status_code=submit_resp.status_code,
                        receipt_id=rec.receipt_id,
                    )

                submit_json = submit_resp.json()
                task_id = str(submit_json.get("task_id") or submit_json.get("id") or "").strip()
                if not task_id:
                    self.ledger.mark_submission_unknown(
                        rec.idempotency_key,
                        error_message="HTTP 2xx submit response missing task_id/id",
                    )
                    raise SubmissionUnknownError(
                        "TokensFactory video submit returned 2xx without task_id; marked submission_unknown.",
                        provider=ProviderName.TOKENSFACTORY.value,
                        receipt_id=rec.receipt_id,
                    )
                self.ledger.mark_accepted(rec.idempotency_key, external_task_id=task_id)

            assert task_id is not None
            final_task = self._poll_video_task(client, task_id, api_key, rec.receipt_id)
            status = str(
                final_task.get("status")
                or final_task.get("state")
                or final_task.get("task_status")
                or ""
            ).lower()

            if status not in TERMINAL_SUCCESS_STATES:
                err_obj = final_task.get("error") or {}
                err_msg = (
                    f"{err_obj.get('code', '')} {err_obj.get('message', '')}".strip()
                    if isinstance(err_obj, dict)
                    else str(err_obj or status)
                )
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message=err_msg or f"Task ended in status '{status}'",
                    external_task_id=task_id,
                )
                raise ProviderError(
                    f"TokensFactory video task '{task_id}' failed: {err_msg or status}",
                    provider=ProviderName.TOKENSFACTORY.value,
                    receipt_id=rec.receipt_id,
                )

            result_url = _extract_result_url(final_task)
            if not result_url:
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message="Completed task missing result URL",
                    external_task_id=task_id,
                )
                raise ProviderError(
                    f"TokensFactory task '{task_id}' succeeded without a downloadable URL.",
                    provider=ProviderName.TOKENSFACTORY.value,
                    receipt_id=rec.receipt_id,
                )

            self._download_media_safely(client, result_url, out_path, api_key)
            self.ledger.mark_succeeded(
                rec.idempotency_key,
                cost_cny=est_cost,
                external_task_id=task_id,
                output_path=out_path,
                remote_url=result_url,
            )
            return VideoGenResult(
                video_path=out_path,
                provider=ProviderName.TOKENSFACTORY,
                model=model,
                duration_sec=float(payload.get("duration", request.duration_sec)),
                width=0,
                height=0,
                fps=float(request.fps),
                cost_cny=est_cost,
                receipt_id=rec.receipt_id,
                external_task_id=task_id,
                remote_url=result_url,
                metadata={"poll_status": status},
            )
        finally:
            if close_client:
                client.close()

    def _poll_video_task(
        self,
        client: httpx.Client,
        task_id: str,
        api_key: str,
        receipt_id: str,
    ) -> dict[str, Any]:
        poll_url = f"{self.base_url}/v1/videos/{task_id}"
        interval = max(MIN_POLL_INTERVAL_SEC, self.poll_interval_sec)
        last: dict[str, Any] = {}
        for poll_idx in range(self.max_polls):
            resp = client.get(poll_url, headers=self._headers(api_key, json_body=False))
            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:300], [api_key])
                raise ProviderError(
                    f"TokensFactory poll failed for task '{task_id}' (HTTP {resp.status_code}): {safe_body}",
                    provider=ProviderName.TOKENSFACTORY.value,
                    status_code=resp.status_code,
                    receipt_id=receipt_id,
                )
            parsed = resp.json()
            if not isinstance(parsed, dict):
                raise ProviderError(
                    f"Unexpected non-object poll response for task '{task_id}'.",
                    provider=ProviderName.TOKENSFACTORY.value,
                    receipt_id=receipt_id,
                )
            last = parsed
            status = str(
                parsed.get("status")
                or parsed.get("state")
                or parsed.get("task_status")
                or ""
            ).lower()
            if (
                status in TERMINAL_SUCCESS_STATES
                or status in TERMINAL_FAILURE_STATES
                or status.startswith("failed:")
                or parsed.get("final") is True
            ):
                return parsed
            if poll_idx + 1 < self.max_polls:
                self._sleep(interval)
        raise ProviderError(
            f"TokensFactory task '{task_id}' did not reach terminal state after {self.max_polls} polls "
            f"(last status={last.get('status')}). Retain task_id and poll again; do not resubmit.",
            provider=ProviderName.TOKENSFACTORY.value,
            receipt_id=receipt_id,
        )

    # ------------------------------------------------------------------
    # VLMProvider: Multimodal Visual Audit (`gemini-3.8-flash` / `gemini-4-hydrogen`)
    # ------------------------------------------------------------------

    def audit_visual(self, request: VLMAuditRequest) -> VLMAuditResult:
        """Send canonical refs + candidate frames/video to TokensFactory VLM auditor."""
        model = (request.model or "gemini-3.8-flash").strip()
        if model not in VERIFIED_VLM_MEDIA_MODELS:
            raise UnsupportedModelError(
                f"Model '{model}' is not verified for TokensFactory media audits; "
                f"use one of {sorted(VERIFIED_VLM_MEDIA_MODELS)} (never Low text-only variants).",
                provider=ProviderName.TOKENSFACTORY.value,
            )

        content: list[dict[str, Any]] = [{"type": "text", "text": request.prompt}]
        for ref_img in request.reference_image_paths:
            content.append({"type": "image_url", "image_url": {"url": _media_ref_to_uri(ref_img)}})
        for cand_img in request.candidate_image_paths:
            content.append({"type": "image_url", "image_url": {"url": _media_ref_to_uri(cand_img)}})

        if request.video_url:
            parts = urlsplit(request.video_url)
            if parts.scheme not in ("http", "https"):
                raise ValueError("video_url must be a public HTTP(S) URL.")
            content.append({"type": "video_url", "video_url": request.video_url})
        elif request.video_path is not None:
            data_uri = video_file_to_data_uri(request.video_path, max_bytes=MAX_INLINE_VIDEO_BYTES)
            content.append({"type": "video_url", "video_url": data_uri})

        if len(content) <= 1:
            raise ValueError("VLMAuditRequest requires at least one image or video input.")

        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": int(request.max_tokens),
        }
        est_cost = 0.08 if model == "gemini-3.8-flash" else 0.12
        digest = compute_request_digest(
            {
                "model": model,
                "prompt": request.prompt,
                "refs": [str(p) for p in request.reference_image_paths],
                "cands": [str(p) for p in request.candidate_image_paths],
                "video": str(request.video_path or request.video_url or ""),
            }
        )

        rec, _should_submit = self.ledger.pre_submit(
            provider=ProviderName.TOKENSFACTORY,
            model=model,
            stage=ReceiptStage.VLM_AUDIT,
            request_digest=digest,
            estimated_cost_cny=est_cost,
            idempotency_key=request.idempotency_key,
            shot_id=request.resolved_shot_id(),
            candidate_id=request.candidate_id,
        )

        api_key = self._require_api_key()
        client = self._make_client()
        close_client = self._external_client is None
        try:
            try:
                resp = client.post(
                    f"{self.base_url}/v1/chat/completions",
                    headers=self._headers(api_key, json_body=True),
                    json=payload,
                )
            except httpx.HTTPError as exc:
                safe_msg = redact_secrets(str(exc), [api_key])
                self.ledger.mark_submission_unknown(rec.idempotency_key, error_message=safe_msg)
                raise SubmissionUnknownError(
                    f"TokensFactory VLM request outcome unknown: {safe_msg}",
                    provider=ProviderName.TOKENSFACTORY.value,
                    receipt_id=rec.receipt_id,
                ) from exc

            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:400], [api_key])
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message=f"HTTP {resp.status_code}: {safe_body}",
                )
                raise ProviderError(
                    f"TokensFactory VLM audit failed (HTTP {resp.status_code}): {safe_body}",
                    provider=ProviderName.TOKENSFACTORY.value,
                    status_code=resp.status_code,
                    receipt_id=rec.receipt_id,
                )

            parsed = resp.json()
            if not isinstance(parsed, dict) or parsed.get("error"):
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message=f"VLM JSON error: {parsed.get('error') if isinstance(parsed, dict) else 'invalid'}",
                )
                raise ProviderError(
                    "TokensFactory VLM returned error JSON under HTTP 200.",
                    provider=ProviderName.TOKENSFACTORY.value,
                    receipt_id=rec.receipt_id,
                )

            choices = parsed.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                self.ledger.mark_failed(rec.idempotency_key, error_message="Empty choices array")
                raise ProviderError(
                    "TokensFactory VLM returned empty choices.",
                    provider=ProviderName.TOKENSFACTORY.value,
                    receipt_id=rec.receipt_id,
                )

            first_choice = choices[0]
            finish_reason = str(first_choice.get("finish_reason") or "")
            text_out = (first_choice.get("message") or {}).get("content")
            if not isinstance(text_out, str) or not text_out.strip():
                self.ledger.mark_failed(rec.idempotency_key, error_message="Empty message content")
                raise ProviderError(
                    "TokensFactory VLM returned empty text content.",
                    provider=ProviderName.TOKENSFACTORY.value,
                    receipt_id=rec.receipt_id,
                )
            if finish_reason == "length":
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message="Incomplete VLM response (finish_reason=length)",
                    cost_cny=est_cost,
                )
                raise ProviderError(
                    "TokensFactory VLM response truncated (finish_reason='length'); increase max_tokens.",
                    provider=ProviderName.TOKENSFACTORY.value,
                    receipt_id=rec.receipt_id,
                )

            self.ledger.mark_succeeded(rec.idempotency_key, cost_cny=est_cost)
            return parse_vlm_json_response(
                text_out,
                provider=VlmProviderName.TOKENSFACTORY,
                model=model,
                frames_inspected=max(1, len(request.candidate_image_paths)),
                rubric_version=request.rubric_version,
                cost_cny=est_cost,
                receipt_id=rec.receipt_id,
                finish_reason=finish_reason,
            )
        finally:
            if close_client:
                client.close()


__all__ = [
    "WITHDRAWN_MODELS",
    "VERIFIED_VLM_MEDIA_MODELS",
    "EDIT_CAPABLE_IMAGE_MODELS",
    "MIN_POLL_INTERVAL_SEC",
    "estimate_tokensfactory_video_cost_cny",
    "build_tokensfactory_video_payload",
    "parse_vlm_json_response",
    "TokensFactoryProvider",
]
