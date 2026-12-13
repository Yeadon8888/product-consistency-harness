"""沧元算力 (Cangyuan) live-verified production adapters for Image Gen/Edit and Gemini VLM Fallback.

Aligned 1:1 with `config/base_stack.yaml` and `docs/base_stack_verification.md`:
- `CangyuanImageProvider` (`ImageProvider`):
  - Direct endpoint: `https://direct-api.cangyuansuanli.cn/v1/images/generations`
    (mandatory for Base64 `data:image/...` multi-reference inputs).
  - Default model: `gpt-image-2.6-sunburst` (2448x3264 PNG, <=9 refs, ¥0.015/img;
    strictly omits forbidden params `quality`, `aspect_ratio`, etc.).
  - Fast twin: `gpt-image-2.6-flare` (<=9 refs, ¥0.015/img).
  - High-ref GPT 2.6 tier: `gpt-image-2.6-sunburst-2k` (up to 16 refs, ¥0.20/img).
  - Fallback model: `gemini-nano-banana-3` (`quality="2k"`, up to 14 refs, ¥0.075/img,
    auto-detects JPEG/PNG codec from response bytes).
  - Automatic fallback from `gpt-image-2.6-sunburst` -> `gemini-nano-banana-3` on explicit
    caller fallback request or retryable/model-mismatch primary failure (recording winning model).
- `CangyuanVLMProvider` (`VLMProvider`):
  - Direct endpoint: `https://direct-api.cangyuansuanli.cn/v1/chat/completions`
  - Default model: `gemini-3.8-flash` (high-precision fallback: `gemini-4-hydrogen`).
  - Enforces <=12 MB single attachment & <=180s video duration hard limits.
  - Emits clear actionable Ego Lite remediation on HTTP 503 / empty channel group
    (`LLM-Gemini-aistudio` -> rebind to `LLM-Gemini-anti` or `LLM-Gemini-vertex`).
"""

from __future__ import annotations

import base64
import logging
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx
from PIL import Image

from consistency_harness.config import BaseStackSpec, HarnessConfig
from consistency_harness.inspector.frame_sampler import probe_video
from consistency_harness.models import ProviderName, ReceiptStage, VlmProviderName
from consistency_harness.providers.base import (
    CapabilityMismatchError,
    ImageGenRequest,
    ImageGenResult,
    ProviderConfigurationError,
    ProviderError,
    ReceiptLedger,
    SubmissionUnknownError,
    VLMAuditRequest,
    VLMAuditResult,
    compute_request_digest,
    image_file_to_data_uri,
    redact_secrets,
    video_file_to_data_uri,
)
from consistency_harness.providers.tokensfactory import parse_vlm_json_response

logger = logging.getLogger(__name__)

DEFAULT_CANGYUAN_IMAGE_MODEL = "gpt-image-2.6-sunburst"
FAST_CANGYUAN_IMAGE_MODEL = "gpt-image-2.6-flare"
HIGH_REF_CANGYUAN_IMAGE_MODEL = "gpt-image-2.6-sunburst-2k"
FALLBACK_CANGYUAN_IMAGE_MODEL = "gemini-nano-banana-3"
DEFAULT_CANGYUAN_VLM_MODEL = "gemini-3.8-flash"
HIGH_PRECISION_CANGYUAN_VLM_MODEL = "gemini-4-hydrogen"

_GPT_IMAGE_NO_QUALITY_MODELS: frozenset[str] = frozenset(
    {
        "gpt-image-2.6-sunburst",
        "gpt-image-2.6-flare",
        "gpt-image-2.6",
    }
)

_TERMINAL_SUCCESS: frozenset[str] = frozenset({"completed", "succeeded", "success"})
_TERMINAL_FAILURE: frozenset[str] = frozenset({"failed", "error", "cancelled", "canceled"})

_ALLOWED_SIZE_RATIOS: frozenset[str] = frozenset(
    {"1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "5:4", "4:5", "21:9"}
)

_CANGYUAN_VLM_REBIND_HINT = (
    "Cangyuan Gemini VLM key appears bound to an empty channel group (e.g. 'LLM-Gemini-aistudio', 0 channels). "
    "Remediation: Sign into https://ai.cangyuansuanli.cn/dashboard (via Ego Lite / ego-browser), "
    "create or rebind CANGYUAN_VISION_KEY under group 'LLM-Gemini-anti' (for gemini-3.8-flash / gemini-4-hydrogen) "
    "or 'LLM-Gemini-vertex', and save it to ~/.config/cangyuan/credentials.env (chmod 600). "
    "Note: Primary host agent-native Gemini vision (--vlm-mode agent-native) works at ¥0 without this key."
)


def _detect_image_format(raw: bytes) -> tuple[str, str]:
    """Detect `(pil_format, mime_type)` directly from downloaded bytes."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ("PNG", "image/png")
    if raw.startswith(b"\xff\xd8\xff"):
        return ("JPEG", "image/jpeg")
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return ("WEBP", "image/webp")
    with Image.open(BytesIO(raw)) as img:
        fmt = (img.format or "PNG").upper()
    mime_map = {"PNG": "image/png", "JPEG": "image/jpeg", "JPG": "image/jpeg", "WEBP": "image/webp"}
    return (fmt, mime_map.get(fmt, "image/png"))


def _resolve_size_ratio(request: ImageGenRequest) -> str:
    candidate = (request.size or request.aspect_ratio or "3:4").strip()
    if candidate in _ALLOWED_SIZE_RATIOS:
        return candidate
    ar = (request.aspect_ratio or "3:4").strip()
    if ar in _ALLOWED_SIZE_RATIOS:
        return ar
    return "3:4"


def estimate_cangyuan_image_cost_cny(model: str, base_stack: BaseStackSpec | None = None) -> float:
    spec = base_stack or BaseStackSpec()
    norm = (model or "").strip().lower()
    if norm == spec.cangyuan_image_default_model.lower():
        return float(spec.cangyuan_image_default_cost_cny)
    if norm == spec.cangyuan_image_fallback_model.lower():
        return float(spec.cangyuan_image_fallback_cost_cny)
    if norm == spec.cangyuan_image_high_ref_model.lower():
        return float(spec.cangyuan_image_high_ref_cost_cny)
    return float(spec.cangyuan_image_default_cost_cny)


def _collect_cangyuan_ref_uris(request: ImageGenRequest) -> list[str]:
    uris: list[str] = []
    extra_urls = request.metadata.get("reference_image_urls")
    if isinstance(extra_urls, list):
        for u in extra_urls:
            s = str(u).strip()
            if s:
                uris.append(s)
    for ref in request.reference_image_paths:
        ref_str = str(ref).strip()
        if ref_str.startswith(("http://", "https://", "data:image/")):
            uris.append(ref_str)
        else:
            uris.append(image_file_to_data_uri(Path(ref)))
    return uris


def build_cangyuan_image_payload(
    request: ImageGenRequest,
    *,
    model: str | None = None,
    base_stack: BaseStackSpec | None = None,
    async_mode: bool = True,
) -> dict[str, Any]:
    """Build exact live-verified Cangyuan `/v1/images/generations` JSON payload."""
    spec = base_stack or BaseStackSpec()
    resolved_model = (model or request.model or spec.cangyuan_image_default_model).strip()
    ref_uris = _collect_cangyuan_ref_uris(request)

    is_primary = resolved_model == spec.cangyuan_image_default_model
    is_nano_banana = (spec.image_payload == "quality" if is_primary
                      else resolved_model == spec.cangyuan_image_fallback_model)
    is_gpt_2_6_base = resolved_model.lower() in _GPT_IMAGE_NO_QUALITY_MODELS
    is_gpt_2_6_high_ref = resolved_model.lower() == spec.cangyuan_image_high_ref_model.lower()

    if is_primary:
        max_refs = spec.cangyuan_image_default_max_refs
    elif is_nano_banana:
        max_refs = spec.cangyuan_image_fallback_max_refs
    elif is_gpt_2_6_high_ref:
        max_refs = spec.cangyuan_image_high_ref_max_refs
    else:
        max_refs = spec.cangyuan_image_default_max_refs

    if len(ref_uris) > max_refs:
        raise CapabilityMismatchError(
            f"Cangyuan model '{resolved_model}' supports at most {max_refs} reference images "
            f"(got {len(ref_uris)}; refusing to silently drop references).",
            provider=ProviderName.CANGYUAN.value,
        )

    prompt_text = (request.prompt or "").strip()
    if not prompt_text:
        raise CapabilityMismatchError(
            "Cangyuan image generation requires a non-empty prompt.",
            provider=ProviderName.CANGYUAN.value,
        )
    if request.negative_prompt:
        prompt_text = f"{prompt_text}\nNegative constraints: {request.negative_prompt.strip()}"

    payload: dict[str, Any] = {
        "model": resolved_model,
        "prompt": prompt_text,
        "size": _resolve_size_ratio(request),
        "async": bool(async_mode),
    }

    if ref_uris:
        # Live-verified contract: plural `images` array (NEVER singular `image`)
        payload["images"] = ref_uris

    if is_nano_banana:
        req_q = (request.resolution or spec.cangyuan_image_fallback_quality or "2k").strip().lower()
        if req_q not in {"1k", "2k", "4k"}:
            req_q = spec.cangyuan_image_fallback_quality.lower()
        payload["quality"] = req_q
    elif is_gpt_2_6_base:
        # Live-verified contract: NEVER send quality/aspect_ratio/stream/etc. to sunburst/flare!
        payload["output_format"] = "png"
        for forbidden in spec.cangyuan_image_forbidden_params:
            payload.pop(forbidden, None)
    else:
        payload["output_format"] = "png"

    return payload


def _extract_cangyuan_image_item(body: dict[str, Any]) -> tuple[bytes | None, str | None]:
    """Return `(raw_bytes, remote_url)` from a Cangyuan sync/poll response body."""
    candidates: list[Any] = []
    if isinstance(body.get("data"), list):
        candidates.extend(body["data"])
    elif isinstance(body.get("data"), dict):
        inner = body["data"]
        if isinstance(inner.get("data"), list):
            candidates.extend(inner["data"])
        elif isinstance(inner.get("images"), list):
            candidates.extend(inner["images"])
        elif isinstance(inner.get("results"), list):
            candidates.extend(inner["results"])
        else:
            candidates.append(inner)
    if isinstance(body.get("images"), list):
        candidates.extend(body["images"])
    if isinstance(body.get("results"), list):
        candidates.extend(body["results"])

    for item in candidates:
        if isinstance(item, str) and item.startswith(("http://", "https://")):
            return (None, item)
        if not isinstance(item, dict):
            continue
        b64 = item.get("b64_json") or item.get("base64")
        if isinstance(b64, str) and b64.strip():
            raw_b64 = b64.split(",", 1)[-1] if b64.startswith("data:") else b64
            return (base64.b64decode(raw_b64), None)
        url = item.get("url") or item.get("image_url")
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            return (None, url)

    top_url = body.get("url") or body.get("image_url")
    if isinstance(top_url, str) and top_url.startswith(("http://", "https://")):
        return (None, top_url)
    return (None, None)


def _extract_task_id(body: dict[str, Any]) -> str | None:
    if isinstance(body.get("task_id"), str) and body["task_id"].strip():
        return body["task_id"].strip()
    if isinstance(body.get("id"), str) and body["id"].strip():
        return body["id"].strip()
    data = body.get("data")
    if isinstance(data, dict):
        for key in ("task_id", "id"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _extract_status(body: dict[str, Any]) -> str:
    data = body.get("data")
    if isinstance(data, dict) and data.get("status"):
        return str(data["status"]).strip().lower()
    if body.get("status"):
        return str(body["status"]).strip().lower()
    return ""


class CangyuanImageProvider:
    """Live 沧元算力 (Cangyuan) Image Generation & Multi-Ref Edit adapter (`ImageProvider`)."""

    provider_name: ProviderName = ProviderName.CANGYUAN

    def __init__(
        self,
        config: HarnessConfig,
        *,
        ledger: ReceiptLedger | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        poll_interval_sec: float | None = None,
        max_poll_wait_sec: float | None = None,
        enable_fallback: bool = True,
        timeout_sec: float = 180.0,
    ) -> None:
        self.config = config
        self.ledger = ledger or ReceiptLedger(config)
        self._transport = transport
        self._external_client = client
        self._sleep = sleep_fn
        self.poll_interval_sec = float(
            poll_interval_sec
            if poll_interval_sec is not None
            else config.base_stack.cangyuan_image_poll_interval_sec
        )
        self.max_poll_wait_sec = float(
            max_poll_wait_sec
            if max_poll_wait_sec is not None
            else config.base_stack.cangyuan_image_max_poll_wait_sec
        )
        self.enable_fallback = bool(enable_fallback)
        self.timeout_sec = float(timeout_sec)

    @property
    def base_url(self) -> str:
        # Always use direct-api endpoint for Base64 multi-ref reliability
        return self.config.cangyuan.direct_base_url.rstrip("/")

    def _require_api_key(self) -> str:
        secret = self.config.cangyuan.image_api_key
        if secret is None or not secret.get_secret_value().strip():
            raise ProviderConfigurationError(
                "Cangyuan image API key (CANGYUAN_IMAGE_API_KEY in ~/.config/cangyuan/image_keys.env) "
                "is not configured.",
                provider=ProviderName.CANGYUAN.value,
            )
        return secret.get_secret_value().strip()

    def _make_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        return httpx.Client(transport=self._transport, timeout=self.timeout_sec, follow_redirects=False)

    def _download_bytes_safely(self, client: httpx.Client, url: str, api_key: str) -> bytes:
        base_host = urlparse(self.base_url).netloc.lower()
        target_host = urlparse(url).netloc.lower()
        headers: dict[str, str] = {}
        if target_host and target_host == base_host:
            headers["Authorization"] = self.config.base_stack.authorization("image", api_key)

        current_url = url
        for _ in range(5):
            cur_host = urlparse(current_url).netloc.lower()
            req_headers = dict(headers) if cur_host == base_host else {}
            resp = client.get(current_url, headers=req_headers)
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    break
                current_url = loc
                continue
            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:300], [api_key])
                raise ProviderError(
                    f"Cangyuan image download failed (HTTP {resp.status_code}): {safe_body}",
                    provider=ProviderName.CANGYUAN.value,
                    status_code=resp.status_code,
                    retryable=resp.status_code in (429, 502, 503, 504),
                )
            return resp.content

        raise ProviderError(
            "Too many redirects downloading Cangyuan generated image.",
            provider=ProviderName.CANGYUAN.value,
        )

    def _save_image_bytes(self, raw: bytes, out_path: Path) -> tuple[int, int, str, str]:
        src_fmt, src_mime = _detect_image_format(raw)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix.lower()
        with Image.open(BytesIO(raw)) as img:
            w, h = img.size
            if (suffix == ".png" and src_fmt == "PNG") or (
                suffix in (".jpg", ".jpeg") and src_fmt == "JPEG"
            ) or (suffix == ".webp" and src_fmt == "WEBP"):
                out_path.write_bytes(raw)
                final_mime = src_mime
            elif suffix == ".png":
                img.convert("RGBA" if img.mode == "RGBA" else "RGB").save(out_path, format="PNG")
                final_mime = "image/png"
            elif suffix in (".jpg", ".jpeg"):
                img.convert("RGB").save(out_path, format="JPEG", quality=95)
                final_mime = "image/jpeg"
            else:
                out_path.write_bytes(raw)
                final_mime = src_mime
        return (w, h, final_mime, src_fmt)

    def _run_single_model(
        self,
        request: ImageGenRequest,
        *,
        model: str,
        idempotency_key: str | None,
    ) -> ImageGenResult:
        spec = self.config.base_stack
        payload = build_cangyuan_image_payload(request, model=model, base_stack=spec, async_mode=True)
        est_cost = estimate_cangyuan_image_cost_cny(model, spec)
        out_path = Path(request.output_path)

        digest = compute_request_digest(
            {
                "provider": ProviderName.CANGYUAN.value,
                "route": spec.profile_digest,
                "model": model,
                "prompt": payload["prompt"],
                "size": payload["size"],
                "quality": payload.get("quality"),
                "ref_count": len(payload.get("images", [])),
                "refs": [str(p) for p in request.reference_image_paths],
            }
        )
        rec, should_submit = self.ledger.pre_submit(
            provider=ProviderName.CANGYUAN,
            model=model,
            stage=ReceiptStage.KEYFRAME,
            request_digest=digest,
            estimated_cost_cny=est_cost,
            idempotency_key=idempotency_key,
            shot_id=request.resolved_shot_id(),
            candidate_id=request.candidate_id,
            attempt_number=request.attempt_number,
        )

        if not should_submit and rec.state == "succeeded" and rec.output_path and Path(rec.output_path).is_file():
            with Image.open(rec.output_path) as im:
                w, h = im.size
            return ImageGenResult(
                image_path=Path(rec.output_path),
                provider=ProviderName.CANGYUAN,
                model=model,
                width=w,
                height=h,
                cost_cny=rec.cost_cny,
                receipt_id=rec.receipt_id,
                external_task_id=rec.external_task_id,
                metadata={
                    "idempotent_hit": True,
                    "winner_model": model,
                    "remote_url": rec.remote_url,
                },
            )

        api_key = self._require_api_key()
        headers = {
            "Authorization": self.config.base_stack.authorization("image", api_key),
            "Content-Type": "application/json",
        }
        client = self._make_client()
        close_client = self._external_client is None
        try:
            task_id = rec.external_task_id if (not should_submit and rec.state == "accepted") else None
            raw_bytes: bytes | None = None
            remote_url: str | None = None

            if task_id is None:
                submit_url = f"{self.base_url}{spec.cangyuan_image_generate_path}"
                try:
                    resp = client.post(submit_url, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    safe_msg = redact_secrets(str(exc), [api_key])
                    self.ledger.mark_submission_unknown(rec.idempotency_key, error_message=safe_msg)
                    raise SubmissionUnknownError(
                        f"Cangyuan image request outcome unknown: {safe_msg}",
                        provider=ProviderName.CANGYUAN.value,
                        receipt_id=rec.receipt_id,
                    ) from exc

                if resp.status_code >= 400:
                    safe_body = redact_secrets(resp.text[:500], [api_key])
                    # Confirmed non-billable HTTP rejections (4xx, 503 no channel) -> mark failed so fallback can run cleanly
                    if resp.status_code in (502, 504):
                        self.ledger.mark_submission_unknown(
                            rec.idempotency_key,
                            error_message=f"HTTP {resp.status_code}: {safe_body}",
                        )
                        raise SubmissionUnknownError(
                            f"Cangyuan image gateway timeout/unknown (HTTP {resp.status_code}): {safe_body}",
                            provider=ProviderName.CANGYUAN.value,
                            status_code=resp.status_code,
                            receipt_id=rec.receipt_id,
                        )
                    self.ledger.mark_failed(
                        rec.idempotency_key,
                        error_message=f"HTTP {resp.status_code}: {safe_body}",
                    )
                    retryable_or_model = resp.status_code in (404, 429, 500, 503) or any(
                        tok in safe_body.lower()
                        for tok in ("model", "channel", "group", "unavailable", "rate")
                    )
                    raise ProviderError(
                        f"Cangyuan image generation failed (HTTP {resp.status_code}, model={model}): {safe_body}",
                        provider=ProviderName.CANGYUAN.value,
                        status_code=resp.status_code,
                        retryable=retryable_or_model,
                        receipt_id=rec.receipt_id,
                    )

                body = resp.json()
                raw_bytes, remote_url = _extract_cangyuan_image_item(body)
                if raw_bytes is None and remote_url is None:
                    task_id = _extract_task_id(body)
                    if not task_id:
                        self.ledger.mark_failed(
                            rec.idempotency_key,
                            error_message="Cangyuan response contained neither image data nor task_id.",
                        )
                        raise ProviderError(
                            f"Cangyuan response missing image data and task_id (model={model}).",
                            provider=ProviderName.CANGYUAN.value,
                            retryable=True,
                            receipt_id=rec.receipt_id,
                        )
                    # Persist task_id BEFORE polling!
                    self.ledger.mark_accepted(rec.idempotency_key, external_task_id=task_id)

            # Poll async task if needed
            if raw_bytes is None and remote_url is None and task_id is not None:
                poll_path = spec.cangyuan_image_poll_path.format(task_id=task_id)
                poll_url = f"{self.base_url}{poll_path}"
                waited = 0.0
                while True:
                    try:
                        poll_resp = client.get(poll_url, headers={"Authorization": self.config.base_stack.authorization("image", api_key)})
                    except httpx.HTTPError as exc:
                        safe_msg = redact_secrets(str(exc), [api_key])
                        raise ProviderError(
                            f"Cangyuan image poll error (task_id={task_id}): {safe_msg}",
                            provider=ProviderName.CANGYUAN.value,
                            retryable=True,
                            receipt_id=rec.receipt_id,
                        ) from exc

                    if poll_resp.status_code >= 400:
                        safe_body = redact_secrets(poll_resp.text[:400], [api_key])
                        raise ProviderError(
                            f"Cangyuan image poll failed (HTTP {poll_resp.status_code}, task_id={task_id}): {safe_body}",
                            provider=ProviderName.CANGYUAN.value,
                            status_code=poll_resp.status_code,
                            retryable=poll_resp.status_code in (429, 500, 502, 503, 504),
                            receipt_id=rec.receipt_id,
                        )

                    poll_body = poll_resp.json()
                    status = _extract_status(poll_body)
                    raw_bytes, remote_url = _extract_cangyuan_image_item(poll_body)

                    if status in _TERMINAL_FAILURE:
                        err_detail = str(
                            (poll_body.get("data") or {}).get("error")
                            if isinstance(poll_body.get("data"), dict)
                            else poll_body.get("error") or poll_body.get("message") or status
                        )
                        self.ledger.mark_failed(
                            rec.idempotency_key,
                            error_message=f"Task {task_id} failed: {err_detail}",
                            external_task_id=task_id,
                        )
                        raise ProviderError(
                            f"Cangyuan image task '{task_id}' failed (model={model}): {err_detail}",
                            provider=ProviderName.CANGYUAN.value,
                            retryable=True,
                            receipt_id=rec.receipt_id,
                        )

                    if (status in _TERMINAL_SUCCESS) or (raw_bytes is not None) or (remote_url is not None):
                        break

                    if waited >= self.max_poll_wait_sec:
                        raise ProviderError(
                            f"Cangyuan image task '{task_id}' timed out after {waited:.0f}s (model={model}).",
                            provider=ProviderName.CANGYUAN.value,
                            retryable=True,
                            receipt_id=rec.receipt_id,
                        )
                    self._sleep(self.poll_interval_sec)
                    waited += self.poll_interval_sec

            if raw_bytes is None and remote_url is not None:
                raw_bytes = self._download_bytes_safely(client, remote_url, api_key)

            if not raw_bytes:
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message="Cangyuan completed without returning image bytes.",
                    external_task_id=task_id,
                )
                raise ProviderError(
                    f"Cangyuan image generation returned empty bytes (model={model}).",
                    provider=ProviderName.CANGYUAN.value,
                    retryable=True,
                    receipt_id=rec.receipt_id,
                )

            w, h, final_mime, src_fmt = self._save_image_bytes(raw_bytes, out_path)
            self.ledger.mark_succeeded(
                rec.idempotency_key,
                cost_cny=est_cost,
                external_task_id=task_id,
                output_path=out_path,
                remote_url=remote_url,
            )
            return ImageGenResult(
                image_path=out_path,
                provider=ProviderName.CANGYUAN,
                model=model,
                width=w,
                height=h,
                cost_cny=est_cost,
                receipt_id=rec.receipt_id,
                external_task_id=task_id,
                mime_type=final_mime,
                metadata={
                    "winner_model": model,
                    "source_format": src_fmt,
                    "remote_url": remote_url,
                    "fallback_triggered": False,
                },
            )
        finally:
            if close_client:
                client.close()

    def generate_keyframe(self, request: ImageGenRequest) -> ImageGenResult:
        """Generate a 2K keyframe via Cangyuan (`gpt-image-2.6-sunburst` default -> `gemini-nano-banana-3` fallback)."""
        spec = self.config.base_stack
        self.config.require_channel_access("image")
        use_fallback_explicit = bool(request.metadata.get("use_fallback_model", False))
        ref_count = len(request.reference_image_paths) + len(
            request.metadata.get("reference_image_urls") or []
        )

        if use_fallback_explicit and not spec.image_fallback_enabled:
            raise ValueError("This image route has no fallback model.")
        if use_fallback_explicit:
            primary_model = spec.cangyuan_image_fallback_model
        elif request.model:
            primary_model = request.model.strip()
        elif spec.image_fallback_enabled and ref_count > spec.cangyuan_image_default_max_refs and ref_count <= spec.cangyuan_image_fallback_max_refs:
            primary_model = spec.cangyuan_image_fallback_model
        else:
            primary_model = spec.cangyuan_image_default_model

        try:
            result = self._run_single_model(
                request,
                model=primary_model,
                idempotency_key=request.idempotency_key,
            )
            logger.info("Cangyuan image generation succeeded with winner model '%s'", result.model)
            return result
        except (CapabilityMismatchError, SubmissionUnknownError):
            raise
        except ProviderError as primary_exc:
            can_fallback = (
                self.enable_fallback and spec.image_fallback_enabled
                and primary_exc.retryable
                and primary_model.lower() != spec.cangyuan_image_fallback_model.lower()
            )
            if not can_fallback:
                raise

            fallback_model = spec.cangyuan_image_fallback_model
            logger.warning(
                "Cangyuan primary model '%s' failed (%s); falling back to '%s' (quality=%s).",
                primary_model,
                primary_exc,
                fallback_model,
                spec.cangyuan_image_fallback_quality,
            )
            fb_idem = f"{request.idempotency_key}_fb_nb3" if request.idempotency_key else None
            fb_res = self._run_single_model(
                request,
                model=fallback_model,
                idempotency_key=fb_idem,
            )
            fb_res.metadata["fallback_triggered"] = True
            fb_res.metadata["primary_model_attempted"] = primary_model
            fb_res.metadata["primary_error"] = str(primary_exc)[:300]
            fb_res.metadata["winner_model"] = fallback_model
            return fb_res


class CangyuanVLMProvider:
    """Fallback 沧元算力 (Cangyuan) Gemini Multimodal Video/Image Auditor (`VLMProvider`).

    Use ONLY when the host agent lacks native Gemini multimodal reading or batch API
    automation is explicitly required.
    """

    provider_name: VlmProviderName = VlmProviderName.CANGYUAN
    default_model: str = DEFAULT_CANGYUAN_VLM_MODEL

    def __init__(
        self,
        config: HarnessConfig,
        *,
        ledger: ReceiptLedger | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        timeout_sec: float = 180.0,
    ) -> None:
        self.config = config
        self.ledger = ledger or ReceiptLedger(config)
        self._transport = transport
        self._external_client = client
        self.timeout_sec = float(timeout_sec)
        self.default_model = config.base_stack.cangyuan_vlm_default_model

    @property
    def base_url(self) -> str:
        return (self.config.cangyuan.vision_base_url or self.config.cangyuan.direct_base_url).rstrip("/")

    def _require_vlm_key(self) -> str:
        secret = self.config.cangyuan.vlm_api_key
        if secret is None or not secret.get_secret_value().strip():
            raise ProviderConfigurationError(
                "Cangyuan VLM API key (CANGYUAN_VLM_API_KEY / CANGYUAN_VISION_KEY in "
                "~/.config/cangyuan/credentials.env) is not configured. "
                "Prefer host agent-native Gemini vision (--vlm-mode agent-native) at ¥0, "
                "or configure a Cangyuan key bound to group 'LLM-Gemini-anti' or 'LLM-Gemini-vertex'.",
                provider=VlmProviderName.CANGYUAN.value,
            )
        return secret.get_secret_value().strip()

    def _make_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        return httpx.Client(transport=self._transport, timeout=self.timeout_sec)

    def _build_content_parts(self, request: VLMAuditRequest | Any) -> tuple[list[dict[str, Any]], int]:
        spec = self.config.base_stack
        max_bytes = int(spec.cangyuan_vlm_max_attachment_mb * 1024 * 1024)
        max_duration = float(spec.cangyuan_vlm_max_duration_sec)

        prompt_text = str(getattr(request, "prompt", "") or "").strip()
        parts: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        frames_inspected = 0

        # Canonical reference images
        for ref_path in list(getattr(request, "reference_image_paths", []) or []):
            p = Path(ref_path)
            if p.is_file():
                if p.stat().st_size > max_bytes:
                    raise CapabilityMismatchError(
                        f"Reference image '{p.name}' exceeds Cangyuan VLM {spec.cangyuan_vlm_max_attachment_mb:.0f} MB limit.",
                        provider=VlmProviderName.CANGYUAN.value,
                    )
                parts.append({"type": "image_url", "image_url": {"url": image_file_to_data_uri(p)}})

        # Video input (enforce <=12MB and <=180s hard limits!)
        video_url = getattr(request, "video_url", None)
        video_path = getattr(request, "video_path", None)
        if video_url:
            parts.append({"type": "video_url", "video_url": {"url": str(video_url)}})
            frames_inspected = max(frames_inspected, 1)
        elif video_path:
            vp = Path(video_path)
            if not vp.is_file():
                raise FileNotFoundError(f"Video file not found for Cangyuan VLM audit: {vp}")
            size_bytes = vp.stat().st_size
            if size_bytes > max_bytes:
                raise CapabilityMismatchError(
                    f"Video '{vp.name}' is {size_bytes / (1024 * 1024):.2f} MB, exceeding Cangyuan Gemini VLM "
                    f"limit of {spec.cangyuan_vlm_max_attachment_mb:.0f} MB (never silently dropped).",
                    provider=VlmProviderName.CANGYUAN.value,
                )
            probed = probe_video(vp)
            if probed.valid_stream and probed.duration_sec > max_duration:
                raise CapabilityMismatchError(
                    f"Video '{vp.name}' duration is {probed.duration_sec:.1f}s, exceeding Cangyuan Gemini VLM "
                    f"limit of {max_duration:.0f}s (never silently truncated).",
                    provider=VlmProviderName.CANGYUAN.value,
                )
            data_uri = video_file_to_data_uri(vp, max_bytes=max_bytes)
            parts.append({"type": "video_url", "video_url": {"url": data_uri}})
            frames_inspected = max(frames_inspected, 1)

        # Candidate image frames (or contact sheet)
        cand_paths = list(
            getattr(request, "candidate_image_paths", None)
            or getattr(request, "sample_frame_paths", None)
            or []
        )
        for cp in cand_paths:
            p = Path(cp)
            if p.is_file():
                if p.stat().st_size > max_bytes:
                    raise CapabilityMismatchError(
                        f"Candidate frame '{p.name}' exceeds Cangyuan VLM {spec.cangyuan_vlm_max_attachment_mb:.0f} MB limit.",
                        provider=VlmProviderName.CANGYUAN.value,
                    )
                parts.append({"type": "image_url", "image_url": {"url": image_file_to_data_uri(p)}})
                frames_inspected += 1

        return (parts, frames_inspected)

    def audit_visual(self, request: VLMAuditRequest | Any) -> VLMAuditResult:
        """Audit candidate frames/video via Cangyuan Gemini OpenAI-compatible chat endpoint."""
        spec = self.config.base_stack
        self.config.require_channel_access("vision")
        model = str(getattr(request, "model", None) or spec.cangyuan_vlm_default_model).strip()
        parts, frames_inspected = self._build_content_parts(request)
        est_cost = spec.vision_cost_cny

        digest = compute_request_digest(
            {
                "provider": VlmProviderName.CANGYUAN.value,
                "route": spec.profile_digest,
                "model": model,
                "prompt": str(getattr(request, "prompt", ""))[:2000],
                "frames": frames_inspected,
                "video": str(getattr(request, "video_path", "") or getattr(request, "video_url", "")),
            }
        )
        resolved_shot_id = (
            request.resolved_shot_id()
            if hasattr(request, "resolved_shot_id") and callable(request.resolved_shot_id)
            else getattr(request, "shot_id", None)
        )
        rec, _ = self.ledger.pre_submit(
            provider=ProviderName.CANGYUAN,
            model=model,
            stage=ReceiptStage.VLM_AUDIT,
            request_digest=digest,
            estimated_cost_cny=est_cost,
            idempotency_key=getattr(request, "idempotency_key", None),
            shot_id=resolved_shot_id,
            candidate_id=getattr(request, "candidate_id", None),
        )

        api_key = self._require_vlm_key()
        endpoint = f"{self.base_url}{spec.cangyuan_vlm_openai_chat_path}"
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": int(getattr(request, "max_tokens", 2048) or 2048),
            "messages": [
                {
                    "role": "user",
                    "content": parts,
                }
            ],
        }
        headers = {
            "Authorization": self.config.base_stack.authorization("vision", api_key),
            "Content-Type": "application/json",
        }

        client = self._make_client()
        close_client = self._external_client is None
        try:
            try:
                resp = client.post(endpoint, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                safe_msg = redact_secrets(str(exc), [api_key])
                self.ledger.mark_failed(rec.idempotency_key, error_message=safe_msg)
                raise ProviderError(
                    f"Cangyuan VLM network error: {safe_msg}",
                    provider=VlmProviderName.CANGYUAN.value,
                    retryable=True,
                    receipt_id=rec.receipt_id,
                ) from exc

            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:500], [api_key])
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message=f"HTTP {resp.status_code}: {safe_body}",
                )
                is_empty_group = (
                    resp.status_code == 503
                    or "no available channel" in safe_body.lower()
                    or "llm-gemini-aistudio" in safe_body.lower()
                    or (self.config.cangyuan.vlm_group or "").strip() == "LLM-Gemini-aistudio"
                )
                if is_empty_group and "vision" not in spec.external_stages:
                    raise ProviderError(
                        f"Cangyuan VLM failed (HTTP {resp.status_code}): {safe_body}. {_CANGYUAN_VLM_REBIND_HINT}",
                        provider=VlmProviderName.CANGYUAN.value,
                        status_code=resp.status_code,
                        retryable=False,
                        receipt_id=rec.receipt_id,
                    )
                raise ProviderError(
                    f"Cangyuan VLM failed (HTTP {resp.status_code}, model={model}): {safe_body}",
                    provider=VlmProviderName.CANGYUAN.value,
                    status_code=resp.status_code,
                    retryable=resp.status_code in (429, 500, 502, 504),
                    receipt_id=rec.receipt_id,
                )

            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                self.ledger.mark_failed(rec.idempotency_key, error_message="Empty VLM choices.")
                raise ProviderError(
                    "Cangyuan VLM returned zero choices.",
                    provider=VlmProviderName.CANGYUAN.value,
                    receipt_id=rec.receipt_id,
                )
            choice = choices[0]
            finish_reason = choice.get("finish_reason")
            content = (choice.get("message") or {}).get("content") or ""
            if isinstance(content, list):
                content = "\n".join(
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, dict) and item.get("text")
                )
            if str(finish_reason).lower() == "length":
                self.ledger.mark_failed(rec.idempotency_key, error_message="Truncated response (finish_reason=length)")
                raise ProviderError(
                    "Cangyuan VLM response truncated (finish_reason='length').",
                    provider=VlmProviderName.CANGYUAN.value,
                    receipt_id=rec.receipt_id,
                )

            result = parse_vlm_json_response(
                str(content),
                provider=VlmProviderName.CANGYUAN,
                model=model,
                frames_inspected=frames_inspected,
                cost_cny=est_cost,
                rubric_version=str(getattr(request, "rubric_version", "1.0")),
                receipt_id=rec.receipt_id,
                finish_reason=str(finish_reason) if finish_reason else None,
            )
            self.ledger.mark_succeeded(rec.idempotency_key, cost_cny=est_cost)
            return result
        finally:
            if close_client:
                client.close()


__all__ = [
    "DEFAULT_CANGYUAN_IMAGE_MODEL",
    "FAST_CANGYUAN_IMAGE_MODEL",
    "HIGH_REF_CANGYUAN_IMAGE_MODEL",
    "FALLBACK_CANGYUAN_IMAGE_MODEL",
    "DEFAULT_CANGYUAN_VLM_MODEL",
    "HIGH_PRECISION_CANGYUAN_VLM_MODEL",
    "estimate_cangyuan_image_cost_cny",
    "build_cangyuan_image_payload",
    "CangyuanImageProvider",
    "CangyuanVLMProvider",
]
