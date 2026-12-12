"""Yunwu AI production adapter (Multi-Ref Keyframe up to 14 images + Gemini Pro VLM).

Implements:
- `ImageProvider`: `POST /v1beta/models/gemini-3.1-flash-image-preview:generateContent`
  accepting up to 14 simultaneous inline PNG reference images at `1K` / `2K` / `4K`.
- `VLMProvider`: `POST /v1beta/models/gemini-3.1-pro-preview:generateContent`
  supporting multi-frame PNGs and inline MP4 up to 50 MiB, stripping `thought=True`
  reasoning parts before extracting the structured JSON audit answer.

Note: On hosts where Yunwu reports an account-migration notice, `ProviderRegistry`
defaults `"auto"` routing to `tokensfactory` while keeping `YunwuProvider` cleanly
configurable and ready whenever a valid Yunwu key is supplied.
"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from consistency_harness.config import HarnessConfig
from consistency_harness.models import ProviderName, ReceiptStage, VlmProviderName
from consistency_harness.providers.base import (
    ImageGenRequest,
    ImageGenResult,
    ProviderConfigurationError,
    ProviderError,
    ReceiptLedger,
    SubmissionUnknownError,
    VLMAuditRequest,
    VLMAuditResult,
    compute_request_digest,
    redact_secrets,
)
from consistency_harness.providers.tokensfactory import parse_vlm_json_response

DEFAULT_YUNWU_IMAGE_MODEL = "gemini-3.1-flash-image-preview"
DEFAULT_YUNWU_VLM_MODEL = "gemini-3.1-pro-preview"
MAX_YUNWU_REF_IMAGES = 14
MAX_YUNWU_VIDEO_BYTES = 50 * 1024 * 1024

SUPPORTED_YUNWU_ASPECT_RATIOS: frozenset[str] = frozenset(
    {"1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"}
)


def _auto_resolution(max_dim: int, requested: str | None) -> str:
    if requested and requested.upper() in ("1K", "2K", "4K"):
        return requested.upper()
    if max_dim >= 3000:
        return "4K"
    if max_dim >= 1500:
        return "2K"
    return "2K"


def _encode_png_b64(path: Path) -> tuple[str, int]:
    with Image.open(path) as img:
        w, h = img.size
        buf = BytesIO()
        img.convert("RGBA" if img.mode == "RGBA" else "RGB").save(buf, format="PNG")
    return (base64.b64encode(buf.getvalue()).decode("ascii"), max(w, h))


def _extract_gemini_image_bytes(response: dict[str, Any]) -> bytes | None:
    for candidate in response.get("candidates", []) or []:
        content = candidate.get("content") or {}
        for part in content.get("parts", []) or []:
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                return base64.b64decode(inline["data"])
    return None


def _extract_gemini_answer_text(response: dict[str, Any]) -> str:
    """Extract final non-thought text part from Gemini (including thinking models)."""
    candidates = response.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    answer_parts = [
        p for p in parts if isinstance(p, dict) and not p.get("thought", False) and p.get("text")
    ]
    if not answer_parts:
        answer_parts = [p for p in parts if isinstance(p, dict) and p.get("text")]
    return str(answer_parts[-1]["text"]).strip() if answer_parts else ""


def build_yunwu_image_payload(request: ImageGenRequest) -> dict[str, Any]:
    """Build exact Gemini native `:generateContent` payload for Yunwu multi-ref images."""
    if len(request.reference_image_paths) > MAX_YUNWU_REF_IMAGES:
        raise ValueError(
            f"Yunwu supports at most {MAX_YUNWU_REF_IMAGES} reference images "
            f"(got {len(request.reference_image_paths)}; never silently truncated)."
        )

    parts: list[dict[str, Any]] = []
    max_dim = 0
    for ref_path in request.reference_image_paths:
        p = Path(ref_path)
        if not p.is_file():
            raise FileNotFoundError(f"Yunwu reference image not found: {p}")
        b64, dim = _encode_png_b64(p)
        max_dim = max(max_dim, dim)
        parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})

    prompt_text = request.prompt
    if request.negative_prompt:
        prompt_text = f"{prompt_text}\nNegative constraints: {request.negative_prompt}"
    parts.append({"text": prompt_text})

    aspect_ratio = (request.aspect_ratio or "9:16").strip()
    if aspect_ratio not in SUPPORTED_YUNWU_ASPECT_RATIOS:
        aspect_ratio = "9:16"
    image_size = _auto_resolution(max_dim, request.resolution)

    return {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {
                "imageSize": image_size,
                "aspectRatio": aspect_ratio,
            },
        },
    }


class YunwuProvider:
    """Live Yunwu AI adapter implementing `ImageProvider` and `VLMProvider`."""

    provider_name: ProviderName = ProviderName.YUNWU
    vlm_provider_name: VlmProviderName = VlmProviderName.YUNWU

    def __init__(
        self,
        config: HarnessConfig,
        *,
        ledger: ReceiptLedger | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        timeout_sec: float = 300.0,
    ) -> None:
        self.config = config
        self.ledger = ledger or ReceiptLedger(config)
        self._transport = transport
        self._external_client = client
        self.timeout_sec = float(timeout_sec)

    @property
    def base_url(self) -> str:
        return self.config.yunwu.base_url.rstrip("/")

    def _require_api_key(self) -> str:
        secret = self.config.yunwu.api_key
        if secret is None or not secret.get_secret_value().strip():
            raise ProviderConfigurationError(
                "Yunwu API key (IMAGE_API_KEY / YUNWU_API_KEY) is not configured.",
                provider=ProviderName.YUNWU.value,
            )
        return secret.get_secret_value().strip()

    def _auth_headers(self, api_key: str) -> dict[str, str]:
        if "generativelanguage.googleapis.com" in self.base_url:
            return {"Content-Type": "application/json", "x-goog-api-key": api_key}
        return {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    def _make_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        return httpx.Client(transport=self._transport, timeout=self.timeout_sec)

    def generate_keyframe(self, request: ImageGenRequest) -> ImageGenResult:
        """Synthesize a multi-ref keyframe (up to 14 refs, 1K/2K/4K) via Yunwu."""
        model = (request.model or DEFAULT_YUNWU_IMAGE_MODEL).strip()
        payload = build_yunwu_image_payload(request)
        est_cost = 0.25
        out_path = Path(request.output_path)

        digest = compute_request_digest(
            {
                "model": model,
                "prompt": request.prompt,
                "aspect_ratio": request.aspect_ratio,
                "resolution": request.resolution,
                "refs": [str(p) for p in request.reference_image_paths],
            }
        )
        rec, should_submit = self.ledger.pre_submit(
            provider=ProviderName.YUNWU,
            model=model,
            stage=ReceiptStage.KEYFRAME,
            request_digest=digest,
            estimated_cost_cny=est_cost,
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
                provider=ProviderName.YUNWU,
                model=model,
                width=w,
                height=h,
                cost_cny=rec.cost_cny,
                receipt_id=rec.receipt_id,
                metadata={"idempotent_hit": True},
            )

        api_key = self._require_api_key()
        endpoint = f"{self.base_url}/v1beta/models/{model}:generateContent"
        client = self._make_client()
        close_client = self._external_client is None
        try:
            try:
                resp = client.post(endpoint, headers=self._auth_headers(api_key), json=payload)
            except httpx.HTTPError as exc:
                safe_msg = redact_secrets(str(exc), [api_key])
                self.ledger.mark_submission_unknown(rec.idempotency_key, error_message=safe_msg)
                raise SubmissionUnknownError(
                    f"Yunwu image request outcome unknown: {safe_msg}",
                    provider=ProviderName.YUNWU.value,
                    receipt_id=rec.receipt_id,
                ) from exc

            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:400], [api_key])
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message=f"HTTP {resp.status_code}: {safe_body}",
                )
                hint = (
                    " (Account migration detected — route via TokensFactory fallback.)"
                    if "migrat" in safe_body.lower() or "迁移" in safe_body
                    else ""
                )
                raise ProviderError(
                    f"Yunwu image generation failed (HTTP {resp.status_code}): {safe_body}{hint}",
                    provider=ProviderName.YUNWU.value,
                    status_code=resp.status_code,
                    retryable=resp.status_code in (429, 502, 503, 504),
                    receipt_id=rec.receipt_id,
                )

            parsed = resp.json()
            img_bytes = _extract_gemini_image_bytes(parsed)
            if not img_bytes:
                candidates = parsed.get("candidates") or []
                finish = candidates[0].get("finishReason") if candidates else None
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message=f"No image bytes returned (finishReason={finish})",
                )
                raise ProviderError(
                    f"Yunwu response contained no generated image (finishReason={finish}).",
                    provider=ProviderName.YUNWU.value,
                    receipt_id=rec.receipt_id,
                )

            out_path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(BytesIO(img_bytes)) as im:
                if im.mode == "RGBA":
                    rgb = Image.new("RGB", im.size, (255, 255, 255))
                    rgb.paste(im, mask=im.split()[3])
                    rgb.save(out_path, format="PNG")
                else:
                    im.convert("RGB").save(out_path, format="PNG")
                w, h = im.size

            self.ledger.mark_succeeded(rec.idempotency_key, cost_cny=est_cost, output_path=out_path)
            return ImageGenResult(
                image_path=out_path,
                provider=ProviderName.YUNWU,
                model=model,
                width=w,
                height=h,
                cost_cny=est_cost,
                receipt_id=rec.receipt_id,
                metadata={"ref_count": len(request.reference_image_paths)},
            )
        finally:
            if close_client:
                client.close()

    def audit_visual(self, request: VLMAuditRequest) -> VLMAuditResult:
        """Audit candidate frames or inline MP4 (<=50 MiB) via Yunwu Gemini Pro VLM."""
        model = (request.model or DEFAULT_YUNWU_VLM_MODEL).strip()
        parts: list[dict[str, Any]] = []

        for img_path in [*request.reference_image_paths, *request.candidate_image_paths]:
            p = Path(img_path)
            if not p.is_file():
                raise FileNotFoundError(f"VLM image file not found: {p}")
            b64, _ = _encode_png_b64(p)
            parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})

        if request.video_path is not None:
            vp = Path(request.video_path)
            if not vp.is_file():
                raise FileNotFoundError(f"VLM video file not found: {vp}")
            size = vp.stat().st_size
            if size <= 0 or size > MAX_YUNWU_VIDEO_BYTES:
                raise ValueError(
                    f"Yunwu inline video exceeds 50 MiB limit ({size} bytes)."
                )
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "video/mp4",
                        "data": base64.b64encode(vp.read_bytes()).decode("ascii"),
                    }
                }
            )

        if not parts:
            raise ValueError("Yunwu VLM audit requires at least one image or video file.")
        parts.append({"text": request.prompt})

        payload = {"contents": [{"role": "user", "parts": parts}]}
        est_cost = 0.12
        digest = compute_request_digest(
            {
                "model": model,
                "prompt": request.prompt,
                "refs": [str(p) for p in request.reference_image_paths],
                "cands": [str(p) for p in request.candidate_image_paths],
                "video": str(request.video_path or ""),
            }
        )
        rec, _ = self.ledger.pre_submit(
            provider=ProviderName.YUNWU,
            model=model,
            stage=ReceiptStage.VLM_AUDIT,
            request_digest=digest,
            estimated_cost_cny=est_cost,
            idempotency_key=request.idempotency_key,
            shot_id=request.resolved_shot_id(),
            candidate_id=request.candidate_id,
        )

        api_key = self._require_api_key()
        endpoint = f"{self.base_url}/v1beta/models/{model}:generateContent"
        client = self._make_client()
        close_client = self._external_client is None
        try:
            try:
                resp = client.post(endpoint, headers=self._auth_headers(api_key), json=payload)
            except httpx.HTTPError as exc:
                safe_msg = redact_secrets(str(exc), [api_key])
                self.ledger.mark_submission_unknown(rec.idempotency_key, error_message=safe_msg)
                raise SubmissionUnknownError(
                    f"Yunwu VLM request outcome unknown: {safe_msg}",
                    provider=ProviderName.YUNWU.value,
                    receipt_id=rec.receipt_id,
                ) from exc

            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:400], [api_key])
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message=f"HTTP {resp.status_code}: {safe_body}",
                )
                raise ProviderError(
                    f"Yunwu VLM audit failed (HTTP {resp.status_code}): {safe_body}",
                    provider=ProviderName.YUNWU.value,
                    status_code=resp.status_code,
                    receipt_id=rec.receipt_id,
                )

            parsed = resp.json()
            answer = _extract_gemini_answer_text(parsed)
            if not answer:
                self.ledger.mark_failed(rec.idempotency_key, error_message="Empty Gemini text output")
                raise ProviderError(
                    "Yunwu VLM returned empty text answer.",
                    provider=ProviderName.YUNWU.value,
                    receipt_id=rec.receipt_id,
                )

            self.ledger.mark_succeeded(rec.idempotency_key, cost_cny=est_cost)
            return parse_vlm_json_response(
                answer,
                provider=VlmProviderName.YUNWU,
                model=model,
                frames_inspected=max(1, len(request.candidate_image_paths)),
                rubric_version=request.rubric_version,
                cost_cny=est_cost,
                receipt_id=rec.receipt_id,
            )
        finally:
            if close_client:
                client.close()


__all__ = [
    "DEFAULT_YUNWU_IMAGE_MODEL",
    "DEFAULT_YUNWU_VLM_MODEL",
    "MAX_YUNWU_REF_IMAGES",
    "build_yunwu_image_payload",
    "YunwuProvider",
]
