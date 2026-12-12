"""BLTCY / Plato video gateway adapter (`veo3.1-*`, `sora`) + Cloudflare R2 AssetHost.

Key consistency & safety invariants:
- ALWAYS enforces `watermark=False` (never inherits `short-video-gen`'s `watermark=True`).
- Stages local reference images to Cloudflare R2 via `CloudflareR2AssetHost` (MD5-cached)
  and supports ephemeral post-download cleanup via `cleanup(cleanup_token)`.
- Enforces `allow_live_apis=True`, `BudgetGuardConfig`, atomic pre-submit `ReceiptLedger`,
  and `>= 20s` polling interval (`GET /v2/videos/generations/{task_id}`).
- NEVER forwards `VIDEO_API_KEY` Authorization headers to third-party media CDN downloads.
"""

from __future__ import annotations

import hashlib
import mimetypes
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlsplit

import httpx

from consistency_harness.config import HarnessConfig
from consistency_harness.models import ProviderName, ReceiptStage
from consistency_harness.providers.base import (
    AssetHost,
    ProviderConfigurationError,
    ProviderError,
    ReceiptLedger,
    StagedAsset,
    SubmissionUnknownError,
    VideoGenRequest,
    VideoGenResult,
    compute_request_digest,
    enforce_live_api_guard,
    redact_secrets,
)

DEFAULT_BLTCY_MODEL = "veo3.1-components"
BLTCY_PER_SEC_COSTS_CNY: dict[str, float] = {
    "veo3.1-components": 1.20,
    "veo3.1-fast": 0.80,
    "veo3.1-pro-4k": 2.20,
    "sora": 1.00,
}
MIN_BLTCY_POLL_INTERVAL_SEC = 20.0


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class CloudflareR2AssetHost:
    """Ephemeral Cloudflare R2 upload gateway (`AssetHost`) with MD5 dedup & cleanup."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        self.config = config
        self._transport = transport
        self._external_client = client
        self.timeout_sec = float(timeout_sec)
        self._md5_cache: dict[str, StagedAsset] = {}

    def _require_upload_gateway(self) -> tuple[str, str, str]:
        url = (self.config.r2.upload_api_url or "").rstrip("/")
        key_secret = self.config.r2.upload_api_key
        key = key_secret.get_secret_value().strip() if key_secret else ""
        if not url or not key:
            raise ProviderConfigurationError(
                "Cloudflare R2 upload gateway (UPLOAD_API_URL / UPLOAD_API_KEY) is not configured.",
                provider="r2_upload",
            )
        prefix = (self.config.r2.upload_prefix or "consistency-harness").strip("/")
        return (url, key, prefix)

    def _make_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        return httpx.Client(transport=self._transport, timeout=self.timeout_sec)

    def stage_file(
        self,
        local_path: Path | str,
        *,
        key_prefix: str | None = None,
    ) -> StagedAsset:
        """Upload a local image/media file to Cloudflare R2 gateway with MD5 caching."""
        self.config.budget.require_live_allowed("r2_upload")
        path = Path(local_path)
        if not path.is_file():
            raise FileNotFoundError(f"Asset to stage not found: {path}")

        md5 = _file_md5(path)
        if md5 in self._md5_cache:
            cached = self._md5_cache[md5]
            return StagedAsset(
                url=cached.url,
                local_path=str(path),
                cleanup_token=cached.cleanup_token,
                object_key=cached.object_key,
                content_md5=md5,
                provider="r2",
                cached=True,
            )

        base_url, upload_key, default_prefix = self._require_upload_gateway()
        prefix = (key_prefix or default_prefix).strip("/")
        filename = f"{md5[:8]}_{path.name}"
        object_key = f"{prefix}/cli/{filename}" if prefix else f"cli/{filename}"
        upload_url = f"{base_url}/upload?key={quote(object_key)}"
        mime = mimetypes.guess_type(str(path))[0] or "image/png"

        client = self._make_client()
        close_client = self._external_client is None
        try:
            resp = client.post(
                upload_url,
                headers={
                    "Content-Type": mime,
                    "X-Upload-Key": upload_key,
                },
                content=path.read_bytes(),
            )
            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:300], [upload_key])
                raise ProviderError(
                    f"Cloudflare R2 upload failed (HTTP {resp.status_code}): {safe_body}",
                    provider="r2_upload",
                    status_code=resp.status_code,
                )
            parsed = resp.json()
            public_url = str(parsed.get("url") or "").strip()
            if not public_url:
                raise ProviderError(
                    "Cloudflare R2 upload response missing 'url'.",
                    provider="r2_upload",
                )
            asset = StagedAsset(
                url=public_url,
                local_path=str(path),
                cleanup_token=object_key,
                object_key=object_key,
                content_md5=md5,
                provider="r2",
                cached=False,
            )
            self._md5_cache[md5] = asset
            return asset
        finally:
            if close_client:
                client.close()

    def cleanup(self, cleanup_token: str) -> bool:
        """Delete a previously staged ephemeral R2 object (best-effort)."""
        if not cleanup_token:
            return False
        try:
            base_url, upload_key, _ = self._require_upload_gateway()
        except ProviderConfigurationError:
            return False

        # Drop from local MD5 cache regardless of remote status
        for md5, item in list(self._md5_cache.items()):
            if item.cleanup_token == cleanup_token or item.object_key == cleanup_token:
                self._md5_cache.pop(md5, None)

        delete_url = f"{base_url}/upload?key={quote(cleanup_token)}"
        client = self._make_client()
        close_client = self._external_client is None
        try:
            resp = client.delete(delete_url, headers={"X-Upload-Key": upload_key})
            return resp.status_code in (200, 202, 204, 404)
        except httpx.HTTPError:
            return False
        finally:
            if close_client:
                client.close()


def build_bltcy_video_payload(
    request: VideoGenRequest,
    image_urls: list[str],
) -> dict[str, Any]:
    """Build exact JSON body for `POST /v2/videos/generations` with `watermark=False`."""
    model = (request.model or DEFAULT_BLTCY_MODEL).strip()
    duration_int = max(1, int(round(request.duration_sec)))
    aspect_ratio = (request.aspect_ratio or "9:16").strip()
    if aspect_ratio not in ("9:16", "16:9", "1:1"):
        aspect_ratio = "9:16"
    prompt = request.prompt.strip()
    if request.negative_prompt:
        prompt = f"{prompt}\nAvoid: {request.negative_prompt.strip()}"

    return {
        "model": model,
        "prompt": prompt,
        "images": list(image_urls),
        "aspect_ratio": aspect_ratio,
        "duration": str(duration_int),
        "watermark": False,  # ALWAYS False — enforced by Consistency Harness!
        "private": False,
    }


class BltcyVideoProvider:
    """Live BLTCY / Plato video adapter (`veo3.1-*`, `sora`) with R2 staging & cleanup."""

    provider_name: ProviderName = ProviderName.BLTCY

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
        max_polls: int = 90,
        cleanup_after_download: bool = True,
        timeout_sec: float = 120.0,
    ) -> None:
        self.config = config
        self.ledger = ledger or ReceiptLedger(config)
        self.asset_host: AssetHost = asset_host or CloudflareR2AssetHost(
            config, transport=transport, client=client
        )
        self._transport = transport
        self._external_client = client
        self._sleep = sleep_fn
        self.poll_interval_sec = max(
            MIN_BLTCY_POLL_INTERVAL_SEC,
            float(
                poll_interval_sec
                if poll_interval_sec is not None
                else config.bltcy.min_poll_interval_sec
            ),
        )
        self.max_polls = max(1, int(max_polls))
        self.cleanup_after_download = cleanup_after_download
        self.timeout_sec = float(timeout_sec)

    @property
    def base_url(self) -> str:
        return self.config.bltcy.base_url.rstrip("/")

    def _require_api_key(self) -> str:
        secret = self.config.bltcy.api_key
        if secret is None or not secret.get_secret_value().strip():
            raise ProviderConfigurationError(
                "VIDEO_API_KEY for BLTCY is not configured.",
                provider=ProviderName.BLTCY.value,
            )
        return secret.get_secret_value().strip()

    def _headers(self, api_key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _make_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        return httpx.Client(transport=self._transport, timeout=self.timeout_sec)

    def _stage_references(self, request: VideoGenRequest) -> tuple[list[str], list[str]]:
        """Stage any local image refs via R2; return `(public_urls, cleanup_tokens)`."""
        raw_refs: list[Path | str] = []
        if request.first_frame_path:
            raw_refs.append(request.first_frame_path)
        for ref in request.reference_image_paths:
            if ref not in raw_refs:
                raw_refs.append(ref)

        urls: list[str] = []
        cleanup_tokens: list[str] = []
        for ref in raw_refs:
            text = str(ref).strip()
            if text.startswith(("http://", "https://")):
                urls.append(text)
            else:
                staged = self.asset_host.stage_file(text)
                urls.append(staged.url)
                if staged.cleanup_token and not staged.cached:
                    cleanup_tokens.append(staged.cleanup_token)
        return (urls, cleanup_tokens)

    def generate_video(self, request: VideoGenRequest) -> VideoGenResult:
        """Stage refs to R2, submit to BLTCY with `watermark=False`, poll, download, cleanup."""
        model = (request.model or DEFAULT_BLTCY_MODEL).strip()
        duration_sec = max(1.0, float(request.duration_sec))
        rate = BLTCY_PER_SEC_COSTS_CNY.get(model, 1.00)
        est_cost = round(rate * duration_sec, 4)
        out_path = Path(request.output_path)

        # Gate live API BEFORE staging files to R2!
        enforce_live_api_guard(self.config, ProviderName.BLTCY)

        digest = compute_request_digest(
            {
                "model": model,
                "prompt": request.prompt,
                "duration": int(round(duration_sec)),
                "aspect_ratio": request.aspect_ratio,
                "refs": [str(p) for p in request.reference_image_paths],
                "first_frame": str(request.first_frame_path or ""),
                "watermark": False,
            }
        )
        rec, should_submit = self.ledger.pre_submit(
            provider=ProviderName.BLTCY,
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
                provider=ProviderName.BLTCY,
                model=model,
                duration_sec=duration_sec,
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
        cleanup_tokens: list[str] = []
        client = self._make_client()
        close_client = self._external_client is None
        try:
            task_id = rec.external_task_id
            if should_submit:
                image_urls, cleanup_tokens = self._stage_references(request)
                payload = build_bltcy_video_payload(request, image_urls)
                try:
                    resp = client.post(
                        f"{self.base_url}/v2/videos/generations",
                        headers=self._headers(api_key),
                        json=payload,
                    )
                except httpx.HTTPError as exc:
                    safe_msg = redact_secrets(str(exc), [api_key])
                    self.ledger.mark_submission_unknown(rec.idempotency_key, error_message=safe_msg)
                    raise SubmissionUnknownError(
                        f"BLTCY video submit outcome unknown: {safe_msg}",
                        provider=ProviderName.BLTCY.value,
                        receipt_id=rec.receipt_id,
                    ) from exc

                if resp.status_code >= 400:
                    safe_body = redact_secrets(resp.text[:400], [api_key])
                    self.ledger.mark_failed(
                        rec.idempotency_key,
                        error_message=f"HTTP {resp.status_code}: {safe_body}",
                    )
                    raise ProviderError(
                        f"BLTCY video submit failed (HTTP {resp.status_code}): {safe_body}",
                        provider=ProviderName.BLTCY.value,
                        status_code=resp.status_code,
                        retryable=resp.status_code in (429, 502, 503, 504),
                        receipt_id=rec.receipt_id,
                    )

                parsed = resp.json()
                task_id = str(parsed.get("task_id") or parsed.get("id") or "").strip()
                if not task_id:
                    self.ledger.mark_submission_unknown(
                        rec.idempotency_key,
                        error_message="BLTCY submit missing task_id",
                    )
                    raise SubmissionUnknownError(
                        "BLTCY submit returned 2xx without task_id.",
                        provider=ProviderName.BLTCY.value,
                        receipt_id=rec.receipt_id,
                    )
                self.ledger.mark_accepted(rec.idempotency_key, external_task_id=task_id)

            assert task_id is not None
            video_url = self._poll_bltcy_task(client, task_id, api_key, rec.receipt_id, rec.idempotency_key)

            # Download video WITHOUT forwarding BLTCY Bearer token to third-party CDN
            dl_parts = urlsplit(video_url)
            if dl_parts.scheme not in ("http", "https"):
                raise ProviderError(
                    f"BLTCY returned invalid video URL scheme: {dl_parts.scheme}",
                    provider=ProviderName.BLTCY.value,
                    receipt_id=rec.receipt_id,
                )
            dl_resp = client.get(video_url, follow_redirects=True)
            if dl_resp.status_code >= 400:
                raise ProviderError(
                    f"BLTCY video download failed (HTTP {dl_resp.status_code}).",
                    provider=ProviderName.BLTCY.value,
                    status_code=dl_resp.status_code,
                    receipt_id=rec.receipt_id,
                )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(dl_resp.content)

            self.ledger.mark_succeeded(
                rec.idempotency_key,
                cost_cny=est_cost,
                external_task_id=task_id,
                output_path=out_path,
                remote_url=video_url,
            )
            return VideoGenResult(
                video_path=out_path,
                provider=ProviderName.BLTCY,
                model=model,
                duration_sec=duration_sec,
                width=0,
                height=0,
                fps=float(request.fps),
                cost_cny=est_cost,
                receipt_id=rec.receipt_id,
                external_task_id=task_id,
                remote_url=video_url,
                metadata={"watermark": False, "staged_refs_cleaned": self.cleanup_after_download},
            )
        finally:
            if self.cleanup_after_download:
                for tok in cleanup_tokens:
                    self.asset_host.cleanup(tok)
            if close_client:
                client.close()

    def _poll_bltcy_task(
        self,
        client: httpx.Client,
        task_id: str,
        api_key: str,
        receipt_id: str,
        idempotency_key: str,
    ) -> str:
        poll_url = f"{self.base_url}/v2/videos/generations/{task_id}"
        interval = max(MIN_BLTCY_POLL_INTERVAL_SEC, self.poll_interval_sec)
        for poll_idx in range(self.max_polls):
            resp = client.get(poll_url, headers=self._headers(api_key))
            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:300], [api_key])
                raise ProviderError(
                    f"BLTCY poll failed (HTTP {resp.status_code}): {safe_body}",
                    provider=ProviderName.BLTCY.value,
                    status_code=resp.status_code,
                    receipt_id=receipt_id,
                )
            parsed = resp.json()
            status = str(parsed.get("status", "UNKNOWN")).upper()
            if status == "SUCCESS":
                data = parsed.get("data") if isinstance(parsed.get("data"), dict) else {}
                out_url = str(data.get("output") or parsed.get("video_url") or "").strip()
                if not out_url:
                    self.ledger.mark_failed(
                        idempotency_key,
                        error_message="BLTCY SUCCESS missing data.output URL",
                        external_task_id=task_id,
                    )
                    raise ProviderError(
                        f"BLTCY task '{task_id}' succeeded without data.output URL.",
                        provider=ProviderName.BLTCY.value,
                        receipt_id=receipt_id,
                    )
                return out_url
            if status == "FAILURE":
                reason = str(parsed.get("fail_reason") or parsed.get("error") or "FAILURE")
                self.ledger.mark_failed(
                    idempotency_key,
                    error_message=reason,
                    external_task_id=task_id,
                )
                raise ProviderError(
                    f"BLTCY task '{task_id}' failed: {reason}",
                    provider=ProviderName.BLTCY.value,
                    receipt_id=receipt_id,
                )
            if poll_idx + 1 < self.max_polls:
                self._sleep(interval)

        raise ProviderError(
            f"BLTCY task '{task_id}' timed out after {self.max_polls} polls.",
            provider=ProviderName.BLTCY.value,
            receipt_id=receipt_id,
        )


__all__ = [
    "DEFAULT_BLTCY_MODEL",
    "MIN_BLTCY_POLL_INTERVAL_SEC",
    "CloudflareR2AssetHost",
    "build_bltcy_video_payload",
    "BltcyVideoProvider",
]
