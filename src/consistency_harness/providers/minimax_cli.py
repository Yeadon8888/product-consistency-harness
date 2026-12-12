"""MiniMax CLI (`mmx`) subprocess adapter for video, image, VLM, TTS, and free BGM.

Wraps `/opt/homebrew/bin/mmx` with non-interactive agent flags
(`--non-interactive --quiet --output json`), gated by `allow_live_apis=True`,
`BudgetGuardConfig`, and atomic pre-submit `ReceiptLedger`.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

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
    VideoGenRequest,
    VideoGenResult,
    VLMAuditRequest,
    VLMAuditResult,
    compute_request_digest,
)
from consistency_harness.providers.tokensfactory import parse_vlm_json_response

DEFAULT_MMX_VIDEO_MODEL = "MiniMax-Hailuo-2.3"
DEFAULT_MMX_IMAGE_MODEL = "image-01"


def _parse_json_stdout(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"data": parsed}
    except ValueError:
        # Handle trailing JSON line if any warnings preceded it
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    if isinstance(parsed, dict):
                        return parsed
                except ValueError:
                    continue
        return {"raw_text": text}


class MiniMaxCliProvider:
    """Subprocess wrapper around installed `mmx` CLI implementing Image, Video & VLM."""

    provider_name: ProviderName = ProviderName.MINIMAX_CLI
    vlm_provider_name: VlmProviderName = VlmProviderName.MINIMAX_CLI

    def __init__(
        self,
        config: HarnessConfig,
        *,
        ledger: ReceiptLedger | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        sleep_fn: Callable[[float], None] = time.sleep,
        poll_interval_sec: float = 10.0,
        max_polls: int = 90,
        timeout_sec: float = 180.0,
    ) -> None:
        self.config = config
        self.ledger = ledger or ReceiptLedger(config)
        self._runner = runner
        self._sleep = sleep_fn
        self.poll_interval_sec = max(5.0, float(poll_interval_sec))
        self.max_polls = max(1, int(max_polls))
        self.timeout_sec = float(timeout_sec)

    def _resolve_binary(self) -> str:
        configured = self.config.minimax_cli.binary_path
        if configured and Path(configured).is_file():
            return configured
        found = shutil.which("mmx")
        if found:
            return found
        raise ProviderConfigurationError(
            "MiniMax CLI binary 'mmx' not found on host.",
            provider=ProviderName.MINIMAX_CLI.value,
        )

    def _exec_mmx(self, args: list[str]) -> dict[str, Any]:
        binary = self._resolve_binary()
        cmd = [binary, *args]
        try:
            proc = self._runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ProviderError(
                f"Failed to execute mmx subprocess: {exc}",
                provider=ProviderName.MINIMAX_CLI.value,
            ) from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[:400]
            raise ProviderError(
                f"mmx exited with code {proc.returncode}: {err}",
                provider=ProviderName.MINIMAX_CLI.value,
                retryable=proc.returncode in (4, 5),
            )
        return _parse_json_stdout(proc.stdout or "")

    # ------------------------------------------------------------------
    # ImageProvider: `mmx image generate`
    # ------------------------------------------------------------------

    def generate_keyframe(self, request: ImageGenRequest) -> ImageGenResult:
        """Generate a keyframe via `mmx image generate --model image-01`."""
        model = (request.model or DEFAULT_MMX_IMAGE_MODEL).strip()
        out_path = Path(request.output_path)
        est_cost = 0.25

        digest = compute_request_digest(
            {
                "cmd": "image generate",
                "model": model,
                "prompt": request.prompt,
                "aspect_ratio": request.aspect_ratio,
                "seed": request.seed,
                "refs": [str(p) for p in request.reference_image_paths],
            }
        )
        rec, should_submit = self.ledger.pre_submit(
            provider=ProviderName.MINIMAX_CLI,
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
                provider=ProviderName.MINIMAX_CLI,
                model=model,
                width=w,
                height=h,
                cost_cny=rec.cost_cny,
                receipt_id=rec.receipt_id,
                metadata={"idempotent_hit": True},
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        args = [
            "image",
            "generate",
            "--prompt",
            request.prompt,
            "--aspect-ratio",
            request.aspect_ratio or "9:16",
            "--response-format",
            "base64",
            "--output",
            "json",
            "--quiet",
            "--non-interactive",
        ]
        if request.seed is not None:
            args.extend(["--seed", str(int(request.seed))])
        if request.reference_image_paths:
            args.extend(
                ["--subject-ref", f"type=character,image={request.reference_image_paths[0]}"]
            )

        try:
            parsed = self._exec_mmx(args)
        except ProviderError as exc:
            self.ledger.mark_failed(rec.idempotency_key, error_message=str(exc))
            raise

        # Support base64 response or saved file path in JSON
        b64_data = (
            parsed.get("image_base64")
            or parsed.get("b64_json")
            or ((parsed.get("images") or [None])[0] if isinstance(parsed.get("images"), list) else None)
        )
        if isinstance(b64_data, dict):
            b64_data = b64_data.get("b64_json") or b64_data.get("base64") or b64_data.get("data")

        if isinstance(b64_data, str) and b64_data.strip():
            raw_bytes = base64.b64decode(b64_data.strip())
            with Image.open(BytesIO(raw_bytes)) as im:
                im.convert("RGB").save(out_path, format="PNG")
                w, h = im.size
        elif parsed.get("path") and Path(str(parsed["path"])).is_file():
            src_file = Path(str(parsed["path"]))
            if src_file.resolve() != out_path.resolve():
                out_path.write_bytes(src_file.read_bytes())
            with Image.open(out_path) as im:
                w, h = im.size
        else:
            self.ledger.mark_failed(rec.idempotency_key, error_message="mmx image output missing data")
            raise ProviderError(
                "mmx image generate returned neither base64 image nor saved file path.",
                provider=ProviderName.MINIMAX_CLI.value,
                receipt_id=rec.receipt_id,
            )

        self.ledger.mark_succeeded(rec.idempotency_key, cost_cny=est_cost, output_path=out_path)
        return ImageGenResult(
            image_path=out_path,
            provider=ProviderName.MINIMAX_CLI,
            model=model,
            width=w,
            height=h,
            cost_cny=est_cost,
            receipt_id=rec.receipt_id,
        )

    # ------------------------------------------------------------------
    # VideoProvider: `mmx video generate --async` -> `task get` -> `download`
    # ------------------------------------------------------------------

    def generate_video(self, request: VideoGenRequest) -> VideoGenResult:
        """Submit async video via `mmx video generate`, poll `task get`, and download."""
        model = (request.model or DEFAULT_MMX_VIDEO_MODEL).strip()
        duration_sec = max(1.0, float(request.duration_sec))
        est_cost = round(0.25 * duration_sec, 4)
        out_path = Path(request.output_path)

        digest = compute_request_digest(
            {
                "cmd": "video generate",
                "model": model,
                "prompt": request.prompt,
                "first_frame": str(request.first_frame_path or ""),
                "duration": int(round(duration_sec)),
            }
        )
        rec, should_submit = self.ledger.pre_submit(
            provider=ProviderName.MINIMAX_CLI,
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
                provider=ProviderName.MINIMAX_CLI,
                model=model,
                duration_sec=duration_sec,
                width=0,
                height=0,
                fps=float(request.fps),
                cost_cny=rec.cost_cny,
                receipt_id=rec.receipt_id,
                external_task_id=rec.external_task_id,
                metadata={"idempotent_hit": True},
            )

        task_id = rec.external_task_id
        if should_submit:
            args = [
                "video",
                "generate",
                "--model",
                model,
                "--prompt",
                request.prompt,
                "--async",
                "--output",
                "json",
                "--quiet",
                "--non-interactive",
            ]
            first_frame = request.first_frame_path or (
                request.reference_image_paths[0] if request.reference_image_paths else None
            )
            if first_frame:
                args.extend(["--first-frame", str(first_frame)])

            try:
                submit_res = self._exec_mmx(args)
            except ProviderError as exc:
                self.ledger.mark_submission_unknown(rec.idempotency_key, error_message=str(exc))
                raise SubmissionUnknownError(
                    f"mmx video submit outcome unknown: {exc}",
                    provider=ProviderName.MINIMAX_CLI.value,
                    receipt_id=rec.receipt_id,
                ) from exc

            task_id = str(submit_res.get("taskId") or submit_res.get("task_id") or "").strip()
            if not task_id:
                self.ledger.mark_submission_unknown(
                    rec.idempotency_key,
                    error_message="mmx video generate returned no taskId",
                )
                raise SubmissionUnknownError(
                    "mmx video generate did not return a taskId.",
                    provider=ProviderName.MINIMAX_CLI.value,
                    receipt_id=rec.receipt_id,
                )
            self.ledger.mark_accepted(rec.idempotency_key, external_task_id=task_id)

        assert task_id is not None
        file_id: str | None = None
        for poll_idx in range(self.max_polls):
            poll_res = self._exec_mmx(
                [
                    "video",
                    "task",
                    "get",
                    "--task-id",
                    task_id,
                    "--output",
                    "json",
                    "--quiet",
                    "--non-interactive",
                ]
            )
            status = str(poll_res.get("status") or poll_res.get("state") or "").lower()
            if status in ("success", "succeeded", "completed"):
                file_id = str(poll_res.get("fileId") or poll_res.get("file_id") or "").strip() or None
                break
            if status in ("fail", "failed", "failure", "cancelled"):
                reason = str(poll_res.get("error") or poll_res.get("message") or status)
                self.ledger.mark_failed(
                    rec.idempotency_key,
                    error_message=reason,
                    external_task_id=task_id,
                )
                raise ProviderError(
                    f"mmx video task '{task_id}' failed: {reason}",
                    provider=ProviderName.MINIMAX_CLI.value,
                    receipt_id=rec.receipt_id,
                )
            if poll_idx + 1 < self.max_polls:
                self._sleep(self.poll_interval_sec)
        else:
            raise ProviderError(
                f"mmx video task '{task_id}' timed out after {self.max_polls} polls.",
                provider=ProviderName.MINIMAX_CLI.value,
                receipt_id=rec.receipt_id,
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        dl_args = ["video", "download"]
        if file_id:
            dl_args.extend(["--file-id", file_id])
        else:
            dl_args.extend(["--task-id", task_id])
        dl_args.extend(["--out", str(out_path), "--quiet", "--non-interactive"])
        self._exec_mmx(dl_args)

        self.ledger.mark_succeeded(
            rec.idempotency_key,
            cost_cny=est_cost,
            external_task_id=task_id,
            output_path=out_path,
        )
        return VideoGenResult(
            video_path=out_path,
            provider=ProviderName.MINIMAX_CLI,
            model=model,
            duration_sec=duration_sec,
            width=0,
            height=0,
            fps=float(request.fps),
            cost_cny=est_cost,
            receipt_id=rec.receipt_id,
            external_task_id=task_id,
            metadata={"file_id": file_id},
        )

    # ------------------------------------------------------------------
    # VLMProvider: `mmx vision describe`
    # ------------------------------------------------------------------

    def audit_visual(self, request: VLMAuditRequest) -> VLMAuditResult:
        """Inspect a candidate image via `mmx vision describe`."""
        if not request.candidate_image_paths:
            raise ValueError("MiniMaxCliProvider.audit_visual requires at least one candidate image.")
        target_image = Path(request.candidate_image_paths[0])
        if not target_image.is_file():
            raise FileNotFoundError(f"Candidate image not found: {target_image}")

        model = request.model or "mmx-vision"
        est_cost = 0.05
        digest = compute_request_digest(
            {"cmd": "vision describe", "image": str(target_image), "prompt": request.prompt}
        )
        rec, _ = self.ledger.pre_submit(
            provider=ProviderName.MINIMAX_CLI,
            model=model,
            stage=ReceiptStage.VLM_AUDIT,
            request_digest=digest,
            estimated_cost_cny=est_cost,
            idempotency_key=request.idempotency_key,
            shot_id=request.resolved_shot_id(),
            candidate_id=request.candidate_id,
        )
        try:
            parsed = self._exec_mmx(
                [
                    "vision",
                    "describe",
                    "--image",
                    str(target_image),
                    "--prompt",
                    request.prompt,
                    "--output",
                    "json",
                    "--quiet",
                    "--non-interactive",
                ]
            )
        except ProviderError as exc:
            self.ledger.mark_failed(rec.idempotency_key, error_message=str(exc))
            raise

        text_out = str(
            parsed.get("content")
            or parsed.get("description")
            or parsed.get("text")
            or parsed.get("raw_text")
            or ""
        ).strip()
        self.ledger.mark_succeeded(rec.idempotency_key, cost_cny=est_cost)
        return parse_vlm_json_response(
            text_out,
            provider=VlmProviderName.MINIMAX_CLI,
            model=model,
            frames_inspected=1,
            rubric_version=request.rubric_version,
            cost_cny=est_cost,
            receipt_id=rec.receipt_id,
        )


__all__ = [
    "DEFAULT_MMX_VIDEO_MODEL",
    "DEFAULT_MMX_IMAGE_MODEL",
    "MiniMaxCliProvider",
]
