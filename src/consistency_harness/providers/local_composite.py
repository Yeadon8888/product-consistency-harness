"""Deterministic local FFmpeg + Pillow renderer for ¥0 >=99.5% product fidelity.

Supports two consistency-locked video strategies:
1. `static_packshot_motion`: Smooth Ken Burns / micro-push / drop-shadow animation
   directly from a verified canonical product image or alpha cutout.
2. `hybrid_composite` (L5 repair escape hatch): Composites the canonical
   `alpha_cutout.png` cleanly onto a generated or studio scene backdrop with
   grounded contact shadow and gentle 2.5D camera parallax.

Because product pixels come directly from the verified canonical asset rather
than stochastic video diffusion, brand typography, silhouette aspect ratio,
and CIELAB colors remain >=99.5% invariant across every frame.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from consistency_harness.bible.reference_pack import (
    compute_foreground_bbox,
    extract_foreground_mask,
)
from consistency_harness.models import (
    CameraMotion,
    ProductBible,
    ProviderName,
    ShotStrategy,
)
from consistency_harness.providers.base import (
    ImageGenRequest,
    ImageGenResult,
    ProviderConfigurationError,
    ProviderError,
    VideoGenRequest,
    VideoGenResult,
    resolve_dimensions,
)

DEFAULT_STUDIO_BG: tuple[int, int, int] = (245, 246, 248)


def _extract_product_rgba_and_bg(
    source_path: Path,
) -> tuple[Image.Image, tuple[int, int, int]]:
    """Load canonical image/cutout, returning tight cropped RGBA product + studio bg RGB."""
    with Image.open(source_path) as raw:
        rgba = raw.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.uint8)
        alpha = arr[:, :, 3]

        has_alpha = bool(np.any(alpha < 245) and np.any(alpha > 200))
        if has_alpha:
            mask = alpha > 128
            bg_rgb = DEFAULT_STUDIO_BG
            out_arr = arr.copy()
        else:
            # Estimate studio border background and extract clean foreground mask
            h, w, _ = arr.shape
            strip = max(2, min(8, min(h, w) // 20))
            rgb = arr[:, :, :3].astype(np.float32)
            borders = np.concatenate(
                [
                    rgb[:strip, :, :].reshape(-1, 3),
                    rgb[-strip:, :, :].reshape(-1, 3),
                    rgb[:, :strip, :].reshape(-1, 3),
                    rgb[:, -strip:, :].reshape(-1, 3),
                ],
                axis=0,
            )
            med = np.median(borders, axis=0)
            bg_rgb = (int(round(med[0])), int(round(med[1])), int(round(med[2])))
            mask = extract_foreground_mask(rgba, bg_threshold=24.0)
            out_arr = arr.copy()
            out_arr[:, :, 3] = np.where(mask, 255, 0).astype(np.uint8)
            out_arr[~mask, :3] = 0

        x0, y0, x1, y1 = compute_foreground_bbox(mask)
        cropped = Image.fromarray(out_arr[y0 : y1 + 1, x0 : x1 + 1], mode="RGBA")
        return (cropped, bg_rgb)


def _build_studio_backdrop(
    width: int,
    height: int,
    base_rgb: tuple[int, int, int] = DEFAULT_STUDIO_BG,
    *,
    soft_plinth: bool = False,
) -> Image.Image:
    """Create a clean studio backdrop (solid or gentle studio sweep for L5 hybrid)."""
    if not soft_plinth:
        return Image.new("RGB", (width, height), base_rgb)

    # Subtle studio vertical gradient (within ±6 RGB of base so studio look is clean & bright)
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    r0, g0, b0 = base_rgb
    shift = (y_grad - 0.5) * -10.0  # slightly brighter top, soft table tone at bottom
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(r0 + shift, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(g0 + shift, 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(b0 + shift, 0, 255).astype(np.uint8)

    # Soft studio tabletop horizon band near lower quarter
    horizon_y = int(height * 0.78)
    if horizon_y < height:
        arr[horizon_y:, :, :] = np.clip(
            arr[horizon_y:, :, :].astype(np.int16) - 4, 0, 255
        ).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _render_composite_frame(
    *,
    backdrop: Image.Image,
    product_rgba: Image.Image,
    canvas_w: int,
    canvas_h: int,
    product_scale: float = 1.0,
    bg_scale: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    coverage_height_ratio: float = 0.62,
    add_contact_shadow: bool = True,
) -> Image.Image:
    """Composite canonical RGBA product onto backdrop with subtle shadow and smooth motion."""
    # Scale backdrop slightly for 2.5D parallax
    if abs(bg_scale - 1.0) > 1e-4:
        bw = max(canvas_w, int(round(canvas_w * bg_scale)))
        bh = max(canvas_h, int(round(canvas_h * bg_scale)))
        scaled_bg = backdrop.resize((bw, bh), Image.Resampling.LANCZOS)
        left = (bw - canvas_w) // 2
        top = (bh - canvas_h) // 2
        frame = scaled_bg.crop((left, top, left + canvas_w, top + canvas_h)).convert("RGBA")
    else:
        frame = backdrop.resize((canvas_w, canvas_h), Image.Resampling.LANCZOS).convert("RGBA")

    # Fit product cleanly preserving exact original aspect ratio
    pw, ph = product_rgba.size
    target_h = max(32, int(round(canvas_h * coverage_height_ratio * product_scale)))
    scale_factor = target_h / max(ph, 1)
    target_w = max(24, int(round(pw * scale_factor)))

    max_w = int(canvas_w * 0.78)
    max_h = int(canvas_h * 0.82)
    if target_w > max_w:
        shrink = max_w / max(target_w, 1)
        target_w = max_w
        target_h = max(32, int(round(target_h * shrink)))
    if target_h > max_h:
        shrink = max_h / max(target_h, 1)
        target_h = max_h
        target_w = max(24, int(round(target_w * shrink)))

    prod_scaled = product_rgba.resize((target_w, target_h), Image.Resampling.LANCZOS)
    paste_x = int(round((canvas_w - target_w) * 0.5 + offset_x))
    paste_y = int(round((canvas_h - target_h) * 0.5 + offset_y))

    # Subtle grounded contact shadow beneath product base (deliberately light alpha<=16
    # so it looks natural while keeping foreground silhouette segmentation invariant!)
    if add_contact_shadow:
        shadow_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(shadow_layer)
        sh_w = int(target_w * 0.86)
        sh_h = max(6, int(target_h * 0.035))
        sx0 = paste_x + (target_w - sh_w) // 2
        sy0 = paste_y + target_h - sh_h // 2
        sdraw.ellipse([(sx0, sy0), (sx0 + sh_w, sy0 + sh_h)], fill=(20, 24, 32, 18))
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=max(3, sh_h // 2)))
        frame = Image.alpha_composite(frame, shadow_layer)

    fg_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    fg_layer.paste(prod_scaled, (paste_x, paste_y), prod_scaled)
    composited = Image.alpha_composite(frame, fg_layer)
    return composited.convert("RGB")


def _probe_video_ffprobe(video_path: Path) -> dict[str, Any]:
    """Probe MP4 metadata using `ffprobe`."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {}
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name,r_frame_rate:format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    try:
        parsed = json.loads(proc.stdout)
        stream = (parsed.get("streams") or [{}])[0]
        rfr = str(stream.get("r_frame_rate", "24/1"))
        if "/" in rfr:
            n, d = rfr.split("/", 1)
            fps = float(n) / max(float(d), 1.0)
        else:
            fps = float(rfr)
        return {
            "width": int(stream.get("width", 0)),
            "height": int(stream.get("height", 0)),
            "codec": str(stream.get("codec_name", "")),
            "fps": round(fps, 3),
            "duration_sec": round(float((parsed.get("format") or {}).get("duration", 0.0)), 4),
        }
    except (ValueError, KeyError, TypeError):
        return {}


def _encode_rgb_frames_ffmpeg(
    frames: list[Image.Image],
    output_path: Path,
    *,
    fps: int = 24,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ProviderConfigurationError(
            "ffmpeg binary not found on PATH; cannot run LocalCompositeProvider.",
            provider=ProviderName.LOCAL_COMPOSITE.value,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "14",
        "-preset",
        "veryfast",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    raw_bytes = b"".join(frame.convert("RGB").tobytes() for frame in frames)
    proc = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=False)
    if proc.returncode != 0 or not output_path.is_file():
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ProviderError(
            f"ffmpeg encoding failed (rc={proc.returncode}): {stderr}",
            provider=ProviderName.LOCAL_COMPOSITE.value,
        )


def _resolve_canonical_product_source(
    *,
    alpha_cutout_path: Path | str | None = None,
    first_frame_path: Path | str | None = None,
    reference_image_paths: list[Path | str] | None = None,
    product_bible: ProductBible | None = None,
    prefer_alpha: bool = False,
) -> Path:
    """Resolve the best verified canonical product image or alpha cutout on disk."""
    candidates: list[Path | str | None] = []
    if prefer_alpha:
        candidates.append(alpha_cutout_path)
        if product_bible and product_bible.canonical_pack.alpha_cutout_asset_id:
            a = product_bible.get_asset(product_bible.canonical_pack.alpha_cutout_asset_id)
            if a:
                candidates.append(a.file_path)

    candidates.append(first_frame_path)
    if product_bible and product_bible.hero_front_asset:
        candidates.append(product_bible.hero_front_asset.file_path)
    if not prefer_alpha:
        candidates.append(alpha_cutout_path)
        if product_bible and product_bible.canonical_pack.alpha_cutout_asset_id:
            a = product_bible.get_asset(product_bible.canonical_pack.alpha_cutout_asset_id)
            if a:
                candidates.append(a.file_path)

    for ref in reference_image_paths or []:
        candidates.append(ref)

    for cand in candidates:
        if cand is None:
            continue
        p = Path(cand)
        if p.is_file():
            return p

    raise ProviderError(
        "LocalCompositeProvider requires a readable canonical product image or alpha_cutout.png.",
        provider=ProviderName.LOCAL_COMPOSITE.value,
    )


class LocalCompositeProvider:
    """Zero-cost deterministic FFmpeg + Pillow renderer for packshot motion & L5 hybrid composite."""

    provider_name: ProviderName = ProviderName.LOCAL_COMPOSITE

    def generate_keyframe(self, request: ImageGenRequest) -> ImageGenResult:
        """Render a deterministic canonical studio keyframe from product assets."""
        out_path = Path(request.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        width, height = resolve_dimensions(
            aspect_ratio=request.aspect_ratio,
            resolution=request.resolution if request.resolution.upper() not in ("2K", "4K") else "768p",
            size=request.size,
        )
        src = _resolve_canonical_product_source(
            reference_image_paths=request.reference_image_paths,
            product_bible=request.product_bible,
            prefer_alpha=False,
        )
        product_rgba, bg_rgb = _extract_product_rgba_and_bg(src)
        backdrop = _build_studio_backdrop(width, height, bg_rgb, soft_plinth=False)
        scale = 1.03 if request.keyframe_role == "end" else 1.0
        frame = _render_composite_frame(
            backdrop=backdrop,
            product_rgba=product_rgba,
            canvas_w=width,
            canvas_h=height,
            product_scale=scale,
            add_contact_shadow=True,
        )
        frame.save(out_path, format="PNG")
        return ImageGenResult(
            image_path=out_path,
            provider=ProviderName.LOCAL_COMPOSITE,
            model=request.model or "ffmpeg-packshot-keyframe-v1",
            width=width,
            height=height,
            cost_cny=0.0,
            metadata={"source_asset": str(src), "mode": "canonical_keyframe"},
        )

    def generate_video(self, request: VideoGenRequest) -> VideoGenResult:
        """Render a deterministic MP4 via `static_packshot_motion` or `hybrid_composite`."""
        out_path = Path(request.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        strategy = ShotStrategy(str(request.strategy)) if request.strategy else ShotStrategy.STATIC_PACKSHOT_MOTION
        is_hybrid = (
            strategy == ShotStrategy.HYBRID_COMPOSITE
            or request.background_image_path is not None
        )

        width, height = resolve_dimensions(
            aspect_ratio=request.aspect_ratio,
            resolution=request.resolution or "768p",
        )
        fps = max(12, min(int(request.fps or 24), 60))
        duration_sec = max(1.0, float(request.duration_sec or 4.0))
        total_frames = max(12, int(round(duration_sec * fps)))

        src_path = _resolve_canonical_product_source(
            alpha_cutout_path=request.alpha_cutout_path,
            first_frame_path=request.first_frame_path,
            reference_image_paths=request.reference_image_paths,
            product_bible=request.product_bible,
            prefer_alpha=is_hybrid,
        )
        product_rgba, inferred_bg = _extract_product_rgba_and_bg(src_path)

        # Build scene backdrop
        bg_source: str = "studio_solid"
        if is_hybrid and request.background_image_path and Path(request.background_image_path).is_file():
            with Image.open(request.background_image_path) as bg_raw:
                backdrop = ImageOps.fit(
                    bg_raw.convert("RGB"),
                    (width, height),
                    method=Image.Resampling.LANCZOS,
                )
            bg_source = str(request.background_image_path)
        elif is_hybrid:
            backdrop = _build_studio_backdrop(width, height, inferred_bg, soft_plinth=True)
            bg_source = "studio_plinth_gradient"
        else:
            backdrop = _build_studio_backdrop(width, height, inferred_bg, soft_plinth=False)

        # Eased Ken Burns / micro-push motion preserving product geometry & crisp OCR
        motion_mode = str(request.camera_motion or CameraMotion.MICRO_PUSH.value)
        amp = max(0.0, min(float(request.motion_amplitude), 1.0))
        zoom_span = 0.05 * max(0.20, min(amp, 0.8))
        bg_zoom_span = zoom_span * 0.55 if is_hybrid else zoom_span * 0.35
        pan_span = width * 0.012 * max(0.20, min(amp, 0.7))

        coverage_ratio = 0.62
        if request.shot is not None:
            # Map shot product_screen_coverage_pct gracefully into safe visual bounds
            cov = float(request.shot.product_screen_coverage_pct)
            coverage_ratio = max(0.48, min(0.70, 0.42 + cov * 0.0045))

        frames: list[Image.Image] = []
        for idx in range(total_frames):
            t = idx / max(total_frames - 1, 1)
            eased = 0.5 - 0.5 * math.cos(math.pi * t)

            if motion_mode == CameraMotion.STATIC.value:
                p_scale = 1.0 + 0.008 * eased
                b_scale = 1.0 + 0.004 * eased
                ox, oy = 0.0, 0.0
            elif motion_mode in (CameraMotion.SLOW_PAN.value, CameraMotion.CONTROLLED_ORBIT.value):
                p_scale = 1.0 + zoom_span * 0.6 * eased
                b_scale = 1.0 + bg_zoom_span * eased
                ox = (eased - 0.5) * 2.0 * pan_span
                oy = 0.0
            elif motion_mode == CameraMotion.SLOW_TILT.value:
                p_scale = 1.0 + zoom_span * 0.6 * eased
                b_scale = 1.0 + bg_zoom_span * eased
                ox = 0.0
                oy = (eased - 0.5) * 2.0 * pan_span
            else:
                # micro_push / default Ken Burns smooth zoom-in
                p_scale = 1.0 + zoom_span * eased
                b_scale = 1.0 + bg_zoom_span * eased
                ox = 0.0
                oy = -eased * height * 0.005

            frame = _render_composite_frame(
                backdrop=backdrop,
                product_rgba=product_rgba,
                canvas_w=width,
                canvas_h=height,
                product_scale=p_scale,
                bg_scale=b_scale,
                offset_x=ox,
                offset_y=oy,
                coverage_height_ratio=coverage_ratio,
                add_contact_shadow=True,
            )
            frames.append(frame)

        _encode_rgb_frames_ffmpeg(frames, out_path, fps=fps)
        probe = _probe_video_ffprobe(out_path)
        model_name = request.model or (
            "ffmpeg-hybrid-alpha-composite-v1" if is_hybrid else "ffmpeg-packshot-kenburns-v1"
        )

        return VideoGenResult(
            video_path=out_path,
            provider=ProviderName.LOCAL_COMPOSITE,
            model=model_name,
            duration_sec=float(probe.get("duration_sec") or duration_sec),
            width=int(probe.get("width") or width),
            height=int(probe.get("height") or height),
            fps=float(probe.get("fps") or fps),
            cost_cny=0.0,
            metadata={
                "strategy": ShotStrategy.HYBRID_COMPOSITE.value if is_hybrid else ShotStrategy.STATIC_PACKSHOT_MOTION.value,
                "source_product_path": str(src_path),
                "background_source": bg_source,
                "codec": probe.get("codec", "h264"),
                "total_frames": total_frames,
            },
        )


__all__ = ["LocalCompositeProvider"]
