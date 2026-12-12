"""Layer A: FFprobe technical verification, adaptive FFmpeg frame sampling,
and non-occluding Pillow contact sheet generation (¥0 deterministic).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont, ImageOps

from consistency_harness.models import TechSpecMetrics

_SHOWINFO_PTS_RE = re.compile(r"pts_time:\s*([0-9]+(?:\.[0-9]+)?)")


@dataclass(frozen=True)
class VideoProbeResult:
    """Technical metadata returned by `probe_video`."""

    file_path: str
    width: int
    height: int
    fps: float
    duration_sec: float
    codec: str
    has_audio: bool
    valid_stream: bool
    nb_frames: int = 0
    pix_fmt: str = ""
    file_size_bytes: int = 0
    issues: tuple[str, ...] = ()

    @property
    def spec_passed(self) -> bool:
        return self.valid_stream and len(self.issues) == 0

    def to_tech_spec_metrics(
        self,
        *,
        expected_min_width: int = 64,
        expected_min_height: int = 64,
        expected_duration_sec: float | None = None,
        duration_tolerance_pct: float = 35.0,
    ) -> TechSpecMetrics:
        issues = list(self.issues)
        if self.valid_stream:
            if self.width < expected_min_width or self.height < expected_min_height:
                issues.append(
                    f"Video resolution {self.width}x{self.height} below minimum "
                    f"{expected_min_width}x{expected_min_height}."
                )
            if self.duration_sec <= 0.0:
                issues.append("Video duration is non-positive.")
            if expected_duration_sec is not None and expected_duration_sec > 0:
                err_pct = abs(self.duration_sec - expected_duration_sec) / expected_duration_sec * 100.0
                if err_pct > duration_tolerance_pct:
                    issues.append(
                        f"Video duration {self.duration_sec:.2f}s deviates {err_pct:.1f}% "
                        f"from planned {expected_duration_sec:.2f}s."
                    )
        return TechSpecMetrics(
            width=max(0, int(self.width)),
            height=max(0, int(self.height)),
            duration_sec=round(max(0.0, float(self.duration_sec)), 4),
            fps=round(max(0.0, float(self.fps)), 4),
            codec=self.codec or "",
            has_audio=bool(self.has_audio),
            spec_passed=bool(self.valid_stream and len(issues) == 0),
            issues=issues,
        )


@dataclass
class SampledFrame:
    """A single extracted video frame (or keyframe) ready for inspection."""

    frame_index: int
    timestamp_sec: float
    file_path: Path
    reason: str
    width: int
    height: int
    contact_sheet_cell: int | None = None


def _parse_rate(rate_str: str | None) -> float:
    if not rate_str:
        return 0.0
    text = str(rate_str).strip()
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            if den > 0.0 and num > 0.0:
                return num / den
        except ValueError:
            return 0.0
        return 0.0
    try:
        val = float(text)
        return val if val > 0.0 else 0.0
    except ValueError:
        return 0.0


def probe_image(image_path: Path | str) -> TechSpecMetrics:
    """Verify technical integrity of a still keyframe image via Pillow."""
    path = Path(image_path).resolve()
    if not path.is_file():
        return TechSpecMetrics(
            width=0,
            height=0,
            duration_sec=0.0,
            fps=0.0,
            codec="",
            has_audio=False,
            spec_passed=False,
            issues=[f"Image file not found: {path}"],
        )

    try:
        with Image.open(path) as img:
            width, height = img.size
            fmt = (img.format or path.suffix.lstrip(".") or "image").lower()
            img.load()
    except Exception as exc:
        return TechSpecMetrics(
            width=0,
            height=0,
            duration_sec=0.0,
            fps=0.0,
            codec="",
            has_audio=False,
            spec_passed=False,
            issues=[f"Unreadable image file '{path.name}': {exc}"],
        )

    issues: list[str] = []
    if width < 32 or height < 32:
        issues.append(f"Image resolution too small: {width}x{height} (minimum 32x32).")
    return TechSpecMetrics(
        width=width,
        height=height,
        duration_sec=0.0,
        fps=0.0,
        codec=fmt,
        has_audio=False,
        spec_passed=len(issues) == 0,
        issues=issues,
    )


def probe_video(video_path: Path | str, *, timeout_sec: float = 20.0) -> VideoProbeResult:
    """Inspect video technical metadata using `ffprobe`."""
    path = Path(video_path).resolve()
    if not path.is_file():
        return VideoProbeResult(
            file_path=str(path),
            width=0,
            height=0,
            fps=0.0,
            duration_sec=0.0,
            codec="",
            has_audio=False,
            valid_stream=False,
            issues=(f"Video file not found: {path}",),
        )

    file_size = path.stat().st_size
    if file_size == 0:
        return VideoProbeResult(
            file_path=str(path),
            width=0,
            height=0,
            fps=0.0,
            duration_sec=0.0,
            codec="",
            has_audio=False,
            valid_stream=False,
            file_size_bytes=0,
            issues=("Video file is empty (0 bytes).",),
        )

    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return VideoProbeResult(
            file_path=str(path),
            width=0,
            height=0,
            fps=0.0,
            duration_sec=0.0,
            codec="",
            has_audio=False,
            valid_stream=False,
            file_size_bytes=file_size,
            issues=("ffprobe binary not found on PATH.",),
        )

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return VideoProbeResult(
            file_path=str(path),
            width=0,
            height=0,
            fps=0.0,
            duration_sec=0.0,
            codec="",
            has_audio=False,
            valid_stream=False,
            file_size_bytes=file_size,
            issues=(f"ffprobe execution failed: {exc}",),
        )

    if proc.returncode != 0 or not proc.stdout.strip():
        err_msg = (proc.stderr or "empty ffprobe output").strip()
        return VideoProbeResult(
            file_path=str(path),
            width=0,
            height=0,
            fps=0.0,
            duration_sec=0.0,
            codec="",
            has_audio=False,
            valid_stream=False,
            file_size_bytes=file_size,
            issues=(f"ffprobe failed to decode video stream: {err_msg}",),
        )

    try:
        payload = json.loads(proc.stdout)
    except ValueError as exc:
        return VideoProbeResult(
            file_path=str(path),
            width=0,
            height=0,
            fps=0.0,
            duration_sec=0.0,
            codec="",
            has_audio=False,
            valid_stream=False,
            file_size_bytes=file_size,
            issues=(f"Invalid JSON returned by ffprobe: {exc}",),
        )

    streams = payload.get("streams") or []
    fmt_info = payload.get("format") or {}

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    if video_stream is None:
        return VideoProbeResult(
            file_path=str(path),
            width=0,
            height=0,
            fps=0.0,
            duration_sec=0.0,
            codec="",
            has_audio=has_audio,
            valid_stream=False,
            file_size_bytes=file_size,
            issues=("No video stream found in container.",),
        )

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    codec = str(video_stream.get("codec_name") or "")
    pix_fmt = str(video_stream.get("pix_fmt") or "")

    fps = _parse_rate(video_stream.get("avg_frame_rate"))
    if fps <= 0.0:
        fps = _parse_rate(video_stream.get("r_frame_rate"))

    nb_frames = 0
    raw_nb = video_stream.get("nb_frames")
    if raw_nb is not None and str(raw_nb).isdigit():
        nb_frames = int(raw_nb)

    duration_sec = 0.0
    for raw_dur in (video_stream.get("duration"), fmt_info.get("duration")):
        if raw_dur is not None:
            try:
                val = float(raw_dur)
                if math.isfinite(val) and val > 0.0:
                    duration_sec = val
                    break
            except (TypeError, ValueError):
                continue
    if duration_sec <= 0.0 and nb_frames > 0 and fps > 0.0:
        duration_sec = nb_frames / fps

    issues: list[str] = []
    if width <= 0 or height <= 0:
        issues.append(f"Invalid video dimensions: {width}x{height}.")
    if not codec:
        issues.append("Video stream missing codec identifier.")
    if duration_sec <= 0.0 and nb_frames <= 0:
        issues.append("Video stream has zero duration and zero frames.")

    return VideoProbeResult(
        file_path=str(path),
        width=width,
        height=height,
        fps=round(fps, 4),
        duration_sec=round(duration_sec, 4),
        codec=codec,
        has_audio=has_audio,
        valid_stream=len(issues) == 0,
        nb_frames=nb_frames,
        pix_fmt=pix_fmt,
        file_size_bytes=file_size,
        issues=tuple(issues),
    )


def _extract_showinfo_timestamps(stderr_text: str) -> list[float]:
    timestamps: list[float] = []
    for match in _SHOWINFO_PTS_RE.finditer(stderr_text):
        try:
            timestamps.append(float(match.group(1)))
        except ValueError:
            continue
    return timestamps


def _extract_single_frame_at(
    ffmpeg_bin: str,
    video_path: Path,
    timestamp_sec: float,
    dst_path: Path,
    *,
    timeout_sec: float = 20.0,
) -> bool:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-ss",
        f"{max(0.0, timestamp_sec):.4f}",
        "-frames:v",
        "1",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    return proc.returncode == 0 and dst_path.is_file() and dst_path.stat().st_size > 0


def _extract_last_frame(
    ffmpeg_bin: str,
    video_path: Path,
    tmp_dir: Path,
    duration_sec: float,
    fps: float,
    *,
    timeout_sec: float = 20.0,
) -> tuple[Path, float] | None:
    """Reliably extract the exact final frame of a video regardless of VFR/rounding."""
    tail_dir = tmp_dir / "tail"
    tail_dir.mkdir(parents=True, exist_ok=True)
    tail_window = min(max(0.35, 3.0 / max(fps, 1.0)), max(0.35, duration_sec))
    pattern = str(tail_dir / "tail_%04d.png")
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "info",
        "-y",
        "-sseof",
        f"-{tail_window:.3f}",
        "-i",
        str(video_path),
        "-vf",
        "showinfo",
        "-fps_mode",
        "passthrough",
        pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    tail_files = sorted(tail_dir.glob("tail_*.png"))
    if tail_files:
        pts_list = _extract_showinfo_timestamps(proc.stderr)
        last_file = tail_files[-1]
        expected_last_ts = max(0.0, duration_sec - (1.0 / max(fps, 1.0)))
        if pts_list and len(pts_list) >= len(tail_files) and pts_list[-1] >= expected_last_ts * 0.6:
            last_ts = pts_list[-1]
        else:
            # Input -sseof resets showinfo pts_time near 0; anchor to true end-of-clip timestamp.
            last_ts = expected_last_ts
        return (last_file, max(0.0, last_ts))

    # Fallback: seek near end
    fallback_path = tmp_dir / "boundary_end_fallback.png"
    fallback_ts = max(0.0, duration_sec - (1.0 / max(fps, 1.0)))
    if _extract_single_frame_at(ffmpeg_bin, video_path, fallback_ts, fallback_path, timeout_sec=timeout_sec):
        return (fallback_path, fallback_ts)
    return None


@dataclass
class _CandidateFrame:
    timestamp_sec: float
    source_path: Path
    reason: str
    priority: int  # 3=boundary, 2=scene_change, 1=uniform


def sample_video_frames(
    video_path: Path | str,
    out_dir: Path | str,
    sample_fps: float = 2.0,
    scene_threshold: float = 0.20,
    max_frames: int = 24,
    *,
    timeout_sec: float = 45.0,
) -> list[SampledFrame]:
    """Extract adaptive video frames via FFmpeg.

    Combines:
    1. Uniform dense frames at `sample_fps`
    2. Mandatory boundary frames (`0%`, `25%`, `50%`, `75%`, final frame)
    3. Scene-change / flash spike frames (`gt(scene, scene_threshold)`)

    Deduplicates near-identical timestamps, preserves mandatory boundaries and
    scene spikes first when trimming to `max_frames`, and writes sorted PNGs
    into `out_dir`.
    """
    src = Path(video_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH.")

    probe = probe_video(src)
    if not probe.valid_stream:
        return []

    dst_dir = Path(out_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    effective_fps = max(0.25, float(sample_fps))
    effective_max = max(5, int(max_frames))
    video_fps = probe.fps if probe.fps > 0.0 else 24.0
    duration = max(probe.duration_sec, 1.0 / video_fps)
    frame_step = 1.0 / video_fps
    dedup_tol = max(0.015, min(0.045, frame_step * 0.48))

    candidates: list[_CandidateFrame] = []

    with tempfile.TemporaryDirectory(prefix="ch_sampler_") as tmp_root:
        tmp_path = Path(tmp_root)

        # 1. Uniform dense sampling pass
        uni_dir = tmp_path / "uniform"
        uni_dir.mkdir(parents=True, exist_ok=True)
        uni_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "info",
            "-y",
            "-i",
            str(src),
            "-vf",
            f"fps={effective_fps:.4f},showinfo",
            str(uni_dir / "uni_%04d.png"),
        ]
        uni_proc = subprocess.run(
            uni_cmd, capture_output=True, text=True, timeout=timeout_sec, check=False
        )
        uni_files = sorted(uni_dir.glob("uni_*.png"))
        uni_pts = _extract_showinfo_timestamps(uni_proc.stderr)
        for idx, fpath in enumerate(uni_files):
            ts = uni_pts[idx] if idx < len(uni_pts) else (idx / effective_fps)
            candidates.append(
                _CandidateFrame(
                    timestamp_sec=max(0.0, ts),
                    source_path=fpath,
                    reason="uniform",
                    priority=1,
                )
            )

        # 2. Scene-change / flash spike pass
        if 0.0 < scene_threshold < 1.0:
            scene_dir = tmp_path / "scene"
            scene_dir.mkdir(parents=True, exist_ok=True)
            scene_cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "info",
                "-y",
                "-i",
                str(src),
                "-vf",
                f"select='gt(scene,{scene_threshold:.4f})',showinfo",
                "-fps_mode",
                "vfr",
                str(scene_dir / "scene_%04d.png"),
            ]
            scene_proc = subprocess.run(
                scene_cmd, capture_output=True, text=True, timeout=timeout_sec, check=False
            )
            scene_files = sorted(scene_dir.glob("scene_*.png"))
            scene_pts = _extract_showinfo_timestamps(scene_proc.stderr)
            for idx, fpath in enumerate(scene_files):
                ts = scene_pts[idx] if idx < len(scene_pts) else 0.0
                candidates.append(
                    _CandidateFrame(
                        timestamp_sec=max(0.0, ts),
                        source_path=fpath,
                        reason="scene_change",
                        priority=2,
                    )
                )

        # 3. Mandatory boundary frames (0%, 25%, 50%, 75%, final frame)
        bnd_dir = tmp_path / "boundary"
        bnd_dir.mkdir(parents=True, exist_ok=True)
        boundary_specs: list[tuple[str, float]] = [
            ("boundary_start", 0.0),
            ("boundary_25", duration * 0.25),
            ("boundary_50", duration * 0.50),
            ("boundary_75", duration * 0.75),
        ]
        for label, target_ts in boundary_specs:
            # Check if an existing extracted frame already hits this timestamp tightly
            existing = next(
                (c for c in candidates if abs(c.timestamp_sec - target_ts) <= dedup_tol),
                None,
            )
            if existing is not None:
                # Promote priority so boundary is never dropped during capping
                if existing.priority < 3:
                    existing.priority = 3
                    existing.reason = label
                continue

            out_file = bnd_dir / f"{label}.png"
            if _extract_single_frame_at(
                ffmpeg_bin, src, target_ts, out_file, timeout_sec=timeout_sec
            ):
                candidates.append(
                    _CandidateFrame(
                        timestamp_sec=max(0.0, target_ts),
                        source_path=out_file,
                        reason=label,
                        priority=3,
                    )
                )

        # Exact final frame
        last_extracted = _extract_last_frame(
            ffmpeg_bin, src, bnd_dir, duration, video_fps, timeout_sec=timeout_sec
        )
        if last_extracted is not None:
            last_path, last_ts = last_extracted
            candidates.append(
                _CandidateFrame(
                    timestamp_sec=last_ts,
                    source_path=last_path,
                    reason="boundary_end",
                    priority=3,
                )
            )

        # 4. Deduplicate by timestamp (prefer higher priority: boundary > scene_change > uniform)
        candidates.sort(key=lambda c: (c.timestamp_sec, -c.priority))
        deduped: list[_CandidateFrame] = []
        for cand in candidates:
            if not deduped:
                deduped.append(cand)
                continue
            prev = deduped[-1]
            if abs(cand.timestamp_sec - prev.timestamp_sec) <= dedup_tol:
                if cand.priority > prev.priority:
                    deduped[-1] = cand
            else:
                deduped.append(cand)

        # 5. Trim to max_frames preserving mandatory boundaries first, then scene spikes, then uniform
        if len(deduped) > effective_max:
            boundaries = [c for c in deduped if c.priority == 3]
            scenes = [c for c in deduped if c.priority == 2]
            uniforms = [c for c in deduped if c.priority == 1]

            selected: list[_CandidateFrame] = list(boundaries[:effective_max])
            remaining = effective_max - len(selected)

            if remaining > 0 and scenes:
                # Reserve up to half remaining slots (or all if no uniforms) for scene spikes
                scene_quota = remaining if not uniforms else max(1, min(len(scenes), remaining // 2 + 2))
                if len(scenes) <= scene_quota:
                    selected.extend(scenes)
                else:
                    idxs = [
                        int(round(i * (len(scenes) - 1) / max(scene_quota - 1, 1)))
                        for i in range(scene_quota)
                    ]
                    selected.extend(scenes[i] for i in dict.fromkeys(idxs))
                remaining = effective_max - len(selected)

            if remaining > 0 and uniforms:
                if len(uniforms) <= remaining:
                    selected.extend(uniforms)
                else:
                    idxs = [
                        int(round(i * (len(uniforms) - 1) / max(remaining - 1, 1)))
                        for i in range(remaining)
                    ]
                    selected.extend(uniforms[i] for i in dict.fromkeys(idxs))

            selected.sort(key=lambda c: c.timestamp_sec)
        else:
            selected = deduped

        # 6. Copy selected PNGs into deterministic final locations in out_dir
        sampled: list[SampledFrame] = []
        for idx, cand in enumerate(selected):
            ts_rounded = round(max(0.0, cand.timestamp_sec), 3)
            final_name = f"frame_{idx:03d}_t{ts_rounded:06.2f}s.png"
            final_path = dst_dir / final_name
            shutil.copy2(cand.source_path, final_path)
            with Image.open(final_path) as im:
                w, h = im.size
            sampled.append(
                SampledFrame(
                    frame_index=idx,
                    timestamp_sec=ts_rounded,
                    file_path=final_path,
                    reason=cand.reason,
                    width=w,
                    height=h,
                )
            )

    return sampled


def _load_header_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_contact_sheet(
    frames: Sequence[SampledFrame | Path | str],
    out_path: Path | str,
    *,
    cols: int = 4,
    tile_size: tuple[int, int] = (320, 320),
    header_bar_height: int = 28,
    title: str = "AUDIT CONTACT SHEET",
) -> Path:
    """Build a Pillow contact sheet with timestamp header bars placed ABOVE each tile.

    Guarantees video pixels are NEVER occluded by overlay text. Also updates
    `frame.contact_sheet_cell` in-place when `SampledFrame` items are supplied.
    """
    if not frames:
        raise ValueError("Cannot build contact sheet from an empty frame sequence.")

    dst = Path(out_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    normalized: list[tuple[int, float, Path, str, SampledFrame | None]] = []
    for idx, item in enumerate(frames):
        if isinstance(item, SampledFrame):
            normalized.append((item.frame_index, item.timestamp_sec, item.file_path, item.reason, item))
        else:
            normalized.append((idx, 0.0, Path(item), "frame", None))

    n = len(normalized)
    eff_cols = max(1, min(int(cols), n))
    rows = (n + eff_cols - 1) // eff_cols

    tile_w, tile_h = tile_size
    pad = 16
    banner_h = 46
    hdr_h = max(24, int(header_bar_height))

    canvas_w = eff_cols * tile_w + (eff_cols + 1) * pad
    canvas_h = banner_h + rows * (hdr_h + tile_h) + (rows + 1) * pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)

    banner_font = _load_header_font(18)
    tile_font = _load_header_font(13)

    # Top title banner
    draw.rectangle([(0, 0), (canvas_w, banner_h)], fill=(12, 16, 24))
    draw.text(
        (pad, 13),
        f"{title}  |  {n} sampled frame{'s' if n != 1 else ''}",
        fill=(241, 245, 249),
        font=banner_font,
    )

    for cell_idx, (frame_idx, ts_sec, fpath, reason, obj) in enumerate(normalized):
        row = cell_idx // eff_cols
        col = cell_idx % eff_cols
        x0 = pad + col * (tile_w + pad)
        y0 = banner_h + pad + row * (hdr_h + tile_h + pad)

        # Header bar STRICTLY ABOVE tile pixels (y0 .. y0 + hdr_h - 1)
        draw.rectangle([(x0, y0), (x0 + tile_w - 1, y0 + hdr_h - 1)], fill=(38, 48, 66))
        reason_tag = reason.replace("boundary_", "bnd:").replace("scene_change", "scene")
        label = f"#{frame_idx:02d}  t={ts_sec:.2f}s  [{reason_tag}]"
        draw.text((x0 + 8, y0 + max(4, (hdr_h - 16) // 2)), label, fill=(248, 250, 252), font=tile_font)

        # Tile image viewport STRICTLY BELOW header bar (y0 + hdr_h .. y0 + hdr_h + tile_h - 1)
        tile_top = y0 + hdr_h
        draw.rectangle(
            [(x0, tile_top), (x0 + tile_w - 1, tile_top + tile_h - 1)],
            fill=(26, 31, 42),
            outline=(58, 68, 86),
            width=1,
        )

        if fpath.is_file():
            with Image.open(fpath) as raw:
                rgb = raw.convert("RGB")
                fitted = ImageOps.contain(rgb, (tile_w - 2, tile_h - 2), Image.Resampling.LANCZOS)
                px = x0 + (tile_w - fitted.width) // 2
                py = tile_top + (tile_h - fitted.height) // 2
                canvas.paste(fitted, (px, py))

        if obj is not None:
            obj.contact_sheet_cell = cell_idx

    suffix = dst.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        canvas.save(dst, format="JPEG", quality=92, optimize=True)
    else:
        canvas.save(dst, format="PNG")
    return dst


__all__ = [
    "VideoProbeResult",
    "SampledFrame",
    "probe_image",
    "probe_video",
    "sample_video_frames",
    "build_contact_sheet",
]
