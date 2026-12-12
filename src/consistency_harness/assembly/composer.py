"""Stage 7: Deterministic FFmpeg Final Video Assembly.

Normalizes all winning shot MP4s to unified resolution, fps, `yuv420p`, `bt709`
color metadata, and concatenates them cleanly via `ffmpeg` into
`run_dir/final/assembled.mp4`.

Supports:
- 1-shot and multi-shot concatenation
- Optional clean post-generation `drawtext` CTA / subtitle overlay (never baked by AI video models)
- Optional external audio mixing (TTS / BGM)
- Strict `ffprobe` verification of the resulting MP4 stream
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from consistency_harness.inspector.frame_sampler import probe_video
from consistency_harness.providers.base import resolve_dimensions


class AssemblyError(RuntimeError):
    """Raised when FFmpeg normalization or concatenation fails."""


@dataclass(frozen=True)
class ClipSpec:
    """Single winning shot clip to include in Stage 7 final assembly."""

    video_path: Path
    shot_id: str = ""
    subtitle_text: str | None = None


@dataclass(frozen=True)
class AssemblyResult:
    """Verified metadata for the assembled final MP4."""

    output_path: Path
    clip_count: int
    width: int
    height: int
    fps: float
    duration_sec: float
    codec: str
    has_audio: bool
    subtitles_burned: bool = False


def _find_drawtext_font() -> str | None:
    """Locate a reliable macOS/Linux TrueType font supporting English and CJK."""
    candidates = (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    )
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


def _escape_drawtext(text: str) -> str:
    """Escape text safely for FFmpeg `drawtext=text='...'` filter expressions."""
    cleaned = " ".join((text or "").strip().splitlines()).strip()
    cleaned = cleaned.replace("\\", "\\\\")
    cleaned = cleaned.replace(":", "\\:")
    cleaned = cleaned.replace("'", "\\'")
    cleaned = cleaned.replace("%", "\\%")
    cleaned = cleaned.replace("[", "\\[").replace("]", "\\]")
    return cleaned


def _ffmpeg_supports_drawtext(ffmpeg_bin: str) -> bool:
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return "drawtext" in (proc.stdout or "")
    except (OSError, subprocess.SubprocessError):
        return False


def compose_video(
    clips: Sequence[ClipSpec | Path | str],
    output_path: Path | str,
    *,
    aspect_ratio: str | None = None,
    resolution: str | None = None,
    width: int | None = None,
    height: int | None = None,
    fps: int = 24,
    pad_color: str = "0xF5F6F8",
    burn_subtitles: bool = False,
    cta_overlay_text: str | None = None,
    audio_path: Path | str | None = None,
) -> AssemblyResult:
    """Normalize and concatenate winning shot clips into a single H.264 `yuv420p` MP4."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise AssemblyError("ffmpeg binary not found on PATH; cannot assemble final video.")

    normalized_clips: list[ClipSpec] = []
    for idx, item in enumerate(clips):
        if isinstance(item, ClipSpec):
            p = Path(item.video_path).resolve()
            spec = ClipSpec(video_path=p, shot_id=item.shot_id or f"clip_{idx + 1}", subtitle_text=item.subtitle_text)
        else:
            p = Path(item).resolve()
            spec = ClipSpec(video_path=p, shot_id=f"clip_{idx + 1}", subtitle_text=None)
        if not spec.video_path.is_file():
            raise AssemblyError(f"Input clip missing on disk: {spec.video_path}")
        normalized_clips.append(spec)

    if not normalized_clips:
        raise AssemblyError("Cannot assemble final video from zero input clips.")

    # Resolve unified target (width, height)
    if width is not None and height is not None:
        target_w = width if width % 2 == 0 else width + 1
        target_h = height if height % 2 == 0 else height + 1
    else:
        first_probe = probe_video(normalized_clips[0].video_path)
        if first_probe.valid_stream and first_probe.width >= 64 and first_probe.height >= 64 and aspect_ratio is None:
            target_w = first_probe.width if first_probe.width % 2 == 0 else first_probe.width + 1
            target_h = first_probe.height if first_probe.height % 2 == 0 else first_probe.height + 1
        elif first_probe.valid_stream and first_probe.width >= 64 and first_probe.height >= 64:
            # Prefer exact native dimensions of winning clips when aspect ratios match
            req_w, req_h = resolve_dimensions(
                aspect_ratio=aspect_ratio or "9:16",
                resolution=resolution or "768p",
            )
            src_ar = first_probe.width / max(first_probe.height, 1)
            req_ar = req_w / max(req_h, 1)
            if abs(src_ar - req_ar) / max(req_ar, 1e-6) < 0.05:
                target_w = first_probe.width if first_probe.width % 2 == 0 else first_probe.width + 1
                target_h = first_probe.height if first_probe.height % 2 == 0 else first_probe.height + 1
            else:
                target_w, target_h = req_w, req_h
        else:
            target_w, target_h = resolve_dimensions(
                aspect_ratio=aspect_ratio or "9:16",
                resolution=resolution or "768p",
            )

    target_fps = max(12, min(int(fps or 24), 60))
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    can_drawtext = False
    font_path: str | None = None
    wants_text = burn_subtitles or bool(cta_overlay_text)
    if wants_text:
        can_drawtext = _ffmpeg_supports_drawtext(ffmpeg_bin)
        font_path = _find_drawtext_font()

    cmd: list[str] = [ffmpeg_bin, "-y", "-loglevel", "error"]
    for clip in normalized_clips:
        cmd.extend(["-i", str(clip.video_path)])

    has_external_audio = False
    audio_input_idx: int | None = None
    if audio_path is not None:
        aud = Path(audio_path).resolve()
        if not aud.is_file():
            raise AssemblyError(f"Audio file missing on disk: {aud}")
        audio_input_idx = len(normalized_clips)
        cmd.extend(["-i", str(aud)])
        has_external_audio = True

    filter_chains: list[str] = []
    subtitles_applied = False
    font_size = max(20, int(round(min(target_w, target_h) * 0.042)))

    for idx, clip in enumerate(normalized_clips):
        chain = [
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease",
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color={pad_color}",
            f"fps={target_fps}",
            "format=yuv420p",
            "setsar=1",
            "setpts=PTS-STARTPTS",
        ]
        if burn_subtitles and clip.subtitle_text and can_drawtext:
            escaped = _escape_drawtext(clip.subtitle_text)
            if escaped:
                font_opt = f"fontfile='{font_path}':" if font_path else ""
                chain.append(
                    f"drawtext={font_opt}text='{escaped}':"
                    f"fontcolor=white:fontsize={font_size}:"
                    "box=1:boxcolor=black@0.55:boxborderw=10:"
                    "x=(w-text_w)/2:y=h-text_h-48"
                )
                subtitles_applied = True
        filter_chains.append(f"[{idx}:v]{','.join(chain)}[v{idx}]")

    if len(normalized_clips) == 1:
        concat_label = "v0"
    else:
        inputs_concat = "".join(f"[v{i}]" for i in range(len(normalized_clips)))
        filter_chains.append(f"{inputs_concat}concat=n={len(normalized_clips)}:v=1:a=0[vcat]")
        concat_label = "vcat"

    final_v_label = concat_label
    if cta_overlay_text and can_drawtext:
        escaped_cta = _escape_drawtext(cta_overlay_text)
        if escaped_cta:
            font_opt = f"fontfile='{font_path}':" if font_path else ""
            filter_chains.append(
                f"[{concat_label}]drawtext={font_opt}text='{escaped_cta}':"
                f"fontcolor=white:fontsize={font_size}:"
                "box=1:boxcolor=black@0.65:boxborderw=10:"
                "x=(w-text_w)/2:y=42[vout]"
            )
            final_v_label = "vout"
            subtitles_applied = True

    cmd.extend(["-filter_complex", ";".join(filter_chains)])
    cmd.extend(["-map", f"[{final_v_label}]"])

    if has_external_audio and audio_input_idx is not None:
        cmd.extend(["-map", f"{audio_input_idx}:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"])
    else:
        cmd.append("-an")

    cmd.extend(
        [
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
            str(out_file),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_file.is_file() or out_file.stat().st_size == 0:
        raise AssemblyError(
            f"ffmpeg final assembly failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )

    probed = probe_video(out_file)
    if not probed.valid_stream:
        raise AssemblyError(
            f"Assembled MP4 failed ffprobe validation ({out_file}): {probed.issues}"
        )

    return AssemblyResult(
        output_path=out_file,
        clip_count=len(normalized_clips),
        width=probed.width,
        height=probed.height,
        fps=probed.fps,
        duration_sec=probed.duration_sec,
        codec=probed.codec or "h264",
        has_audio=probed.has_audio,
        subtitles_burned=subtitles_applied,
    )


__all__ = [
    "AssemblyError",
    "ClipSpec",
    "AssemblyResult",
    "compose_video",
]
