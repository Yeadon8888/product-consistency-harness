"""Deterministic offline MockProvider (¥0) for 100% reproducible E2E verification.

Implements `ImageProvider`, `VideoProvider`, and `VLMProvider`:
- Renders REAL valid PNG keyframes (`Pillow`) and REAL valid H.264 MP4 videos
  (`ffmpeg` rawvideo pipe) depicting the actual product from `ProductBible`
  (canonical silhouette proportions, exact hex/Lab colors, legible brand copy,
  and subtle realistic camera motion).
- Supports configurable, deterministic **defect injection** (`logo_garble`,
  `color_shift`, `aspect_stretch`, `temporal_flicker`, `forbidden_text`,
  `multi_defect`, `none`) keyed by `attempt_number`, `repair_level`, prompt
  repair patches, or `shot_id` so the Inspector + Controller self-healing loop
  is verified end-to-end offline (FAIL <= 85.0 -> PASS >= 99.0).
- Mock `VLMProvider` inspects actual candidate pixel/frame cues plus artifact
  metadata and returns schema-compatible `VLMAuditResult` (`dimension_scores`
  and valid `Defect[]`).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from consistency_harness.bible.extractor import hex_to_rgb, rgb_to_hex, srgb_to_lab
from consistency_harness.bible.reference_pack import (
    compute_foreground_bbox,
    extract_foreground_mask,
)
from consistency_harness.models import (
    CameraMotion,
    Defect,
    DefectCategory,
    DefectSource,
    ProductBible,
    ProviderName,
    RepairLevel,
    Severity,
    TextZone,
    VlmProviderName,
)
from consistency_harness.providers.base import (
    ImageGenRequest,
    ImageGenResult,
    ProviderError,
    VideoGenRequest,
    VideoGenResult,
    VLMAuditRequest,
    VLMAuditResult,
    resolve_dimensions,
)

STUDIO_BG_RGB: tuple[int, int, int] = (245, 246, 248)
DEFAULT_BODY_RGB: tuple[int, int, int] = (27, 77, 62)
DEFAULT_CAP_RGB: tuple[int, int, int] = (212, 175, 55)
DEFAULT_LABEL_RGB: tuple[int, int, int] = (250, 249, 246)
INK_DARK_RGB: tuple[int, int, int] = (17, 24, 39)

# Prompt substrings added by repair playbooks (distinct from ShotPlanner's base lock suffix)
_REPAIR_PROMPT_MARKERS: tuple[str, ...] = (
    "[repair",
    "repair_patch",
    "repair patch",
    "prompt_patch",
    "prompt patch",
    "heal_override",
    "surgical fix",
    "l1_prompt_patch",
    "l2_keyframe_reanchor",
    "l3_temporal_anchor_tighten",
    "l4_provider_strategy_switch",
    "l5_hybrid_composite_or_split",
)

SUPPORTED_DEFECT_SCENARIOS: frozenset[str] = frozenset(
    {
        "none",
        "logo_garble",
        "forbidden_text",
        "watermark",
        "color_shift",
        "aspect_stretch",
        "temporal_flicker",
        "multi_defect",
    }
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    clamped = max(10, int(size))
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=clamped)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    center_x: int,
    y: int,
    text: str,
    max_width: int,
    base_size: int,
    fill: tuple[int, int, int] = INK_DARK_RGB,
) -> int:
    """Draw centered text auto-fitted inside `max_width`; returns rendered line height."""
    size = max(12, base_size)
    font = _load_font(size)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    while tw > max_width and size > 12:
        size = max(12, int(size * 0.88))
        font = _load_font(size)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
    th = max(1, bbox[3] - bbox[1])
    draw.text((center_x - tw // 2, y), text, fill=fill, font=font)
    return th


def garble_brand_text(text: str) -> str:
    """Deterministically garble brand typography for `logo_garble` testing."""
    cleaned = text.strip()
    if cleaned.upper() == "FLOWFIELD":
        return "FL0WFI3LD"
    table = str.maketrans(
        {
            "O": "0",
            "o": "0",
            "E": "3",
            "e": "3",
            "A": "4",
            "a": "4",
            "I": "1",
            "S": "5",
            "B": "8",
        }
    )
    garbled = cleaned.translate(table)
    if garbled == cleaned:
        if len(cleaned) >= 4:
            mid = len(cleaned) // 2
            garbled = cleaned[: mid - 1] + "X9" + cleaned[mid + 1 :]
        else:
            garbled = f"{cleaned}9X"
    return garbled


def shift_color_high_delta_e(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Produce a deterministic shifted RGB guaranteed to exceed Delta-E > 25."""
    r, g, b = rgb
    # Emerald / green / cool body -> vivid magenta (#D91E85, Delta-E00 > 60)
    if g >= r and g >= b:
        return (217, 30, 133)
    # Warm / reddish body -> vivid cyan (#12C6D6, Delta-E00 > 55)
    if r >= b:
        return (18, 198, 214)
    # Blue / purple body -> vivid orange-yellow (#F29F05, Delta-E00 > 55)
    return (242, 159, 5)


def _extract_bible_palette(
    bible: ProductBible | None,
) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    """Derive `(body_rgb, cap_rgb, label_rgb)` faithfully from `ProductBible`."""
    if bible is None or not bible.invariants.color_palette:
        return (DEFAULT_BODY_RGB, DEFAULT_CAP_RGB, DEFAULT_LABEL_RGB)

    parsed: list[tuple[tuple[int, int, int], float, str]] = []
    for c in bible.invariants.color_palette:
        rgb = hex_to_rgb(c.hex)
        l_star = float(c.lab[0]) if c.lab else float(srgb_to_lab(rgb)[0])
        parsed.append((rgb, l_star, c.part_name.lower()))

    # Primary body color: first non-near-white color (typically primary_body)
    body_rgb = parsed[0][0]
    for rgb, l_star, part in parsed:
        if "body" in part or "primary" in part:
            body_rgb = rgb
            break
        if l_star < 85.0:
            body_rgb = rgb
            break

    # Label panel color: any bright/ivory color in palette, else default ivory
    label_rgb = DEFAULT_LABEL_RGB
    for rgb, l_star, _part in parsed:
        if l_star >= 85.0 and rgb != body_rgb:
            label_rgb = rgb
            break

    # Cap / metallic trim color: distinct non-white accent color
    cap_rgb = DEFAULT_CAP_RGB
    for rgb, l_star, part in parsed:
        if rgb != body_rgb and rgb != label_rgb and (l_star < 85.0 or "trim" in part or "cap" in part):
            cap_rgb = rgb
            break

    return (body_rgb, cap_rgb, label_rgb)


def _extract_front_texts(
    bible: ProductBible | None,
    shot_active_ids: list[str] | None = None,
) -> list[str]:
    """Select active crisp brand/product lines to render on the product label."""
    if bible is None:
        return ["FLOWFIELD", "LUMIERE", "50ml"]

    all_invariants = bible.invariants.must_preserve_text
    front_zones = {
        TextZone.FRONT_TOP,
        TextZone.FRONT_CENTER,
        TextZone.FRONT_BOTTOM,
        TextZone.LABEL_ANY,
    }
    selected: list[str] = []
    if shot_active_ids:
        active_set = set(shot_active_ids)
        for inv in all_invariants:
            if inv.text_id in active_set and inv.zone in front_zones:
                selected.append(inv.exact_text)
    if not selected:
        for inv in all_invariants:
            if inv.zone in front_zones:
                selected.append(inv.exact_text)
    if not selected:
        selected = [bible.brand_name, bible.product_name]

    # Deduplicate preserving order; cap at 3 clear lines so OCR stays crisp
    deduped = list(dict.fromkeys(s.strip() for s in selected if s.strip()))
    return deduped[:3] or ["FLOWFIELD"]


def _sidecar_path(artifact_path: Path) -> Path:
    return artifact_path.parent / f".{artifact_path.name}.mock_meta.json"


def _write_sidecar(artifact_path: Path, data: dict[str, Any]) -> None:
    try:
        _sidecar_path(artifact_path).write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


def _read_sidecar(artifact_path: Path | str | None) -> dict[str, Any] | None:
    if artifact_path is None:
        return None
    p = Path(artifact_path)
    sc = _sidecar_path(p)
    if sc.is_file():
        try:
            loaded = json.loads(sc.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
        except (OSError, ValueError):
            return None
    return None


def _encode_frames_to_mp4(
    frames: list[Image.Image],
    output_path: Path,
    *,
    fps: int = 24,
) -> None:
    """Pipe RGB24 Pillow frames directly into `ffmpeg` to produce a valid H.264 MP4."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ProviderError("ffmpeg binary not found on PATH; cannot encode mock MP4.", provider="mock")
    if not frames:
        raise ValueError("Cannot encode empty frame list.")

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
    raw_stream = b"".join(frame.convert("RGB").tobytes() for frame in frames)
    proc = subprocess.run(cmd, input=raw_stream, capture_output=True, check=False)
    if proc.returncode != 0 or not output_path.is_file():
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ProviderError(
            f"ffmpeg failed to encode mock MP4 ({proc.returncode}): {err}",
            provider="mock",
        )


def _probe_basic_video(video_path: Path) -> tuple[int, int, float, float]:
    """Return `(width, height, duration_sec, fps)` via `ffprobe` if available."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not video_path.is_file():
        return (0, 0, 0.0, 24.0)
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate:format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return (0, 0, 0.0, 24.0)
    try:
        info = json.loads(proc.stdout)
        stream = (info.get("streams") or [{}])[0]
        w = int(stream.get("width", 0))
        h = int(stream.get("height", 0))
        dur = float((info.get("format") or {}).get("duration", 0.0))
        rfr = str(stream.get("r_frame_rate", "24/1"))
        if "/" in rfr:
            num, den = rfr.split("/", 1)
            fps = float(num) / max(float(den), 1.0)
        else:
            fps = float(rfr)
        return (w, h, round(dur, 4), round(fps, 3))
    except (ValueError, KeyError, TypeError):
        return (0, 0, 0.0, 24.0)


class MockProvider:
    """Deterministic ¥0 offline provider implementing Image, Video, and VLM protocols.

    Args:
        defect_scenario: Default defect to inject on unhealed attempt 1:
            `"none"`, `"logo_garble"`, `"color_shift"`, `"aspect_stretch"`,
            `"temporal_flicker"`, `"forbidden_text"`, `"watermark"`, or `"multi_defect"`.
        shot_scenarios: Optional per-shot overrides `{shot_id: defect_scenario}`.
        include_watermark: If True, also draws `"AI DEMO"` watermark during `"logo_garble"`.
        heal_at_attempt: Attempt index at which defects automatically heal even if no
            explicit `repair_level` is passed (default `2`).
        heal_on_repair_levels: Set of `RepairLevel` values that heal an active defect
            (default: all L1..L5).
    """

    provider_name: ProviderName = ProviderName.MOCK
    vlm_provider_name: VlmProviderName = VlmProviderName.MOCK

    def __init__(
        self,
        *,
        defect_scenario: str = "none",
        shot_scenarios: dict[str, str] | None = None,
        include_watermark: bool = False,
        heal_at_attempt: int = 2,
        heal_on_repair_levels: set[RepairLevel] | None = None,
    ) -> None:
        self.defect_scenario = (defect_scenario or "none").strip().lower()
        self.shot_scenarios: dict[str, str] = {
            k: v.strip().lower() for k, v in (shot_scenarios or {}).items()
        }
        self.include_watermark = include_watermark
        self.heal_at_attempt = max(2, int(heal_at_attempt))
        self.heal_on_repair_levels: set[RepairLevel] = (
            set(heal_on_repair_levels)
            if heal_on_repair_levels is not None
            else set(RepairLevel)
        )
        self._artifact_registry: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Scenario & Healing Resolution
    # ------------------------------------------------------------------

    def _resolve_active_defect(
        self,
        *,
        request_scenario: str | None,
        shot_id: str | None,
        attempt_number: int,
        repair_level: RepairLevel | str | None,
        prompt: str,
        metadata: dict[str, Any],
    ) -> tuple[str, bool]:
        """Return `(active_defect, healed)` for this generation call."""
        configured = (
            request_scenario
            or (self.shot_scenarios.get(shot_id) if shot_id else None)
            or self.defect_scenario
            or "none"
        ).strip().lower()

        if configured == "none":
            return ("none", False)

        if metadata.get("force_defect") is True:
            return (configured, False)

        # Multi-defect heals progressively: attempt 1 -> logo+color, attempt 2 -> logo only, attempt 3+ -> clean
        if configured == "multi_defect":
            if repair_level in (
                RepairLevel.L2_KEYFRAME_REANCHOR,
                RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
                RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
                RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
            ) or attempt_number >= 3:
                return ("none", True)
            if repair_level == RepairLevel.L1_PROMPT_PATCH or attempt_number == 2:
                return ("logo_garble", False)
            return ("multi_defect", False)

        # Check explicit repair level
        parsed_level: RepairLevel | None = None
        if repair_level is not None:
            try:
                parsed_level = RepairLevel(str(repair_level))
            except ValueError:
                parsed_level = None

        if parsed_level is not None and parsed_level in self.heal_on_repair_levels:
            return ("none", True)

        # Check explicit repair patch markers in prompt
        prompt_lower = (prompt or "").lower()
        if any(marker in prompt_lower for marker in _REPAIR_PROMPT_MARKERS):
            return ("none", True)

        # Check attempt number threshold
        if attempt_number >= self.heal_at_attempt:
            return ("none", True)

        return (configured, False)

    # ------------------------------------------------------------------
    # Core Product Frame Renderer
    # ------------------------------------------------------------------

    def _render_product_frame(
        self,
        *,
        width: int,
        height: int,
        bible: ProductBible | None,
        active_defect: str,
        shot_active_text_ids: list[str] | None = None,
        include_watermark: bool = False,
        scale: float = 1.0,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        flicker_spike: bool = False,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Render a crisp studio frame of the product with optional controlled defect."""
        body_rgb, cap_rgb, label_rgb = _extract_bible_palette(bible)
        expected_body_rgb = body_rgb
        expected_texts = _extract_front_texts(bible, shot_active_text_ids)
        rendered_texts = list(expected_texts)

        target_ar = 0.4561
        if bible is not None and bible.invariants.geometry.canonical_aspect_ratios.front:
            target_ar = float(bible.invariants.geometry.canonical_aspect_ratios.front)

        # Apply configured defect transformations
        draw_watermark_text: str | None = None
        aspect_multiplier = 1.0

        if active_defect in ("logo_garble", "multi_defect"):
            rendered_texts = [garble_brand_text(rendered_texts[0]), *rendered_texts[1:]]
            if include_watermark:
                draw_watermark_text = "AI DEMO"

        if active_defect in ("forbidden_text", "watermark"):
            draw_watermark_text = "SORA AI WATERMARK"

        if active_defect in ("color_shift", "multi_defect"):
            body_rgb = shift_color_high_delta_e(body_rgb)

        if active_defect == "aspect_stretch":
            aspect_multiplier = 1.65

        # Flicker spike frame: harsh flash background + displaced/inverted morph silhouette
        bg_rgb = STUDIO_BG_RGB
        if flicker_spike:
            bg_rgb = (255, 255, 255)
            body_rgb = (255 - body_rgb[0], 255 - body_rgb[1], 255 - body_rgb[2])
            cap_rgb = (30, 30, 30)
            offset_x += width * 0.14
            scale *= 1.18

        canvas = Image.new("RGB", (width, height), bg_rgb)
        draw = ImageDraw.Draw(canvas)

        # Compute exact product foreground dimensions preserving canonical aspect ratio
        base_fg_h = int(round(height * 0.62 * scale))
        effective_ar = target_ar * aspect_multiplier
        base_fg_w = int(round(base_fg_h * effective_ar))

        # Clamp within canvas margins so studio borders always surround the product
        max_fg_w = int(width * (0.86 if aspect_multiplier > 1.0 else 0.72))
        max_fg_h = int(height * 0.78)
        if base_fg_w > max_fg_w:
            shrink = max_fg_w / max(base_fg_w, 1)
            base_fg_w = max_fg_w
            base_fg_h = max(60, int(round(base_fg_h * shrink)))
        if base_fg_h > max_fg_h:
            shrink = max_fg_h / max(base_fg_h, 1)
            base_fg_h = max_fg_h
            base_fg_w = max(40, int(round(base_fg_w * shrink)))

        cx = int(round(width * 0.5 + offset_x))
        cy = int(round(height * 0.5 + offset_y))
        x0 = cx - base_fg_w // 2
        x1 = x0 + base_fg_w
        y0 = cy - base_fg_h // 2
        y1 = y0 + base_fg_h

        # Proportions identical to conftest.py synthetic front.png (IoU > 0.97!)
        cap_h = max(14, int(round(base_fg_h * (80.0 / 570.0))))
        neck_h = max(6, int(round(base_fg_h * (17.0 / 570.0))))
        cap_w = max(20, int(round(base_fg_w * (110.0 / 260.0))))
        neck_w = max(24, int(round(base_fg_w * (140.0 / 260.0))))

        cap_x0 = cx - cap_w // 2
        cap_x1 = cap_x0 + cap_w
        neck_x0 = cx - neck_w // 2
        neck_x1 = neck_x0 + neck_w
        body_y0 = y0 + cap_h + neck_h
        body_h = max(40, y1 - body_y0)

        # Metallic cap
        draw.rounded_rectangle(
            [(cap_x0, y0), (cap_x1, y0 + cap_h)],
            radius=max(4, int(cap_w * 0.09)),
            fill=cap_rgb,
        )
        # Neck ring (slightly darker accent)
        neck_rgb = (
            max(0, int(cap_rgb[0] * 0.89)),
            max(0, int(cap_rgb[1] * 0.89)),
            max(0, int(cap_rgb[2] * 0.82)),
        )
        draw.rectangle([(neck_x0, y0 + cap_h), (neck_x1, body_y0)], fill=neck_rgb)

        # Bottle body
        body_radius = max(8, int(round(base_fg_w * 0.092)))
        draw.rounded_rectangle(
            [(x0, body_y0), (x1, y1)],
            radius=body_radius,
            fill=body_rgb,
        )

        # Crisp front label panel (nested inside body so exterior floodfill stays outside)
        pad_x = max(8, int(round(base_fg_w * (25.0 / 260.0))))
        lbl_x0 = x0 + pad_x
        lbl_x1 = x1 - pad_x
        lbl_y0 = body_y0 + int(round(body_h * (78.0 / 473.0)))
        lbl_y1 = lbl_y0 + int(round(body_h * (280.0 / 473.0)))
        border_w = max(2, int(round(base_fg_w * 0.015)))

        draw.rectangle(
            [(lbl_x0, lbl_y0), (lbl_x1, lbl_y1)],
            fill=label_rgb,
            outline=cap_rgb,
            width=border_w,
        )

        # Brand / product typography
        lbl_w = max(20, lbl_x1 - lbl_x0)
        lbl_h = max(20, lbl_y1 - lbl_y0)
        max_text_w = int(lbl_w * 0.86)

        if rendered_texts:
            y_brand = lbl_y0 + int(lbl_h * 0.14)
            brand_size = max(16, int(round(lbl_w * 0.165)))
            th1 = _draw_centered_text(
                draw, cx, y_brand, rendered_texts[0], max_text_w, brand_size
            )
            rule_y = y_brand + th1 + max(6, int(lbl_h * 0.06))
            rule_pad = int(lbl_w * 0.16)
            draw.line(
                [(lbl_x0 + rule_pad, rule_y), (lbl_x1 - rule_pad, rule_y)],
                fill=cap_rgb,
                width=max(2, border_w - 1),
            )
            if len(rendered_texts) >= 2:
                y_prod = rule_y + max(8, int(lbl_h * 0.07))
                prod_size = max(14, int(round(lbl_w * 0.14)))
                _draw_centered_text(
                    draw, cx, y_prod, rendered_texts[1], max_text_w, prod_size
                )
            if len(rendered_texts) >= 3:
                y_sub = lbl_y0 + int(lbl_h * 0.72)
                sub_size = max(13, int(round(lbl_w * 0.115)))
                _draw_centered_text(
                    draw, cx, y_sub, rendered_texts[2], max_text_w, sub_size
                )

        # Optional forbidden / watermark overlay badge (for watermark / logo_garble tests)
        if draw_watermark_text:
            wm_font = _load_font(max(18, int(width * 0.042)))
            wb = draw.textbbox((0, 0), draw_watermark_text, font=wm_font)
            ww, wh = wb[2] - wb[0], wb[3] - wb[1]
            margin = max(14, int(width * 0.03))
            bx0 = width - ww - margin * 2
            by0 = height - wh - margin * 2
            draw.rectangle(
                [(bx0 - 8, by0 - 6), (bx0 + ww + 8, by0 + wh + 6)],
                fill=(255, 255, 255),
                outline=(220, 38, 38),
                width=2,
            )
            draw.text((bx0, by0), draw_watermark_text, fill=(185, 28, 28), font=wm_font)

        rendered_ar = round(base_fg_w / max(base_fg_h, 1), 4)
        ar_error_pct = round(abs(rendered_ar - target_ar) / max(target_ar, 1e-6) * 100.0, 2)
        render_meta = {
            "active_defect": active_defect,
            "expected_texts": expected_texts,
            "rendered_texts": rendered_texts,
            "watermark_text": draw_watermark_text,
            "expected_body_hex": rgb_to_hex(expected_body_rgb),
            "rendered_body_hex": rgb_to_hex(body_rgb),
            "expected_aspect_ratio": round(target_ar, 4),
            "rendered_aspect_ratio": rendered_ar,
            "aspect_error_pct": ar_error_pct,
        }
        return (canvas, render_meta)

    # ------------------------------------------------------------------
    # ImageProvider Implementation
    # ------------------------------------------------------------------

    def generate_keyframe(self, request: ImageGenRequest) -> ImageGenResult:
        """Render a deterministic synthetic PNG keyframe."""
        out_path = Path(request.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Keep mock keyframes reasonably fast while high-resolution enough for accurate OCR
        res = request.resolution or "768p"
        if res.upper() in ("2K", "4K"):
            res = "768p"
        width, height = resolve_dimensions(
            aspect_ratio=request.aspect_ratio,
            resolution=res,
            size=request.size,
        )

        active_defect, healed = self._resolve_active_defect(
            request_scenario=request.defect_scenario,
            shot_id=request.resolved_shot_id(),
            attempt_number=request.attempt_number,
            repair_level=request.repair_level,
            prompt=request.prompt,
            metadata=request.metadata,
        )
        include_wm = bool(
            request.metadata.get("include_watermark", self.include_watermark)
        )
        active_text_ids = (
            request.shot.audit_overrides.active_text_ids
            if request.shot is not None
            else None
        )

        # Slight scale distinction for end keyframes to simulate controlled micro-push
        scale = 1.03 if request.keyframe_role == "end" else 1.0
        img, render_meta = self._render_product_frame(
            width=width,
            height=height,
            bible=request.product_bible,
            active_defect=active_defect,
            shot_active_text_ids=active_text_ids,
            include_watermark=include_wm,
            scale=scale,
        )
        img.save(out_path, format="PNG")

        meta = {
            **render_meta,
            "artifact_type": "keyframe",
            "attempt_number": request.attempt_number,
            "repair_level": str(request.repair_level) if request.repair_level else None,
            "healed": healed,
            "keyframe_role": request.keyframe_role,
        }
        self._artifact_registry[str(out_path.resolve())] = meta
        _write_sidecar(out_path, meta)

        return ImageGenResult(
            image_path=out_path,
            provider=ProviderName.MOCK,
            model=request.model or "mock-keyframe-v1",
            width=width,
            height=height,
            cost_cny=0.0,
            metadata=meta,
        )

    # ------------------------------------------------------------------
    # VideoProvider Implementation
    # ------------------------------------------------------------------

    def generate_video(self, request: VideoGenRequest) -> VideoGenResult:
        """Render a deterministic valid H.264 MP4 clip with realistic subtle motion."""
        out_path = Path(request.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Cap mock resolution modestly for snappy offline CI while staying crisp for OCR
        res = request.resolution or "768p"
        if res.lower() in ("1080p", "4k", "2k"):
            res = "768p"
        width, height = resolve_dimensions(
            aspect_ratio=request.aspect_ratio,
            resolution=res,
        )
        fps = max(12, min(int(request.fps or 24), 30))
        duration_sec = max(1.0, float(request.duration_sec or 3.0))
        total_frames = max(12, int(round(duration_sec * fps)))

        active_defect, healed = self._resolve_active_defect(
            request_scenario=request.defect_scenario,
            shot_id=request.resolved_shot_id(),
            attempt_number=request.attempt_number,
            repair_level=request.repair_level,
            prompt=request.prompt,
            metadata=request.metadata,
        )
        include_wm = bool(
            request.metadata.get("include_watermark", self.include_watermark)
        )
        active_text_ids = (
            request.shot.audit_overrides.active_text_ids
            if request.shot is not None
            else None
        )

        # Subtle cosine-eased motion keeps adjacent SSIM > 0.985 & zero geometry distortion
        motion_mode = str(request.camera_motion or CameraMotion.MICRO_PUSH.value)
        amp = max(0.0, min(float(request.motion_amplitude), 1.0))
        max_zoom_delta = 0.028 * max(0.25, min(amp, 0.7))
        max_pan_px = width * 0.008 * max(0.2, min(amp, 0.7))

        mid = total_frames // 2
        flicker_indices = (
            {max(1, mid - 1), mid, min(total_frames - 2, mid + 1)}
            if active_defect == "temporal_flicker"
            else set()
        )

        frames: list[Image.Image] = []
        render_meta: dict[str, Any] = {}
        for idx in range(total_frames):
            t = idx / max(total_frames - 1, 1)
            eased = 0.5 - 0.5 * math.cos(math.pi * t)
            scale = 1.0 + max_zoom_delta * eased
            offset_x = 0.0
            offset_y = 0.0
            if motion_mode in (CameraMotion.SLOW_PAN.value, CameraMotion.CONTROLLED_ORBIT.value):
                offset_x = (eased - 0.5) * 2.0 * max_pan_px
            elif motion_mode == CameraMotion.SLOW_TILT.value:
                offset_y = (eased - 0.5) * 2.0 * max_pan_px
            elif motion_mode == CameraMotion.HANDHELD_MILD.value:
                offset_x = math.sin(2.0 * math.pi * t) * max_pan_px * 0.7
                offset_y = math.cos(2.0 * math.pi * t) * max_pan_px * 0.4

            is_flicker = idx in flicker_indices
            frame_img, meta_i = self._render_product_frame(
                width=width,
                height=height,
                bible=request.product_bible,
                active_defect=active_defect,
                shot_active_text_ids=active_text_ids,
                include_watermark=include_wm,
                scale=scale,
                offset_x=offset_x,
                offset_y=offset_y,
                flicker_spike=is_flicker,
            )
            if idx == 0:
                render_meta = meta_i
            frames.append(frame_img)

        _encode_frames_to_mp4(frames, out_path, fps=fps)
        pw, ph, pdur, pfps = _probe_basic_video(out_path)

        meta = {
            **render_meta,
            "artifact_type": "video_shot",
            "attempt_number": request.attempt_number,
            "repair_level": str(request.repair_level) if request.repair_level else None,
            "healed": healed,
            "total_frames": total_frames,
            "flicker_frame_indices": sorted(flicker_indices),
        }
        self._artifact_registry[str(out_path.resolve())] = meta
        _write_sidecar(out_path, meta)

        return VideoGenResult(
            video_path=out_path,
            provider=ProviderName.MOCK,
            model=request.model or "mock-video-v1",
            duration_sec=pdur if pdur > 0 else duration_sec,
            width=pw if pw > 0 else width,
            height=ph if ph > 0 else height,
            fps=pfps if pfps > 0 else float(fps),
            cost_cny=0.0,
            metadata=meta,
        )

    # ------------------------------------------------------------------
    # VLMProvider Implementation
    # ------------------------------------------------------------------

    def audit_visual(self, request: VLMAuditRequest) -> VLMAuditResult:
        """Inspect actual candidate frames/pixels + metadata and return structured `VLMAuditResult`."""
        bible = request.product_bible
        defects: list[Defect] = []

        # Base near-perfect dimension scores (weighted = 99.65 >= 99.0 when clean)
        scores: dict[str, float] = {
            "brand_logo_text": 99.8,
            "geometry_silhouette": 99.6,
            "color_material": 99.7,
            "detail_zone_ownership": 99.5,
            "temporal_stability": 99.6,
        }

        # Collect sidecar / registry metadata if available
        meta: dict[str, Any] | None = None
        for probe_path in (
            request.video_path,
            *(request.candidate_image_paths[:1]),
        ):
            if probe_path is None:
                continue
            resolved = str(Path(probe_path).resolve())
            if resolved in self._artifact_registry:
                meta = self._artifact_registry[resolved]
                break
            sc = _read_sidecar(probe_path)
            if sc is not None:
                meta = sc
                break

        candidate_imgs: list[Path] = [
            Path(p) for p in request.candidate_image_paths if Path(p).is_file()
        ]
        frames_inspected = max(1, len(candidate_imgs))
        evidence_frame = str(candidate_imgs[0]) if candidate_imgs else (
            str(request.video_path) if request.video_path else None
        )
        hero_ref_id = bible.canonical_pack.hero_front_asset_id if bible else None

        detected_categories: set[DefectCategory] = set()

        def _add_defect(
            *,
            category: DefectCategory,
            severity: Severity,
            hard_fail: bool,
            expected: str,
            observed: str,
            root_cause: str,
            repair_level: RepairLevel,
            frame_index: int = 0,
            timestamp_sec: float = 0.0,
            bbox_norm: tuple[float, float, float, float] | None = None,
            confidence: float = 0.96,
        ) -> None:
            if category in detected_categories:
                return
            detected_categories.add(category)
            idx = len(defects) + 1
            defects.append(
                Defect(
                    defect_id=f"def_vlm_{idx:02d}_{category.value.lower()[:20]}",
                    category=category,
                    severity=severity,
                    hard_fail=hard_fail,
                    source=DefectSource.VLM,
                    timestamp_sec=max(0.0, float(timestamp_sec)),
                    frame_index=max(0, int(frame_index)),
                    bbox_norm=bbox_norm,
                    evidence_frame_path=evidence_frame,
                    reference_asset_id=hero_ref_id,
                    expected=expected,
                    observed=observed,
                    root_cause_hypothesis=root_cause,
                    recommended_repair_level=repair_level,
                    confidence=confidence,
                )
            )

        # 1. Metadata-assisted check for exact typography/watermark/flicker defects
        if meta is not None:
            active_defect = str(meta.get("active_defect", "none"))
            if active_defect in ("logo_garble", "multi_defect"):
                expected_txt = ", ".join(meta.get("expected_texts") or ["FLOWFIELD"])
                observed_txt = ", ".join(meta.get("rendered_texts") or ["FL0WFI3LD"])
                scores["brand_logo_text"] = 52.0
                _add_defect(
                    category=DefectCategory.LOGO_GARBLE,
                    severity=Severity.CRITICAL,
                    hard_fail=True,
                    expected=f"Exact front brand typography: {expected_txt}",
                    observed=f"Garbled brand typography rendered: {observed_txt}",
                    root_cause="Diffusion text garbling on front label; needs tighter keyframe anchor or logo ref lock.",
                    repair_level=RepairLevel.L2_KEYFRAME_REANCHOR,
                    bbox_norm=(0.30, 0.35, 0.70, 0.62),
                )

            if meta.get("watermark_text") or active_defect in ("forbidden_text", "watermark"):
                wm = str(meta.get("watermark_text") or "AI DEMO")
                scores["brand_logo_text"] = min(scores["brand_logo_text"], 55.0)
                _add_defect(
                    category=DefectCategory.FORBIDDEN_TEXT,
                    severity=Severity.CRITICAL,
                    hard_fail=True,
                    expected="Zero watermarks or AI-generated overlay badges.",
                    observed=f"Forbidden watermark/overlay text detected: '{wm}'",
                    root_cause="Weak negative watermark lock or provider watermark flag enabled.",
                    repair_level=RepairLevel.L1_PROMPT_PATCH,
                    bbox_norm=(0.68, 0.86, 0.98, 0.98),
                )

            if active_defect in ("color_shift", "multi_defect"):
                scores["color_material"] = 56.0
                _add_defect(
                    category=DefectCategory.COLOR_SHIFT,
                    severity=Severity.CRITICAL,
                    hard_fail=True,
                    expected=f"Primary body color {meta.get('expected_body_hex', '#1B4D3E')}",
                    observed=f"Shifted body color {meta.get('rendered_body_hex', '#D91E85')} (Delta-E > 25)",
                    root_cause="Synthetic lighting/tint overpowering product body albedo.",
                    repair_level=RepairLevel.L1_PROMPT_PATCH,
                    bbox_norm=(0.25, 0.25, 0.75, 0.80),
                )

            if active_defect == "aspect_stretch":
                scores["geometry_silhouette"] = 58.0
                _add_defect(
                    category=DefectCategory.ASPECT_DISTORTION,
                    severity=Severity.CRITICAL,
                    hard_fail=True,
                    expected=f"Canonical aspect ratio {meta.get('expected_aspect_ratio', 0.456)}",
                    observed=(
                        f"Stretched silhouette aspect ratio {meta.get('rendered_aspect_ratio', 0.75)} "
                        f"(error {meta.get('aspect_error_pct', 65.0):.1f}%)"
                    ),
                    root_cause="Horizontal silhouette stretch under unconstrained video diffusion.",
                    repair_level=RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
                    bbox_norm=(0.12, 0.20, 0.88, 0.82),
                )

            if active_defect == "temporal_flicker":
                scores["temporal_stability"] = 60.0
                _add_defect(
                    category=DefectCategory.TEMPORAL_FLICKER,
                    severity=Severity.CRITICAL,
                    hard_fail=True,
                    expected="Smooth frame-to-frame luminance and silhouette continuity.",
                    observed="Severe mid-clip luminance flash and silhouette morph spike.",
                    root_cause="Unanchored mid-clip temporal instability; requires end-frame sandwich and lower motion.",
                    repair_level=RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
                    frame_index=max(1, frames_inspected // 2),
                    timestamp_sec=1.5,
                    bbox_norm=(0.15, 0.15, 0.85, 0.85),
                )

        # 2. Direct pixel-cue inspection on candidate images (works even without sidecar metadata!)
        if candidate_imgs and bible is not None:
            self._inspect_pixels_direct(
                candidate_imgs=candidate_imgs,
                bible=bible,
                scores=scores,
                add_defect=_add_defect,
            )

        if not defects:
            summary = (
                "All product invariants verified against ProductBible with >=99.5% "
                "brand typography, silhouette geometry, color, and temporal consistency."
            )
        else:
            cats = ", ".join(d.category.value for d in defects)
            summary = f"Detected {len(defects)} consistency defect(s): {cats}."

        raw_json = {
            "summary": summary,
            "dimension_scores": scores,
            "defects": [d.model_dump(mode="json") for d in defects],
        }
        return VLMAuditResult(
            provider=VlmProviderName.MOCK,
            model=request.model or "mock-vlm-v1",
            summary=summary,
            dimension_scores=scores,
            defects=defects,
            raw_text=json.dumps(raw_json, ensure_ascii=False),
            raw_json=raw_json,
            cost_cny=0.0,
            frames_inspected=frames_inspected,
            rubric_version=request.rubric_version,
            finish_reason="stop",
            metadata={"sidecar_found": meta is not None},
        )

    def _inspect_pixels_direct(
        self,
        *,
        candidate_imgs: list[Path],
        bible: ProductBible,
        scores: dict[str, float],
        add_defect: Any,
    ) -> None:
        """Lightweight pure-numpy pixel audit on candidate PNGs when sidecar is absent."""
        expected_body_rgb, _, _ = _extract_bible_palette(bible)
        expected_lab = srgb_to_lab(expected_body_rgb)
        max_de = (
            float(bible.invariants.color_palette[0].max_delta_e_00)
            if bible.invariants.color_palette
            else 6.0
        )
        canonical_ar = bible.invariants.geometry.canonical_aspect_ratios.front
        ar_tol_pct = float(bible.invariants.geometry.aspect_tolerance_pct)

        prev_arr: np.ndarray | None = None
        for idx, img_path in enumerate(candidate_imgs):
            try:
                with Image.open(img_path) as img:
                    rgb_img = img.convert("RGB")
                    arr = np.asarray(rgb_img, dtype=np.float32)
                    mask = extract_foreground_mask(rgb_img)
            except OSError:
                continue

            # Check temporal jump between adjacent candidate frames
            if prev_arr is not None and prev_arr.shape == arr.shape:
                mad = float(np.mean(np.abs(arr - prev_arr)))
                if mad > 28.0:
                    scores["temporal_stability"] = min(scores["temporal_stability"], 62.0)
                    add_defect(
                        category=DefectCategory.TEMPORAL_FLICKER,
                        severity=Severity.CRITICAL,
                        hard_fail=True,
                        expected="Smooth adjacent frame continuity (mean pixel delta <= 20).",
                        observed=f"Harsh frame discontinuity at frame {idx} (mean abs delta {mad:.1f}).",
                        root_cause="Abrupt luminance/morph flicker between frames.",
                        repair_level=RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
                        frame_index=idx,
                        timestamp_sec=float(idx) * 0.5,
                    )
            prev_arr = arr

            if idx > 0:
                continue

            # Foreground aspect ratio check on hero frame
            x0, y0, x1, y1 = compute_foreground_bbox(mask)
            fg_w = max(1, x1 - x0 + 1)
            fg_h = max(1, y1 - y0 + 1)
            obs_ar = fg_w / fg_h
            if canonical_ar and canonical_ar > 0:
                ar_err_pct = abs(obs_ar - canonical_ar) / canonical_ar * 100.0
                if ar_err_pct > max(ar_tol_pct * 1.5, 18.0):
                    scores["geometry_silhouette"] = min(scores["geometry_silhouette"], 60.0)
                    add_defect(
                        category=DefectCategory.ASPECT_DISTORTION,
                        severity=Severity.CRITICAL,
                        hard_fail=True,
                        expected=f"Canonical silhouette aspect ratio {canonical_ar:.3f}",
                        observed=f"Observed aspect ratio {obs_ar:.3f} (error {ar_err_pct:.1f}%)",
                        root_cause="Product silhouette stretched or squashed relative to canonical reference.",
                        repair_level=RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
                        frame_index=idx,
                    )

            # Dominant body color check (ignore near-white label pixels)
            fg_pixels = arr[mask]
            if len(fg_pixels) > 50:
                stride = max(1, len(fg_pixels) // 4000)
                sample = fg_pixels[::stride]
                # Exclude near-white interior label pixels and dark ink
                luma = 0.299 * sample[:, 0] + 0.587 * sample[:, 1] + 0.114 * sample[:, 2]
                body_candidates = sample[(luma > 30.0) & (luma < 225.0)]
                if len(body_candidates) > 30:
                    med_rgb = np.median(body_candidates, axis=0)
                    obs_lab = srgb_to_lab(med_rgb)
                    delta_e_approx = float(np.linalg.norm(obs_lab - expected_lab))
                    if delta_e_approx > max(max_de * 2.5, 18.0):
                        scores["color_material"] = min(scores["color_material"], 58.0)
                        add_defect(
                            category=DefectCategory.COLOR_SHIFT,
                            severity=Severity.CRITICAL,
                            hard_fail=True,
                            expected=f"Primary body color {rgb_to_hex(expected_body_rgb)}",
                            observed=f"Observed dominant body color {rgb_to_hex(med_rgb)} (Delta-E ~ {delta_e_approx:.1f})",
                            root_cause="Severe body color shift away from ProductBible palette.",
                            repair_level=RepairLevel.L1_PROMPT_PATCH,
                            frame_index=idx,
                        )


__all__ = [
    "SUPPORTED_DEFECT_SCENARIOS",
    "garble_brand_text",
    "shift_color_high_delta_e",
    "MockProvider",
]
