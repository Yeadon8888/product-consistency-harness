"""Comprehensive deterministic offline test suite for Stage 5 Inspector (`inspector/`).

Verifies with REAL ffmpeg/ffprobe, REAL pure-NumPy CIEDE2000 & SSIM,
REAL macOS Vision / Tesseract OCR, and REAL Draft 2020-12 JSON Schema validation.
Zero network calls or paid API spend.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from consistency_harness.inspector import (
    HARD_FAIL_SCORE_CAP,
    MAJOR_DEFECT_SCORE_CAP,
    ConsistencyInspector,
    VLMAuditRequestPayload,
    build_contact_sheet,
    build_vlm_rubric_prompt,
    ciede2000,
    compute_consistency_score,
    compute_ssim,
    levenshtein_similarity,
    parse_vlm_response,
    probe_video,
    run_ocr,
    sample_video_frames,
)
from consistency_harness.models import (
    ArtifactType,
    AuditDecision,
    AuditReport,
    DefectCategory,
    OcrEngine,
    ProductBible,
    Severity,
    ShotPlan,
    VlmProviderName,
)
from consistency_harness.schema_utils import validate_json_file, validate_model

# Shared synthetic product colors matching tests/conftest.py
STUDIO_BG_RGB = (245, 246, 248)
PRIMARY_BODY_RGB = (27, 77, 62)       # #1B4D3E emerald green
MAGENTA_SHIFT_RGB = (224, 17, 157)    # #E0119D bright magenta (huge Delta-E00)
WARN_SHIFT_RGB = (33, 94, 74)         # emerald tint shift in warning band (~5.68 Delta-E00)
ACCENT_CAP_RGB = (212, 175, 55)       # #D4AF37 gold
LABEL_BG_RGB = (250, 249, 246)        # #FAF9F6 ivory
INK_DARK_RGB = (17, 24, 39)           # #111827


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_centered(
    draw: ImageDraw.ImageDraw,
    cx: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int] = INK_DARK_RGB,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw // 2, y), text, fill=fill, font=font)


def _render_bottle_frame(
    *,
    brand_text: str = "FLOWFIELD",
    product_text: str = "LUMIERE",
    volume_text: str = "50ml",
    body_rgb: tuple[int, int, int] = PRIMARY_BODY_RGB,
    width_scale: float = 1.0,
    zoom_scale: float = 1.0,
    watermark_text: str | None = None,
    overlay_caption: str | None = None,
    canvas_size: tuple[int, int] = (600, 800),
) -> Image.Image:
    """Render a synthetic product bottle frame with optional controlled defect injection."""
    base = Image.new("RGB", (600, 800), STUDIO_BG_RGB)
    draw = ImageDraw.Draw(base)

    # Cap, neck, body, label matching tests/conftest.py exact canonical geometry
    draw.rounded_rectangle([(245, 115), (355, 195)], radius=10, fill=ACCENT_CAP_RGB)
    draw.rectangle([(230, 195), (370, 212)], fill=(190, 155, 45))
    draw.rounded_rectangle([(170, 212), (430, 685)], radius=24, fill=body_rgb)
    draw.rectangle(
        [(195, 290), (405, 570)],
        fill=LABEL_BG_RGB,
        outline=ACCENT_CAP_RGB,
        width=4,
    )
    _draw_centered(draw, 300, 330, brand_text, _load_font(30))
    draw.line([(230, 382), (370, 382)], fill=ACCENT_CAP_RGB, width=3)
    _draw_centered(draw, 300, 405, product_text, _load_font(26))
    _draw_centered(draw, 300, 495, volume_text, _load_font(22))

    # Optional aspect-ratio horizontal stretch of the bottle silhouette
    if abs(width_scale - 1.0) > 1e-3:
        crop = base.crop((165, 110, 435, 690))
        new_w = min(560, max(60, int(round(crop.width * width_scale))))
        stretched = crop.resize((new_w, crop.height), Image.Resampling.LANCZOS)
        base = Image.new("RGB", (600, 800), STUDIO_BG_RGB)
        base.paste(stretched, ((600 - new_w) // 2, 110))

    # Optional gentle zoom for smooth video motion
    if abs(zoom_scale - 1.0) > 1e-3:
        zw = int(round(600 * zoom_scale))
        zh = int(round(800 * zoom_scale))
        zoomed = base.resize((zw, zh), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", canvas_size, STUDIO_BG_RGB)
        ox = (canvas_size[0] - zw) // 2
        oy = (canvas_size[1] - zh) // 2
        canvas.paste(zoomed, (ox, oy))
        base = canvas
    elif canvas_size != (600, 800):
        base = base.resize(canvas_size, Image.Resampling.LANCZOS)

    draw_final = ImageDraw.Draw(base)
    if watermark_text:
        draw_final.text((28, 28), watermark_text, fill=(30, 30, 30), font=_load_font(32))
    if overlay_caption:
        # Bottom caption band (y > 0.85)
        draw_final.rectangle([(40, 705), (560, 775)], fill=(20, 24, 34))
        _draw_centered(draw_final, 300, 724, overlay_caption, _load_font(28), fill=(255, 255, 255))

    return base


def _encode_frames_to_mp4(frames: list[Image.Image], out_mp4: Path, fps: int = 12) -> Path:
    """Encode a list of Pillow frames into a real H.264 MP4 via ffmpeg."""
    tmp_dir = out_mp4.parent / f"_enc_{out_mp4.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for idx, img in enumerate(frames):
        img.save(tmp_dir / f"f_{idx:04d}.png", format="PNG")

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(tmp_dir / "f_%04d.png"),
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"ffmpeg encode failed: {proc.stderr}"
    return out_mp4


def _assert_schema_valid(report: AuditReport, out_dir: Path) -> None:
    validate_model(report, schema_name="audit_report")
    json_file = out_dir / "audit_report.json"
    assert json_file.is_file()
    validate_json_file("audit_report", json_file)


# ---------------------------------------------------------------------------
# 1. Exact Sharma et al. (2005) CIEDE2000 Reference Pair Verification
# ---------------------------------------------------------------------------

# Published Table 1 test pairs from Sharma, Wu, Dalal (2005),
# "The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary
# Test Data, and Mathematical Observations", Color Res. Appl. 30(1), 21-30.
SHARMA_2005_REFERENCE_PAIRS: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = [
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -1.1848, -84.8006), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -0.9009, -85.5211), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, -1.0000, 2.0000), (50.0000, 0.0000, 0.0000), 2.3669),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
    ((50.0000, 2.5000, 0.0000), (56.0000, -27.0000, -3.0000), 31.9030),
    ((50.0000, 2.5000, 0.0000), (58.0000, 24.0000, 15.0000), 19.4535),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.1736, 0.5854), 1.0000),
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]


@pytest.mark.parametrize("lab1,lab2,expected_de", SHARMA_2005_REFERENCE_PAIRS)
def test_ciede2000_sharma_reference_pairs(
    lab1: tuple[float, float, float],
    lab2: tuple[float, float, float],
    expected_de: float,
) -> None:
    actual = ciede2000(lab1, lab2)
    assert isinstance(actual, float)
    assert actual == pytest.approx(expected_de, abs=1e-4)
    # Exact symmetry & zero-distance identity
    assert ciede2000(lab2, lab1) == pytest.approx(actual, abs=1e-9)
    assert ciede2000(lab1, lab1) == pytest.approx(0.0, abs=1e-9)


def test_ciede2000_vectorized_batch() -> None:
    arr1 = np.array([p[0] for p in SHARMA_2005_REFERENCE_PAIRS], dtype=np.float64)
    arr2 = np.array([p[1] for p in SHARMA_2005_REFERENCE_PAIRS], dtype=np.float64)
    expected = np.array([p[2] for p in SHARMA_2005_REFERENCE_PAIRS], dtype=np.float64)
    actual = ciede2000(arr1, arr2)
    assert isinstance(actual, np.ndarray)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Frame Sampler, Probe, Contact Sheet, SSIM & OCR Unit Tests
# ---------------------------------------------------------------------------


def test_probe_sample_and_contact_sheet(tmp_path: Path) -> None:
    # Build 2.0s video @ 12fps (24 frames) with a 1-frame bright white flash at frame 12 (t=1.0s)
    clean = _render_bottle_frame()
    flash = Image.new("RGB", (600, 800), (255, 255, 255))
    frames = [flash if i == 12 else clean for i in range(24)]
    mp4_path = _encode_frames_to_mp4(frames, tmp_path / "flash_test.mp4", fps=12)

    probe = probe_video(mp4_path)
    assert probe.valid_stream is True
    assert probe.spec_passed is True
    assert probe.width == 600
    assert probe.height == 800
    assert probe.fps == pytest.approx(12.0, abs=0.2)
    assert probe.duration_sec == pytest.approx(2.0, abs=0.2)
    assert probe.codec == "h264"

    sampled = sample_video_frames(
        mp4_path,
        tmp_path / "sampled",
        sample_fps=2.0,
        scene_threshold=0.20,
        max_frames=16,
    )
    assert 5 <= len(sampled) <= 16
    # Sorted strictly non-decreasing timestamps, starting at 0.0 and reaching near end
    timestamps = [f.timestamp_sec for f in sampled]
    assert timestamps == sorted(timestamps)
    assert timestamps[0] == pytest.approx(0.0, abs=0.05)
    assert timestamps[-1] >= 1.8
    # Scene detector must catch the mid-clip flash near t=1.0s
    assert any(f.reason == "scene_change" or abs(f.timestamp_sec - 1.0) <= 0.1 for f in sampled)

    sheet_path = build_contact_sheet(sampled, tmp_path / "contact_sheet.jpg", cols=4)
    assert sheet_path.is_file()
    with Image.open(sheet_path) as cs:
        assert cs.width > 600 and cs.height > 300
        # Verify top banner + tile header bar sit strictly above image tiles (dark slate header)
        banner_px = cs.getpixel((10, 10))
        assert max(banner_px) < 60
    assert all(f.contact_sheet_cell == i for i, f in enumerate(sampled))


def test_probe_corrupted_video(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not a valid mp4 stream")
    probe = probe_video(bad)
    assert probe.valid_stream is False
    assert probe.spec_passed is False
    assert len(probe.issues) >= 1


def test_ssim_and_levenshtein_math() -> None:
    clean = _render_bottle_frame()
    dark = Image.new("RGB", (600, 800), (10, 10, 10))
    white = Image.new("RGB", (600, 800), (255, 255, 255))
    assert compute_ssim(clean, clean) == pytest.approx(1.0, abs=1e-6)
    assert compute_ssim(clean, dark) < 0.25
    assert compute_ssim(clean, white) < 0.85

    assert levenshtein_similarity("FLOWFIELD", "FLOWFIELD") == 1.0
    assert levenshtein_similarity("FLOWFIELD", "FL0WFI3LD") == pytest.approx(7 / 9, abs=1e-4)
    assert levenshtein_similarity("FLOWFIELD", "flowfield", case_sensitive=True) == 0.0
    assert levenshtein_similarity("FLOWFIELD", "flowfield", case_sensitive=False) == 1.0


def test_ocr_macos_vision_and_tesseract_fallback(tmp_path: Path) -> None:
    img_path = tmp_path / "clean_front.png"
    _render_bottle_frame().save(img_path, format="PNG")

    eng_v, dets_v = run_ocr(img_path, prefer_engine="macos_vision")
    assert eng_v in (OcrEngine.MACOS_VISION, OcrEngine.TESSERACT)
    texts_v = " ".join(d.text for d in dets_v)
    assert "FLOWFIELD" in texts_v
    assert "LUMIERE" in texts_v
    for d in dets_v:
        assert d.bbox_norm is not None
        x1, y1, x2, y2 = d.bbox_norm
        assert 0.0 <= x1 <= x2 <= 1.0
        assert 0.0 <= y1 <= y2 <= 1.0

    eng_t, dets_t = run_ocr(img_path, prefer_engine="tesseract")
    assert eng_t == OcrEngine.TESSERACT
    assert any("FLOWFIELD" in d.text for d in dets_t)


# ---------------------------------------------------------------------------
# 3. End-to-End ConsistencyInspector Scenarios (Clean + Every Defect Mode)
# ---------------------------------------------------------------------------


def test_inspector_clean_keyframe_and_video_pass_99(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    shot = sample_shot_plan.shots[0]
    inspector = ConsistencyInspector()

    # 3A. Clean Keyframe -> PASS >= 99.0
    kf_path = tmp_path / "clean_kf.png"
    _render_bottle_frame().save(kf_path, format="PNG")
    kf_out = tmp_path / "audit_clean_kf"
    kf_report = inspector.inspect_keyframe(sample_product_bible, shot, kf_path, kf_out)
    _assert_schema_valid(kf_report, kf_out)

    assert kf_report.passed is True
    assert kf_report.decision == AuditDecision.PASS
    assert kf_report.composite_score >= 99.0
    assert kf_report.hard_fail_triggered is False
    assert kf_report.defect_counts.critical == 0
    assert kf_report.defect_counts.major == 0
    assert kf_report.artifact_type == ArtifactType.KEYFRAME

    # 3B. Clean Video MP4 (smooth subtle 2% micro-push zoom, 24 frames @ 12fps = 2.0s) -> PASS >= 99.0
    vid_frames = [
        _render_bottle_frame(zoom_scale=1.0 + 0.02 * (i / 23.0)) for i in range(24)
    ]
    vid_path = _encode_frames_to_mp4(vid_frames, tmp_path / "clean_clip.mp4", fps=12)
    vid_out = tmp_path / "audit_clean_vid"
    vid_report = inspector.inspect_video(sample_product_bible, shot, vid_path, vid_out)
    _assert_schema_valid(vid_report, vid_out)

    assert vid_report.passed is True
    assert vid_report.decision == AuditDecision.PASS
    assert vid_report.composite_score >= 99.0
    assert vid_report.hard_fail_triggered is False
    assert vid_report.defect_counts.critical == 0
    assert vid_report.defect_counts.major == 0
    assert vid_report.contact_sheet_path is not None
    assert Path(vid_report.contact_sheet_path).is_file()
    assert len(vid_report.sampled_frames) >= 5

    # 3C. Assembled final video audit mode
    asm_out = tmp_path / "audit_assembled"
    asm_report = inspector.inspect_assembled_video(sample_product_bible, vid_path, asm_out)
    _assert_schema_valid(asm_report, asm_out)
    assert asm_report.artifact_type == ArtifactType.ASSEMBLED_VIDEO
    assert asm_report.shot_id is None
    assert asm_report.candidate_id == "assembled_final"
    assert asm_report.passed is True
    assert asm_report.composite_score >= 99.0


def test_inspector_garbled_logo_hard_fail(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    shot = sample_shot_plan.shots[0]
    inspector = ConsistencyInspector()

    # Render garbled brand text "FL0WFI3LD" into a real MP4 clip
    garbled_img = _render_bottle_frame(brand_text="FL0WFI3LD")
    vid_path = _encode_frames_to_mp4([garbled_img] * 18, tmp_path / "garbled_logo.mp4", fps=12)

    out_dir = tmp_path / "audit_garbled"
    report = inspector.inspect_video(sample_product_bible, shot, vid_path, out_dir)
    _assert_schema_valid(report, out_dir)

    assert report.passed is False
    assert report.decision == AuditDecision.FAIL_HARD_GATE
    assert report.hard_fail_triggered is True
    assert report.composite_score <= HARD_FAIL_SCORE_CAP
    cats = {d.category for d in report.defects if d.severity == Severity.CRITICAL}
    assert cats & {DefectCategory.LOGO_GARBLE, DefectCategory.BRAND_TEXT_CORRUPTION}


def test_inspector_forbidden_watermark_hard_fail(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    shot = sample_shot_plan.shots[0]
    inspector = ConsistencyInspector()

    wm_img = _render_bottle_frame(watermark_text="SORA AI")
    vid_path = _encode_frames_to_mp4([wm_img] * 18, tmp_path / "watermark_sora.mp4", fps=12)

    out_dir = tmp_path / "audit_watermark"
    report = inspector.inspect_video(sample_product_bible, shot, vid_path, out_dir)
    _assert_schema_valid(report, out_dir)

    assert report.passed is False
    assert report.decision == AuditDecision.FAIL_HARD_GATE
    assert report.hard_fail_triggered is True
    assert report.composite_score <= HARD_FAIL_SCORE_CAP
    assert any(
        d.category == DefectCategory.FORBIDDEN_TEXT and d.severity == Severity.CRITICAL
        for d in report.defects
    )
    assert len(report.deterministic_metrics.ocr_results.forbidden_hits) >= 1


def test_inspector_hallucinated_overlay_caption_hard_fail(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    shot = sample_shot_plan.shots[0]
    inspector = ConsistencyInspector()

    caption_img = _render_bottle_frame(overlay_caption="LIMITED TIME OFFER")
    kf_path = tmp_path / "overlay_kf.png"
    caption_img.save(kf_path, format="PNG")

    out_dir = tmp_path / "audit_overlay"
    report = inspector.inspect_keyframe(sample_product_bible, shot, kf_path, out_dir)
    _assert_schema_valid(report, out_dir)

    assert report.passed is False
    assert report.hard_fail_triggered is True
    assert report.composite_score <= HARD_FAIL_SCORE_CAP
    assert any(
        d.category == DefectCategory.HALLUCINATED_OVERLAY_TEXT
        and d.severity == Severity.CRITICAL
        for d in report.defects
    )


def test_inspector_color_shift_critical_and_warning_band(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    shot = sample_shot_plan.shots[0]
    inspector = ConsistencyInspector()

    # Critical shift: emerald green (#1B4D3E) -> bright magenta (#E0119D)
    magenta_img = _render_bottle_frame(body_rgb=MAGENTA_SHIFT_RGB)
    vid_path = _encode_frames_to_mp4([magenta_img] * 18, tmp_path / "color_shift.mp4", fps=12)

    out_dir = tmp_path / "audit_color_shift"
    report = inspector.inspect_video(sample_product_bible, shot, vid_path, out_dir)
    _assert_schema_valid(report, out_dir)

    assert report.passed is False
    assert report.decision == AuditDecision.FAIL_HARD_GATE
    assert report.hard_fail_triggered is True
    assert report.composite_score <= HARD_FAIL_SCORE_CAP
    assert report.deterministic_metrics.color_metrics.max_delta_e_00 > 20.0
    assert any(
        d.category == DefectCategory.COLOR_SHIFT and d.severity == Severity.CRITICAL
        for d in report.defects
    )

    # Warning-band shift: subtle tint inside [0.75 * max_dE, max_dE] -> major defect capped <= 96.5
    warn_img = _render_bottle_frame(body_rgb=WARN_SHIFT_RGB)
    warn_kf = tmp_path / "color_warn_kf.png"
    warn_img.save(warn_kf, format="PNG")
    warn_out = tmp_path / "audit_color_warn"
    warn_report = inspector.inspect_keyframe(sample_product_bible, shot, warn_kf, warn_out)
    _assert_schema_valid(warn_report, warn_out)

    assert warn_report.passed is False
    assert warn_report.composite_score <= MAJOR_DEFECT_SCORE_CAP
    assert any(
        d.category == DefectCategory.COLOR_SHIFT and d.severity == Severity.MAJOR
        for d in warn_report.defects
    )


def test_inspector_aspect_ratio_stretch_hard_fail(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    shot = sample_shot_plan.shots[0]
    inspector = ConsistencyInspector()

    # 2x horizontally stretched bottle silhouette
    stretched_img = _render_bottle_frame(width_scale=2.0)
    vid_path = _encode_frames_to_mp4([stretched_img] * 18, tmp_path / "aspect_stretch.mp4", fps=12)

    out_dir = tmp_path / "audit_aspect"
    report = inspector.inspect_video(sample_product_bible, shot, vid_path, out_dir)
    _assert_schema_valid(report, out_dir)

    assert report.passed is False
    assert report.hard_fail_triggered is True
    assert report.composite_score <= HARD_FAIL_SCORE_CAP
    assert report.deterministic_metrics.geometry_metrics.max_aspect_error_pct > 50.0
    geom_cats = {d.category for d in report.defects if d.severity == Severity.CRITICAL}
    assert geom_cats & {DefectCategory.ASPECT_DISTORTION, DefectCategory.SHAPE_MUTATION}


def test_inspector_shape_mutation_silhouette_iou_failure(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    """Mutated silhouette contour with similar bbox aspect ratio flags SHAPE_MUTATION."""
    shot = sample_shot_plan.shots[0]
    inspector = ConsistencyInspector()

    # Keep exact overall bounding box (x=170..430, y=115..685 -> aspect ~0.456)
    # but carve away most of the middle into an hourglass/X mutation so silhouette IoU & solidity plummet!
    mutated = Image.new("RGB", (600, 800), STUDIO_BG_RGB)
    draw = ImageDraw.Draw(mutated)
    # Thin diagonal cross / hourglass within exact canonical bbox
    draw.polygon([(170, 115), (430, 115), (320, 400), (430, 685), (170, 685), (280, 400)], fill=PRIMARY_BODY_RGB)
    draw.rectangle([(245, 115), (355, 195)], fill=ACCENT_CAP_RGB)
    # Keep label readable so geometry/shape mutation is isolated
    draw.rectangle([(205, 320), (395, 520)], fill=LABEL_BG_RGB, outline=ACCENT_CAP_RGB, width=3)
    _draw_centered(draw, 300, 345, "FLOWFIELD", _load_font(28))
    _draw_centered(draw, 300, 400, "LUMIERE", _load_font(24))
    _draw_centered(draw, 300, 460, "50ml", _load_font(20))

    kf_path = tmp_path / "mutated_shape_kf.png"
    mutated.save(kf_path, format="PNG")
    out_dir = tmp_path / "audit_shape_mutation"
    report = inspector.inspect_keyframe(sample_product_bible, shot, kf_path, out_dir)
    _assert_schema_valid(report, out_dir)

    assert report.passed is False
    assert report.deterministic_metrics.geometry_metrics.silhouette_iou is not None
    assert report.deterministic_metrics.geometry_metrics.silhouette_iou < 0.90
    assert any(d.category == DefectCategory.SHAPE_MUTATION for d in report.defects)


def test_inspector_temporal_flicker_flash_frame(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    shot = sample_shot_plan.shots[0]
    inspector = ConsistencyInspector()

    clean = _render_bottle_frame()
    flash = Image.new("RGB", (600, 800), (255, 255, 255))
    # 24 frames @ 12fps (2.0s) with harsh bright flash mid-clip at frames 11-12
    frames = [flash if i in (11, 12) else clean for i in range(24)]
    vid_path = _encode_frames_to_mp4(frames, tmp_path / "flicker_clip.mp4", fps=12)

    out_dir = tmp_path / "audit_flicker"
    report = inspector.inspect_video(sample_product_bible, shot, vid_path, out_dir)
    _assert_schema_valid(report, out_dir)

    assert report.passed is False
    assert len(report.deterministic_metrics.temporal_metrics.flicker_spikes_sec) >= 1
    assert any(d.category == DefectCategory.TEMPORAL_FLICKER for d in report.defects)


# ---------------------------------------------------------------------------
# 4. VLM Auditor Rubric, Parser & Deterministic-First Anti-Override Tests
# ---------------------------------------------------------------------------


def test_vlm_rubric_prompt_and_fenced_json_parser(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
) -> None:
    shot = sample_shot_plan.shots[0]
    sys_p, user_p = build_vlm_rubric_prompt(sample_product_bible, shot)
    assert "buyer eyes" in sys_p.lower()
    assert "structural_features" in user_p.lower() or "STRUCTURAL FEATURES" in user_p
    assert "ZONE OWNERSHIP" in user_p
    assert "COLOR PALETTE" in user_p
    assert "MUST-PRESERVE" in user_p
    assert "PROHIBITED DRIFTS" in user_p
    assert "FLOWFIELD" in user_p

    # Parse markdown-fenced JSON surrounded by chatter
    fenced = """Here is the strict audit verdict:
```json
{
  "summary": "Back barcode bled onto front view.",
  "dimension_scores": {
    "brand_logo_text": 100.0,
    "geometry_silhouette": 99.5,
    "color_material": 99.5,
    "detail_zone_ownership": 55.0,
    "temporal_stability": 100.0
  },
  "defects": [
    {
      "category": "ZONE_VIOLATION",
      "severity": "critical",
      "hard_fail": true,
      "timestamp_sec": 0.5,
      "frame_index": 0,
      "bbox_norm": [0.3, 0.5, 0.4, 0.2],
      "expected": "Front label must not contain back barcode",
      "observed": "Barcode lines visible on front label",
      "root_cause_hypothesis": "Front/back conditioning bleed",
      "recommended_repair_level": "L1_PROMPT_PATCH",
      "confidence": 0.94
    }
  ]
}
```
Done."""
    parsed = parse_vlm_response(fenced, bible=sample_product_bible)
    assert parsed.dimension_scores["detail_zone_ownership"] == 55.0
    assert len(parsed.defects) == 1
    assert parsed.defects[0].category == DefectCategory.ZONE_VIOLATION
    assert parsed.defects[0].severity == Severity.CRITICAL
    assert parsed.defects[0].hard_fail is True


def test_optimistic_vlm_cannot_override_deterministic_failure(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    shot = sample_shot_plan.shots[0]
    inspector = ConsistencyInspector()

    # Garbled logo keyframe
    garbled_kf = tmp_path / "garbled_for_vlm.png"
    _render_bottle_frame(brand_text="FL0WFI3LD").save(garbled_kf, format="PNG")

    # Duck-typed VLM object falsely claiming 100% perfection!
    @dataclass
    class _OptimisticVlm:
        provider_name: str = "mock"
        default_model: str = "mock-optimistic-v1"
        called: bool = False

        def audit_visual(self, request: VLMAuditRequestPayload) -> str:
            self.called = True
            assert "FLOWFIELD" in request.prompt
            assert len(request.reference_image_paths) >= 1
            return json.dumps(
                {
                    "summary": "Looks great to me!",
                    "dimension_scores": {
                        "brand_logo_text": 100.0,
                        "geometry_silhouette": 100.0,
                        "color_material": 100.0,
                        "detail_zone_ownership": 100.0,
                        "temporal_stability": 100.0,
                    },
                    "defects": [],
                }
            )

    vlm = _OptimisticVlm()
    out_dir = tmp_path / "audit_vlm_guard"
    report = inspector.inspect_keyframe(
        sample_product_bible, shot, garbled_kf, out_dir, vlm_provider=vlm
    )
    _assert_schema_valid(report, out_dir)

    assert vlm.called is True
    assert report.vlm_audit is not None
    assert report.vlm_audit.provider == VlmProviderName.MOCK
    # Deterministic LOGO_GARBLE MUST NOT be overwritten by optimistic VLM!
    assert report.passed is False
    assert report.hard_fail_triggered is True
    assert report.composite_score <= HARD_FAIL_SCORE_CAP
    assert report.dimension_scores.brand_logo_text.score < 85.0
    assert any(
        d.category in (DefectCategory.LOGO_GARBLE, DefectCategory.BRAND_TEXT_CORRUPTION)
        for d in report.defects
    )


def test_callable_vlm_semantic_zone_violation_triggers_veto(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    shot = sample_shot_plan.shots[0]
    inspector = ConsistencyInspector()

    clean_kf = tmp_path / "clean_for_semantic_vlm.png"
    _render_bottle_frame().save(clean_kf, format="PNG")

    # Callable VLM detecting a front/back inversion semantic defect
    def _semantic_vlm(req: VLMAuditRequestPayload) -> dict[str, Any]:
        assert req.artifact_type == ArtifactType.KEYFRAME
        return {
            "provider": "mock",
            "model": "mock-semantic-v1",
            "summary": "Detected unexpected back hardware on front face.",
            "dimension_scores": {"detail_zone_ownership": 60.0},
            "defects": [
                {
                    "category": "FRONT_BACK_INVERSION",
                    "severity": "critical",
                    "hard_fail": True,
                    "frame_index": 0,
                    "timestamp_sec": 0.0,
                    "bbox_norm": [0.25, 0.35, 0.5, 0.3],
                    "expected": "Front view without back ingredients panel",
                    "observed": "Back panel elements appeared on front view",
                    "root_cause_hypothesis": "Insufficient front_only zone lock",
                    "recommended_repair_level": "L1_PROMPT_PATCH",
                    "confidence": 0.93,
                }
            ],
        }

    out_dir = tmp_path / "audit_vlm_semantic"
    report = inspector.inspect_keyframe(
        sample_product_bible, shot, clean_kf, out_dir, vlm_provider=_semantic_vlm
    )
    _assert_schema_valid(report, out_dir)

    assert report.passed is False
    assert report.hard_fail_triggered is True
    assert report.composite_score <= HARD_FAIL_SCORE_CAP
    assert any(d.category == DefectCategory.FRONT_BACK_INVERSION for d in report.defects)


def test_weighted_scoring_formula_and_veto_caps() -> None:
    # Verify exact weights: 0.25 + 0.25 + 0.20 + 0.15 + 0.15 = 1.00
    comp = compute_consistency_score(
        {
            "brand_logo_text": 100.0,
            "geometry_silhouette": 98.0,
            "color_material": 99.0,
            "detail_zone_ownership": 100.0,
            "temporal_stability": 100.0,
        },
        defects=[],
        target_score=99.0,
    )
    expected_raw = 0.25 * 100.0 + 0.25 * 98.0 + 0.20 * 99.0 + 0.15 * 100.0 + 0.15 * 100.0
    assert comp.raw_weighted_score == pytest.approx(expected_raw, abs=1e-3)
    assert comp.composite_score == pytest.approx(expected_raw, abs=1e-3)
    assert comp.passed is True  # 99.3 >= 99.0


def test_inspector_corrupt_video_returns_schema_valid_error_report(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    bad_mp4 = tmp_path / "broken.mp4"
    bad_mp4.write_bytes(b"corrupt data")
    inspector = ConsistencyInspector()

    out_dir = tmp_path / "audit_broken"
    report = inspector.inspect_video(sample_product_bible, sample_shot_plan.shots[0], bad_mp4, out_dir)
    _assert_schema_valid(report, out_dir)

    assert report.passed is False
    assert report.decision == AuditDecision.ERROR
    assert report.hard_fail_triggered is True
    assert report.composite_score == 0.0
    assert any(d.category == DefectCategory.TECHNICAL_SPEC_VIOLATION for d in report.defects)
