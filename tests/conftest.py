"""Shared synthetic product assets, scripts, and model fixtures for all Harness tests.

Reusable by Builder A (core/bible/planner), Builder B (providers), Builder C
(inspector), Builder D (controller/e2e), and Builder E (reporting/cli/web).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFont

from consistency_harness.bible.extractor import extract_product_bible
from consistency_harness.models import (
    ArtifactType,
    AuditDecision,
    AuditReport,
    BudgetState,
    CandidateRecord,
    ColorMetrics,
    DefectCounts,
    DeterministicMetrics,
    DimensionScore,
    DimensionScores,
    GeometryMetrics,
    IterationConfig,
    IterationState,
    OcrEngine,
    OcrExpectedMatch,
    OcrMetrics,
    PartDeltaE,
    ProductBible,
    ProviderName,
    RunStatus,
    SampledFrameRecord,
    ShotIterationState,
    ShotPlan,
    ShotStatus,
    TechSpecMetrics,
    TemporalMetrics,
    VlmAuditSummary,
    VlmProviderName,
    utc_now,
)
from consistency_harness.planner.shot_planner import plan_shots

BRAND_NAME = "FLOWFIELD"
PRODUCT_NAME = "LUMIERE"
PRIMARY_BODY_HEX = "#1B4D3E"
ACCENT_CAP_HEX = "#D4AF37"
LABEL_BG_HEX = "#FAF9F6"
STUDIO_BG_RGB = (245, 246, 248)
PRIMARY_BODY_RGB = (27, 77, 62)
ACCENT_CAP_RGB = (212, 175, 55)
LABEL_BG_RGB = (250, 249, 246)
INK_DARK_RGB = (17, 24, 39)


def _load_test_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    center_x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int] = INK_DARK_RGB,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((center_x - tw // 2, y), text, fill=fill, font=font)


def render_synthetic_product_assets(target_dir: Path) -> dict[str, Path]:
    """Render deterministic high-contrast synthetic product PNGs on a clean studio backdrop.

    Produces:
    - `front.png`: Emerald green bottle (#1B4D3E) + gold cap (#D4AF37) + crisp ivory label
      reading "FLOWFIELD", "LUMIERE", "50ml".
    - `back.png`: Matching bottle silhouette with distinct back label ("INGREDIENTS",
      "BATCH 2026") and barcode bars.
    - `logo_closeup.png`: High-resolution macro crop of the "FLOWFIELD" / "LUMIERE" label.
    - `side_left.png`: Narrower side profile with no front label text.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. front.png (600x800)
    front = Image.new("RGB", (600, 800), STUDIO_BG_RGB)
    draw = ImageDraw.Draw(front)
    # Metallic gold cap
    draw.rounded_rectangle([(245, 115), (355, 195)], radius=10, fill=ACCENT_CAP_RGB)
    # Neck ring
    draw.rectangle([(230, 195), (370, 212)], fill=(190, 155, 45))
    # Matte emerald bottle body
    draw.rounded_rectangle([(170, 212), (430, 685)], radius=24, fill=PRIMARY_BODY_RGB)
    # Ivory front label panel (interior light region tests floodfill mask robustness!)
    draw.rectangle(
        [(195, 290), (405, 570)],
        fill=LABEL_BG_RGB,
        outline=ACCENT_CAP_RGB,
        width=4,
    )
    _draw_centered_text(draw, 300, 330, BRAND_NAME, _load_test_font(30))
    draw.line([(230, 382), (370, 382)], fill=ACCENT_CAP_RGB, width=3)
    _draw_centered_text(draw, 300, 405, PRODUCT_NAME, _load_test_font(26))
    _draw_centered_text(draw, 300, 495, "50ml", _load_test_font(22))
    front_path = target_dir / "front.png"
    front.save(front_path, format="PNG")
    paths["front"] = front_path

    # 2. back.png (600x800)
    back = Image.new("RGB", (600, 800), STUDIO_BG_RGB)
    draw = ImageDraw.Draw(back)
    draw.rounded_rectangle([(245, 115), (355, 195)], radius=10, fill=ACCENT_CAP_RGB)
    draw.rectangle([(230, 195), (370, 212)], fill=(190, 155, 45))
    draw.rounded_rectangle([(170, 212), (430, 685)], radius=24, fill=PRIMARY_BODY_RGB)
    draw.rectangle(
        [(205, 290), (395, 585)],
        fill=LABEL_BG_RGB,
        outline=ACCENT_CAP_RGB,
        width=3,
    )
    _draw_centered_text(draw, 300, 315, "INGREDIENTS", _load_test_font(22))
    _draw_centered_text(draw, 300, 360, "AQUA GLYCERIN", _load_test_font(16))
    _draw_centered_text(draw, 300, 395, "BATCH 2026", _load_test_font(18))
    # Distinct barcode pattern on back only
    bx = 232
    widths = [4, 2, 6, 2, 4, 4, 2, 6, 2, 4, 6, 2, 4, 2, 4, 6, 2, 4]
    for i, w in enumerate(widths):
        if i % 2 == 0:
            draw.rectangle([(bx, 470), (bx + w, 550)], fill=INK_DARK_RGB)
        bx += w + 3
    back_path = target_dir / "back.png"
    back.save(back_path, format="PNG")
    paths["back"] = back_path

    # 3. logo_closeup.png (600x400)
    logo = Image.new("RGB", (600, 400), PRIMARY_BODY_RGB)
    draw = ImageDraw.Draw(logo)
    draw.rectangle(
        [(40, 40), (560, 360)],
        fill=LABEL_BG_RGB,
        outline=ACCENT_CAP_RGB,
        width=6,
    )
    _draw_centered_text(draw, 300, 105, BRAND_NAME, _load_test_font(62))
    draw.line([(120, 195), (480, 195)], fill=ACCENT_CAP_RGB, width=4)
    _draw_centered_text(draw, 300, 225, PRODUCT_NAME, _load_test_font(44))
    logo_path = target_dir / "logo_closeup.png"
    logo.save(logo_path, format="PNG")
    paths["logo_closeup"] = logo_path

    # 4. side_left.png (600x800)
    side = Image.new("RGB", (600, 800), STUDIO_BG_RGB)
    draw = ImageDraw.Draw(side)
    draw.rounded_rectangle([(265, 115), (335, 195)], radius=8, fill=ACCENT_CAP_RGB)
    draw.rectangle([(258, 195), (342, 212)], fill=(190, 155, 45))
    draw.rounded_rectangle([(235, 212), (365, 685)], radius=20, fill=PRIMARY_BODY_RGB)
    # Subtle vertical specular edge strip (no text on side!)
    draw.rectangle([(255, 240), (268, 660)], fill=(42, 104, 86))
    side_path = target_dir / "side_left.png"
    side.save(side_path, format="PNG")
    paths["side_left"] = side_path

    return paths


@pytest.fixture
def synthetic_product_assets_dir(tmp_path: Path) -> Path:
    """Temporary directory populated with crisp synthetic product reference PNGs."""
    assets_dir = tmp_path / "product_assets"
    render_synthetic_product_assets(assets_dir)
    return assets_dir


@pytest.fixture
def sample_script_zh() -> str:
    """Multi-tier Chinese product video script including a long beat for 3-6s slicing."""
    return """# FLOWFIELD LUMIERE 精华瓶短视频脚本

镜头1：品牌定格与Logo特写（4秒）
画面：桌面静物正面展示 FLOWFIELD LUMIERE 祖母绿精华瓶，微距镜头缓缓微推聚焦瓶身 Logo 与烫金字标。
口播：全新 FLOWFIELD LUMIERE 精华，一眼高级质感。
字幕：FLOWFIELD 质感焕新

镜头2：单手轻拿与环绕展示（5秒）
画面：柔和自然光下单手拿起精华瓶，镜头缓慢环绕45度展示瓶身侧面轮廓与背面成分表。
口播：立体哑光玻璃瓶身，细节经得起放大看。
字幕：360度精致工艺

镜头3：360度旋转与手持实测演示（10秒）
画面：博主手持精华瓶做180度旋转展示并双手开盖试用涂抹手背，UGC真实质感。
口播：一抹吸收，每天早晚一步到位。
字幕：真实上手实测
"""


@pytest.fixture
def sample_script_en() -> str:
    """Multi-tier English Markdown product video script."""
    return """## Shot 1: Hero Packshot Logo Close-up (4s)
Visual: Studio tabletop hero packshot of the FLOWFIELD LUMIERE bottle, crisp micro push into the front brand typography and gold cap.
VO: Meet FLOWFIELD LUMIERE, crafted with precision.
Subtitle: FLOWFIELD LUMIERE

## Shot 2: Controlled Orbit and Gentle Hand Hold (5s)
Visual: Single hand gently lifts the bottle on a marble plinth while the camera executes a slow pan and controlled orbit showing the side profile.
VO: Silky matte finish that catches every highlight.

## Shot 3: Handheld Active Demo and 180 Rotation (4s)
Visual: Handheld UGC demo with two hands rotating the bottle 180 degrees to show front and back packaging before applying serum.
VO: Effortless daily glow in seconds.
"""


@pytest.fixture
def sample_script_json() -> dict[str, Any]:
    """Structured JSON product script fixture."""
    return {
        "shots": [
            {
                "title": "Hero Studio Reveal",
                "visual": "Static tabletop studio hero packshot showcasing front logo wordmark",
                "voiceover": "Discover pure botanical clarity.",
                "subtitle": "FLOWFIELD LUMIERE",
                "duration_sec": 4.0,
            },
            {
                "title": "Unboxing Pour Detail",
                "visual": "Gentle unboxing and single-hand hold near glistening water drops",
                "voiceover": "Hydration locked inside.",
                "duration_sec": 5.0,
            },
        ]
    }


@pytest.fixture
def sample_product_bible(synthetic_product_assets_dir: Path, tmp_path: Path) -> ProductBible:
    """Extracted and schema-validated ProductBible fixture with canonical pack artifacts."""
    out_dir = tmp_path / "bible_out"
    return extract_product_bible(
        synthetic_product_assets_dir,
        product_name=PRODUCT_NAME,
        brand_name=BRAND_NAME,
        category="skincare_bottle",
        output_dir=out_dir,
        must_preserve_texts=[BRAND_NAME, PRODUCT_NAME],
    )


@pytest.fixture
def sample_shot_plan(sample_product_bible: ProductBible, sample_script_zh: str) -> ShotPlan:
    """Schema-validated ShotPlan fixture configured with `provider_override='mock'`."""
    return plan_shots(
        sample_product_bible,
        sample_script_zh,
        provider_override=ProviderName.MOCK,
        budget_cap_cny=30.0,
    )


@pytest.fixture
def sample_audit_report(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> AuditReport:
    """Schema-validated passing AuditReport fixture for downstream tests."""
    shot = sample_shot_plan.shots[0]
    first_txt = sample_product_bible.invariants.must_preserve_text[0]
    first_clr = sample_product_bible.invariants.color_palette[0]
    frame_file = tmp_path / "frame_000.png"
    frame_file.write_bytes(b"placeholder")

    return AuditReport(
        audit_id="audit_sample_001",
        run_id="run_sample_001",
        product_id=sample_product_bible.product_id,
        shot_id=shot.shot_id,
        candidate_id=f"{shot.shot_id}_v1",
        artifact_type=ArtifactType.VIDEO_SHOT,
        artifact_path=str(tmp_path / f"{shot.shot_id}_v1.mp4"),
        contact_sheet_path=str(tmp_path / "contact_sheet.jpg"),
        audited_at=utc_now(),
        target_score=99.0,
        passed=True,
        decision=AuditDecision.PASS,
        composite_score=99.6,
        raw_weighted_score=99.6,
        hard_fail_triggered=False,
        hard_fail_reasons=[],
        dimension_scores=DimensionScores(
            brand_logo_text=DimensionScore(
                score=100.0, weight=0.25, weighted_contribution=25.0, notes="Exact OCR match."
            ),
            geometry_silhouette=DimensionScore(
                score=99.5, weight=0.25, weighted_contribution=24.875, notes="Aspect error <1%."
            ),
            color_material=DimensionScore(
                score=99.5, weight=0.20, weighted_contribution=19.9, notes="Delta-E00 < 1.2."
            ),
            detail_zone_ownership=DimensionScore(
                score=99.5, weight=0.15, weighted_contribution=14.925, notes="Zones isolated."
            ),
            temporal_stability=DimensionScore(
                score=99.33, weight=0.15, weighted_contribution=14.9, notes="Mean SSIM 0.992."
            ),
        ),
        deterministic_metrics=DeterministicMetrics(
            tech_spec=TechSpecMetrics(
                width=768,
                height=1344,
                duration_sec=shot.duration_sec,
                fps=24.0,
                codec="h264",
                has_audio=False,
                spec_passed=True,
                issues=[],
            ),
            ocr_results=OcrMetrics(
                engine=OcrEngine.MOCK_OCR,
                frames_scanned=8,
                expected_matches=[
                    OcrExpectedMatch(
                        text_id=first_txt.text_id,
                        expected_text=first_txt.exact_text,
                        best_observed_text=first_txt.exact_text,
                        similarity=1.0,
                        matched=True,
                        worst_frame_index=0,
                    )
                ],
                forbidden_hits=[],
                hallucinated_overlay_hits=[],
                ocr_score=100.0,
            ),
            color_metrics=ColorMetrics(
                per_part_delta_e=[
                    PartDeltaE(
                        color_id=first_clr.color_id,
                        part_name=first_clr.part_name,
                        expected_hex=first_clr.hex,
                        observed_hex=first_clr.hex,
                        delta_e_00=0.4,
                        max_allowed=first_clr.max_delta_e_00,
                        passed=True,
                    )
                ],
                max_delta_e_00=0.4,
                mean_delta_e_00=0.4,
                color_passed=True,
            ),
            geometry_metrics=GeometryMetrics(
                measured_aspect_ratios=[0.456],
                max_aspect_error_pct=0.5,
                silhouette_iou=0.98,
                geometry_passed=True,
            ),
            temporal_metrics=TemporalMetrics(
                frames_analyzed=8,
                min_adjacent_ssim=0.985,
                mean_adjacent_ssim=0.992,
                flicker_spikes_sec=[],
                temporal_passed=True,
            ),
        ),
        vlm_audit=VlmAuditSummary(
            provider=VlmProviderName.MOCK,
            model="mock-vlm-v1",
            rubric_version="1.0",
            frames_inspected=8,
            summary="Zero product consistency defects detected.",
        ),
        sampled_frames=[
            SampledFrameRecord(
                frame_index=0,
                timestamp_sec=0.0,
                file_path=str(frame_file),
                contact_sheet_cell=0,
                ocr_texts=[first_txt.exact_text],
                delta_e_00=0.4,
                ssim_from_prev=None,
                defect_ids=[],
            )
        ],
        defects=[],
        defect_counts=DefectCounts(critical=0, major=0, minor=0, total=0),
        audit_cost_cny=0.0,
        duration_ms=120,
    )


@pytest.fixture
def sample_iteration_state(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    sample_audit_report: AuditReport,
) -> IterationState:
    """Schema-validated IterationState fixture for controller/reporting/web tests."""
    now = utc_now()
    shot_states: list[ShotIterationState] = []
    for idx, shot in enumerate(sample_shot_plan.shots):
        if idx == 0:
            cand = CandidateRecord(
                candidate_id=f"{shot.shot_id}_v1",
                attempt_index=1,
                parent_candidate_id=None,
                strategy=shot.shot_strategy,
                provider=shot.provider,
                model=shot.model,
                start_keyframe_path="/tmp/kf_start.png",
                end_keyframe_path=None,
                video_path=sample_audit_report.artifact_path,
                prompt_snapshot=shot.video_prompt.positive_prompt,
                repair_applied=None,
                audit_id=sample_audit_report.audit_id,
                audit_report_path="/tmp/audit_001.json",
                composite_score=sample_audit_report.composite_score,
                critical_count=0,
                major_count=0,
                minor_count=0,
                passed=True,
                is_regression=False,
                selected_as_best=True,
                cost_cny=0.0,
                created_at=now,
            )
            shot_states.append(
                ShotIterationState(
                    shot_id=shot.shot_id,
                    status=ShotStatus.PASSED,
                    current_attempt=1,
                    max_attempts=5,
                    best_candidate_id=cand.candidate_id,
                    best_score=cand.composite_score,
                    best_critical_count=0,
                    best_major_count=0,
                    keyframe_gate_history=[],
                    candidates=[cand],
                    repair_history=[],
                    escalation_report=None,
                )
            )
        else:
            shot_states.append(
                ShotIterationState(
                    shot_id=shot.shot_id,
                    status=ShotStatus.PENDING,
                    current_attempt=0,
                    max_attempts=5,
                )
            )

    return IterationState(
        run_id="run_sample_001",
        product_id=sample_product_bible.product_id,
        plan_id=sample_shot_plan.plan_id,
        status=RunStatus.RUNNING,
        started_at=now,
        updated_at=now,
        finished_at=None,
        config=IterationConfig(max_total_spend_cny=30.0, allow_live_apis=False),
        budget=BudgetState(
            spent_cny=0.0,
            keyframe_cny=0.0,
            video_cny=0.0,
            audit_cny=0.0,
            remaining_cny=30.0,
        ),
        receipts=[],
        shots=shot_states,
        assembly=None,
    )
