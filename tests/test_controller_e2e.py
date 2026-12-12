"""True offline End-to-End tests for Builder D (Stages 3, 6 & 7):
- Stage 3 Pre-Video Keyframe Gate (`controller/keyframe_gate.py`)
- Stage 6 Defect->Repair L1..L5 Playbook (`controller/repair_playbook.py`)
- Stage 6 Closed-Loop Per-Shot Self-Iteration & Pareto Anti-Regression (`controller/loop.py`)
- Stage 7 FFmpeg Assembly & Post-Overlay (`assembly/composer.py`)
- End-to-End 7-Stage `HarnessPipeline` & `iterate_shot()` (`controller/pipeline.py`)

Uses REAL `extract_product_bible`, REAL `plan_shots`, REAL `MockProvider`,
REAL `LocalCompositeProvider`, REAL `ConsistencyInspector` (`ffmpeg` + macOS Vision OCR +
CIEDE2000 + SSIM + Mock VLM), REAL `ffmpeg` assembly, and strict Draft 2020-12 JSON Schema
validation across every single emitted artifact (¥0 network spend).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from consistency_harness.assembly.composer import ClipSpec, compose_video
from consistency_harness.config import HarnessConfig, LiveApiDisabledError
from consistency_harness.controller.pipeline import HarnessPipeline, RunResult
from consistency_harness.controller.repair_playbook import (
    plan_repair,
    select_next_repair_level,
)
from consistency_harness.inspector.frame_sampler import probe_video
from consistency_harness.inspector.scorer import ConsistencyInspector
from consistency_harness.models import (
    AuditReport,
    Defect,
    DefectCategory,
    DefectSource,
    ProductBible,
    ProviderName,
    RepairLevel,
    RunStatus,
    Severity,
    ShotStatus,
    ShotStrategy,
    ViewRole,
)
from consistency_harness.planner.shot_planner import plan_shots
from consistency_harness.providers.base import VideoGenRequest, VideoGenResult
from consistency_harness.providers.mock import MockProvider
from consistency_harness.providers.registry import ProviderRegistry
from consistency_harness.schema_utils import validate_json_file
from conftest import BRAND_NAME, PRODUCT_NAME


def _validate_all_run_jsons(run_dir: Path, *, expect_final: bool = True) -> dict[str, int]:
    """Validate EVERY emitted JSON document in `run_dir` against Draft 2020-12 JSON Schemas."""
    validate_json_file("product_bible", run_dir / "product_bible.json")
    validate_json_file("shot_plan", run_dir / "shot_plan.json")
    validate_json_file("iteration_state", run_dir / "iteration_state.json")

    shot_audits = sorted((run_dir / "shots").glob("*/*/audit_report.json"))
    for p in shot_audits:
        validate_json_file("audit_report", p)

    kf_audits = sorted((run_dir / "shots").glob("*/*/keyframes/*/audit_report.json"))
    for p in kf_audits:
        validate_json_file("audit_report", p)

    final_audits = 0
    final_audit_path = run_dir / "final" / "audit_report.json"
    if expect_final:
        assert final_audit_path.is_file(), f"Missing {final_audit_path}"
        validate_json_file("audit_report", final_audit_path)
        final_audits = 1

    return {
        "shot_audits": len(shot_audits),
        "keyframe_audits": len(kf_audits),
        "final_audits": final_audits,
    }


FOUR_SHOT_FRONT_SCRIPT = """## Shot 1: Hero Packshot Logo Reveal (3s)
Visual: Studio tabletop hero packshot of the FLOWFIELD LUMIERE bottle on a clean white background, crisp micro push into the front brand wordmark.
Subtitle: FLOWFIELD LUMIERE

## Shot 2: Studio Color Reveal (3s)
Visual: Clean front tabletop hero studio reveal showing emerald finish on matte surface.
Subtitle: Pure Emerald Finish

## Shot 3: Controlled Pan Showcase (3s)
Visual: Single hand gently lifts the front bottle with slow pan movement in neutral studio lighting.

## Shot 4: Handheld Hero Showcase (3s)
Visual: Gentle front studio hero showcase with subtle controlled camera push.
"""

SINGLE_SHOT_HERO_SCRIPT = """## Shot 1: Hero Packshot Logo Close-up (3s)
Visual: Clean white studio tabletop hero packshot focusing on the front FLOWFIELD LUMIERE label.
Subtitle: FLOWFIELD LUMIERE
"""


# ---------------------------------------------------------------------------
# 1. Full 4-Defect Self-Healing Loop E2E (FAIL <= 85.0 -> Repair -> PASS >= 99.0)
# ---------------------------------------------------------------------------


def test_e2e_self_healing_loop_all_four_defects_and_final_assembly(
    synthetic_product_assets_dir: Path,
    tmp_path: Path,
):
    """End-to-end proof of 99% self-healing across logo_garble, color_shift, aspect_stretch,
    and temporal_flicker with real OCR, CIEDE2000, IoU, SSIM, Mock VLM, and FFmpeg assembly.
    """
    run_dir = tmp_path / "run_self_heal_4shots"
    cfg = HarnessConfig.load(project_root=tmp_path, include_fallback_env=False)
    pipeline = HarnessPipeline(config=cfg)

    defect_scenarios = {
        "shot_01": "logo_garble",
        "shot_02": "color_shift",
        "shot_03": "aspect_stretch",
        "shot_04": "temporal_flicker",
    }

    result: RunResult = pipeline.run(
        assets_dir=synthetic_product_assets_dir,
        script_text=FOUR_SHOT_FRONT_SCRIPT,
        run_dir=run_dir,
        product_name=PRODUCT_NAME,
        brand=BRAND_NAME,
        provider="mock",
        target_score=99.0,
        max_iterations=4,
        max_spend_cny=30.0,
        dry_run=False,
        defect_scenarios=defect_scenarios,
        must_preserve_text=[BRAND_NAME, PRODUCT_NAME],
        aspect_ratio="9:16",
    )

    assert result.passed is True
    assert result.status == RunStatus.PASSED.value
    assert result.final_video_path is not None and result.final_video_path.is_file()
    assert result.final_audit_report is not None
    assert result.final_audit_report.passed is True
    assert result.final_audit_report.composite_score >= 99.0
    assert result.final_audit_report.defect_counts.critical == 0
    assert result.final_audit_report.defect_counts.major == 0

    expected_first_levels = {
        "shot_01": RepairLevel.L2_KEYFRAME_REANCHOR,
        "shot_02": RepairLevel.L1_PROMPT_PATCH,
        "shot_03": RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        "shot_04": RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
    }

    assert len(result.iteration_state.shots) == 4
    for shot_state in result.iteration_state.shots:
        sid = shot_state.shot_id
        assert shot_state.status == ShotStatus.PASSED
        assert shot_state.escalation_report is None
        assert len(shot_state.candidates) >= 2, f"{sid} should fail v1 then heal on v2+"

        v1 = shot_state.candidates[0]
        v_win = shot_state.get_candidate(shot_state.best_candidate_id or "")
        assert v_win is not None

        # v1 MUST have failed hard-gate (<= 85.0)
        assert v1.passed is False
        assert v1.composite_score <= 85.0
        assert v1.critical_count >= 1
        assert v1.selected_as_best is False

        # Winner MUST have healed to >= 99.0 with 0 critical & 0 major
        assert v_win.attempt_index >= 2
        assert v_win.passed is True
        assert v_win.composite_score >= 99.0
        assert v_win.critical_count == 0
        assert v_win.major_count == 0
        assert v_win.selected_as_best is True
        assert v_win.repair_applied is not None
        assert v_win.repair_applied.repair_level == expected_first_levels[sid]
        assert v_win.parent_candidate_id == v1.candidate_id

        # Verify keyframe gate caught & healed shot_01/shot_02/shot_03 defects before video
        if sid in ("shot_01", "shot_02", "shot_03"):
            assert len(shot_state.keyframe_gate_history) >= 2
            assert shot_state.keyframe_gate_history[0].passed is False
            assert any(k.passed for k in shot_state.keyframe_gate_history)

        # Verify on-disk artifacts per candidate
        for cand in shot_state.candidates:
            assert cand.video_path and Path(cand.video_path).is_file()
            assert cand.audit_report_path and Path(cand.audit_report_path).is_file()
            cand_dir = Path(cand.audit_report_path).parent
            assert (cand_dir / "contact_sheet.jpg").is_file()
            assert (cand_dir / "frames").is_dir()

    # Verify final assembled MP4 via ffprobe
    probed = probe_video(result.final_video_path)
    assert probed.valid_stream is True
    assert probed.codec == "h264"
    assert probed.duration_sec >= 11.5  # 4 shots x 3s = ~12s
    assert probed.width > 0 and probed.height > 0

    # Validate EVERY emitted JSON file against schemas/*.schema.json
    counts = _validate_all_run_jsons(run_dir, expect_final=True)
    assert counts["shot_audits"] >= 8
    assert counts["keyframe_audits"] >= 4
    assert counts["final_audits"] == 1


# ---------------------------------------------------------------------------
# 2. Anti-Regression & Monotonic Pareto Best-Candidate Selection
# ---------------------------------------------------------------------------


class _RegressingMockProvider(MockProvider):
    """Test helper: v1 has 1 critical defect (color_shift), v2 REGRESSES worse
    (multi_defect = 2 critical defects: logo_garble + color_shift), v3 heals cleanly!
    """

    def __init__(self, *, heal_on_attempt: int = 3) -> None:
        super().__init__(defect_scenario="none")
        self._heal_on_attempt = heal_on_attempt

    def generate_keyframe(self, request):
        # Clean keyframes so video v1 -> v2 (regression) -> v3 (heal) is deterministic
        clean_req = request
        clean_req.defect_scenario = "none"
        return super().generate_keyframe(clean_req)

    def generate_video(self, request: VideoGenRequest) -> VideoGenResult:
        # Attempt 1: 1 critical defect (color_shift)
        # Attempt 2: REGRESSION -> 2 critical defects (multi_defect: logo_garble + color_shift)
        # Attempt 3+: Clean healed render!
        req_copy = VideoGenRequest(**{**request.__dict__})
        req_copy.metadata = dict(request.metadata)
        if request.attempt_number == 1:
            req_copy.defect_scenario = "color_shift"
            req_copy.metadata["force_defect"] = True
        elif request.attempt_number == 2:
            req_copy.defect_scenario = "multi_defect"
            req_copy.metadata["force_defect"] = True
        elif request.attempt_number >= self._heal_on_attempt:
            req_copy.defect_scenario = "none"
            req_copy.metadata["force_defect"] = False
        else:
            req_copy.defect_scenario = "multi_defect"
            req_copy.metadata["force_defect"] = True
        return super().generate_video(req_copy)


def test_anti_regression_pareto_retention_and_strict_escalation(
    synthetic_product_assets_dir: Path,
    tmp_path: Path,
):
    """When v2 scores strictly worse than v1:
    - v2 is marked `is_regression=True` and NOT selected as best
    - v3 branches from Pareto-best `v1` (NOT regressed `v2`) and strictly escalates repair level
    - Also verifies capped `max_iterations=2` retains `v1` as `best_candidate_id`!
    """
    # Case A: v1 (1 critical) -> v2 (2 criticals, REGRESSION) -> v3 (heals >= 99.0)
    run_dir_heal = tmp_path / "run_anti_regress_heal"
    cfg = HarnessConfig.load(project_root=tmp_path, include_fallback_env=False)
    reg_provider = _RegressingMockProvider(heal_on_attempt=3)
    registry = ProviderRegistry(cfg, ledger_path=run_dir_heal / "receipts.json", mock_provider=reg_provider)
    pipeline = HarnessPipeline(config=cfg, registry=registry)

    res = pipeline.run(
        assets_dir=synthetic_product_assets_dir,
        script_text=SINGLE_SHOT_HERO_SCRIPT,
        run_dir=run_dir_heal,
        product_name=PRODUCT_NAME,
        brand=BRAND_NAME,
        provider="mock",
        target_score=99.0,
        max_iterations=4,
    )

    assert res.passed is True
    shot_state = res.iteration_state.shots[0]
    assert len(shot_state.candidates) == 3
    v1, v2, v3 = shot_state.candidates

    assert v1.critical_count == 1
    assert v2.critical_count >= 2
    assert v2.rank_key() < v1.rank_key()
    assert v2.is_regression is True
    assert v2.selected_as_best is False

    # v3 MUST branch from Pareto-best v1, NOT regressed v2, and strictly escalate repair level!
    assert v3.parent_candidate_id == v1.candidate_id
    assert v3.repair_applied is not None and v2.repair_applied is not None
    assert v3.repair_applied.repair_level != v2.repair_applied.repair_level
    assert v3.passed is True
    assert v3.selected_as_best is True
    assert shot_state.best_candidate_id == v3.candidate_id
    _validate_all_run_jsons(run_dir_heal, expect_final=True)

    # Case B: Capped at max_iterations=2 -> v2 regresses -> best_candidate_id MUST stay v1!
    run_dir_cap = tmp_path / "run_anti_regress_capped"
    reg_provider2 = _RegressingMockProvider(heal_on_attempt=5)
    registry2 = ProviderRegistry(cfg, ledger_path=run_dir_cap / "receipts.json", mock_provider=reg_provider2)
    pipeline2 = HarnessPipeline(config=cfg, registry=registry2)

    res_cap = pipeline2.run(
        assets_dir=synthetic_product_assets_dir,
        script_text=SINGLE_SHOT_HERO_SCRIPT,
        run_dir=run_dir_cap,
        product_name=PRODUCT_NAME,
        brand=BRAND_NAME,
        provider="mock",
        target_score=99.0,
        max_iterations=2,
    )

    assert res_cap.passed is False
    st2 = res_cap.iteration_state.shots[0]
    assert len(st2.candidates) == 2
    assert st2.candidates[0].selected_as_best is True
    assert st2.candidates[1].is_regression is True
    assert st2.candidates[1].selected_as_best is False
    assert st2.best_candidate_id == "shot_01_v1"
    assert st2.status == ShotStatus.ESCALATED
    assert st2.escalation_report is not None
    assert st2.escalation_report.best_candidate_id == "shot_01_v1"
    _validate_all_run_jsons(run_dir_cap, expect_final=True)


# ---------------------------------------------------------------------------
# 3. Escalation When max_iterations=1 Prevents Healing + 5. Manual iterate_shot()
# ---------------------------------------------------------------------------


def test_escalation_on_max_iterations_1_then_manual_iterate_shot_heals(
    synthetic_product_assets_dir: Path,
    tmp_path: Path,
):
    """Tests both:
    - Requirement 3: max_iterations=1 escalates cleanly keeping best candidate + structured EscalationReport
    - Requirement 5: `iterate_shot()` re-iterates on existing `run_dir` with forced L5 local_composite
      (or prompt/strategy override), updates `iteration_state.json`, and re-assembles to PASS >= 99.0!
    """
    run_dir = tmp_path / "run_escalate_then_iterate"
    cfg = HarnessConfig.load(project_root=tmp_path, include_fallback_env=False)
    pipeline = HarnessPipeline(config=cfg)

    res = pipeline.run(
        assets_dir=synthetic_product_assets_dir,
        script_text=SINGLE_SHOT_HERO_SCRIPT,
        run_dir=run_dir,
        product_name=PRODUCT_NAME,
        brand=BRAND_NAME,
        provider="mock",
        target_score=99.0,
        max_iterations=1,
        defect_scenarios={"shot_01": "logo_garble"},
    )

    assert res.passed is False
    assert res.status == RunStatus.ESCALATED_PARTIAL.value
    st = res.iteration_state.shots[0]
    assert st.status == ShotStatus.ESCALATED
    assert st.current_attempt == 1
    assert st.best_candidate_id == "shot_01_v1"
    assert st.best_score <= 85.0
    assert st.escalation_report is not None
    assert "shot_01" in st.escalation_report.reason
    assert len(st.escalation_report.remaining_defect_ids) >= 1
    assert len(st.escalation_report.worst_evidence_frames) >= 1
    assert Path(st.escalation_report.worst_evidence_frames[0]).is_file()
    assert len(st.escalation_report.recommended_human_actions) >= 1
    _validate_all_run_jsons(run_dir, expect_final=True)

    # Now invoke manual surgical `iterate_shot()` forcing L5 hybrid composite (real LocalCompositeProvider!)
    updated_state = pipeline.iterate_shot(
        run_dir=run_dir,
        shot_id="shot_01",
        force_repair_level=RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
        max_extra_iterations=1,
    )

    assert updated_state.status == RunStatus.PASSED
    st_after = updated_state.get_shot_state("shot_01")
    assert st_after is not None
    assert st_after.status == ShotStatus.PASSED
    assert st_after.current_attempt == 2
    assert st_after.best_candidate_id == "shot_01_v2"
    assert st_after.best_score >= 99.0
    assert st_after.escalation_report is None

    v2 = st_after.get_candidate("shot_01_v2")
    assert v2 is not None
    assert v2.provider == ProviderName.LOCAL_COMPOSITE
    assert v2.strategy == ShotStrategy.HYBRID_COMPOSITE
    assert v2.passed is True
    assert v2.selected_as_best is True
    assert v2.repair_applied is not None
    assert v2.repair_applied.repair_level == RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT

    # Re-assembled final video & audit MUST now pass >= 99.0!
    assert updated_state.assembly is not None
    assert updated_state.assembly.passed is True
    assert updated_state.assembly.final_score is not None
    assert updated_state.assembly.final_score >= 99.0
    assert Path(updated_state.assembly.assembled_video_path or "").is_file()

    # Also test manual prompt_override + strategy_override + provider_override on the same run_dir
    updated_state_v3 = pipeline.iterate_shot(
        run_dir=run_dir,
        shot_id="shot_01",
        force_repair_level=RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        prompt_override="Crisp studio front hero packshot with razor-sharp FLOWFIELD LUMIERE wordmark.",
        strategy_override=ShotStrategy.FIRST_LAST_FRAME_LOCK,
        provider_override="mock",
        max_extra_iterations=1,
    )
    st_v3 = updated_state_v3.get_shot_state("shot_01")
    assert st_v3 is not None and st_v3.current_attempt == 3
    v3 = st_v3.get_candidate("shot_01_v3")
    assert v3 is not None
    assert v3.provider == ProviderName.MOCK
    assert v3.strategy == ShotStrategy.FIRST_LAST_FRAME_LOCK
    assert "razor-sharp FLOWFIELD LUMIERE" in v3.prompt_snapshot
    assert v3.passed is True

    _validate_all_run_jsons(run_dir, expect_final=True)


# ---------------------------------------------------------------------------
# 4. Dry-Run Mode (Zero Paid Spend + Validated Artifacts + Cost Estimate)
# ---------------------------------------------------------------------------


def test_dry_run_emits_validated_bible_plan_and_zero_spend(
    synthetic_product_assets_dir: Path,
    tmp_path: Path,
):
    run_dir = tmp_path / "run_dry_mode"
    cfg = HarnessConfig.load(
        project_root=tmp_path,
        include_fallback_env=False,
        allow_live_apis=False,
        allow_extra_providers=True,
    )
    pipeline = HarnessPipeline(config=cfg)

    res = pipeline.run(
        assets_dir=synthetic_product_assets_dir,
        script_text=FOUR_SHOT_FRONT_SCRIPT,
        run_dir=run_dir,
        product_name=PRODUCT_NAME,
        brand=BRAND_NAME,
        provider="tokensfactory",
        target_score=99.0,
        max_iterations=5,
        max_spend_cny=25.0,
        dry_run=True,
    )

    assert res.passed is False
    assert res.status == RunStatus.INITIALIZED.value
    assert res.final_video_path is None
    assert res.final_audit_report is None
    assert res.iteration_state.config.dry_run is True
    assert res.iteration_state.budget.spent_cny == 0.0
    assert res.iteration_state.receipts == []
    assert res.shot_plan.cost_estimate.total_cny > 0.0
    assert res.shot_plan.cost_estimate.budget_cap_cny == 25.0

    _validate_all_run_jsons(run_dir, expect_final=False)

    # Confirm live call WITHOUT dry_run and allow_live_apis=False is strictly blocked
    with pytest.raises(LiveApiDisabledError):
        pipeline.run(
            assets_dir=synthetic_product_assets_dir,
            script_text=SINGLE_SHOT_HERO_SCRIPT,
            run_dir=tmp_path / "run_blocked_live",
            product_name=PRODUCT_NAME,
            brand=BRAND_NAME,
            provider="tokensfactory",
            dry_run=False,
        )


# ---------------------------------------------------------------------------
# 5. Repair Playbook Ladder, Non-Looping Escalation & L5 Rotation Split
# ---------------------------------------------------------------------------


def test_repair_playbook_strict_escalation_and_l5_rotation_split(
    sample_product_bible: ProductBible,
):
    rotation_script = (
        "## Shot 1: 180 Rotation Front & Back Showcase (4s)\n"
        "Visual: Handheld UGC demo rotating the bottle 180 degrees to show front logo and back ingredients.\n"
    )
    plan = plan_shots(sample_product_bible, rotation_script, provider_override=ProviderName.MOCK)
    shot = plan.shots[0]
    assert ViewRole.FRONT in shot.required_views and ViewRole.BACK in shot.required_views

    zone_defect = Defect(
        defect_id="def_zone_01",
        category=DefectCategory.FRONT_BACK_INVERSION,
        severity=Severity.CRITICAL,
        hard_fail=True,
        source=DefectSource.VLM,
        timestamp_sec=1.5,
        frame_index=3,
        bbox_norm=(0.2, 0.2, 0.6, 0.6),
        evidence_frame_path=None,
        reference_asset_id=sample_product_bible.canonical_pack.hero_front_asset_id,
        expected="Front logo on front face only; ingredients on back face only",
        observed="Front logo duplicated onto back view during 180-degree spin",
        root_cause_hypothesis="Unconstrained 180-degree rotation caused front-back bleed.",
        recommended_repair_level=RepairLevel.L1_PROMPT_PATCH,
        confidence=0.95,
    )

    # Walk strict escalation: L1 -> L3 -> L5 (never loops!)
    history = []
    prev_cats: list[set[DefectCategory]] = []

    lv1 = select_next_repair_level(
        defects=[zone_defect], shot=shot, repair_history=history, previous_defect_categories=prev_cats
    )
    assert lv1 == RepairLevel.L1_PROMPT_PATCH
    p1 = plan_repair(
        bible=sample_product_bible,
        shot=shot,
        audit_report=None,
        from_candidate_id="shot_01_v1",
        to_candidate_id="shot_01_v2",
        from_attempt=1,
        to_attempt=2,
        repair_history=history,
        force_repair_level=lv1,
    )
    history.append(p1.repair_action)
    prev_cats.append({DefectCategory.FRONT_BACK_INVERSION})

    lv2 = select_next_repair_level(
        defects=[zone_defect],
        shot=p1.updated_shot,
        repair_history=history,
        previous_defect_categories=prev_cats,
    )
    assert lv2 == RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN
    p2 = plan_repair(
        bible=sample_product_bible,
        shot=p1.updated_shot,
        audit_report=None,
        from_candidate_id="shot_01_v2",
        to_candidate_id="shot_01_v3",
        from_attempt=2,
        to_attempt=3,
        repair_history=history,
        force_repair_level=lv2,
    )
    assert p2.updated_shot.shot_strategy == ShotStrategy.FIRST_LAST_FRAME_LOCK
    assert p2.updated_shot.motion_amplitude < p1.updated_shot.motion_amplitude
    history.append(p2.repair_action)
    prev_cats.append({DefectCategory.FRONT_BACK_INVERSION})

    lv3 = select_next_repair_level(
        defects=[zone_defect],
        shot=p2.updated_shot,
        repair_history=history,
        previous_defect_categories=prev_cats,
    )
    assert lv3 == RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT

    # Build a synthetic AuditReport carrying the zone defect so L5 triggers front + back split!
    fake_audit = AuditReport.model_validate(
        {
            **ConsistencyInspector(save_report_json=False)
            .inspect_keyframe(
                sample_product_bible,
                shot,
                sample_product_bible.hero_front_asset.file_path,
                Path(sample_product_bible.hero_front_asset.file_path).parent / "_tmp_audit",
                vlm_provider=None,
                run_id="run_split_test",
                candidate_id="kf_shot_01_start_a1",
            )
            .model_dump(mode="json"),
            "defects": [zone_defect.model_dump(mode="json")],
        }
    )
    p3 = plan_repair(
        bible=sample_product_bible,
        shot=p2.updated_shot,
        audit_report=fake_audit,
        from_candidate_id="shot_01_v3",
        to_candidate_id="shot_01_v4",
        from_attempt=3,
        to_attempt=4,
        repair_history=history,
        previous_defect_categories=prev_cats,
    )
    assert p3.repair_action.repair_level == RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT
    assert p3.split_shots is not None and len(p3.split_shots) == 2
    assert p3.split_shots[0].shot_id == "shot_01_front"
    assert p3.split_shots[0].required_views == [ViewRole.FRONT]
    assert p3.split_shots[1].shot_id == "shot_01_back"
    assert p3.split_shots[1].required_views == [ViewRole.BACK]


# ---------------------------------------------------------------------------
# 6. Stage 7 FFmpeg Composer (1-shot, multi-shot normalization, optional drawtext)
# ---------------------------------------------------------------------------


def test_ffmpeg_composer_single_multishot_and_optional_drawtext(
    sample_product_bible: ProductBible,
    tmp_path: Path,
):
    mock = MockProvider(defect_scenario="none")
    clip1 = mock.generate_video(
        VideoGenRequest(
            prompt="Front packshot",
            output_path=tmp_path / "clip1.mp4",
            duration_sec=2.0,
            aspect_ratio="9:16",
            resolution="480p",
            fps=24,
            product_bible=sample_product_bible,
        )
    )
    clip2 = mock.generate_video(
        VideoGenRequest(
            prompt="Second packshot different res",
            output_path=tmp_path / "clip2.mp4",
            duration_sec=2.0,
            aspect_ratio="9:16",
            resolution="768p",
            fps=30,
            product_bible=sample_product_bible,
        )
    )

    # Single-shot assembly
    single_res = compose_video(
        [ClipSpec(video_path=clip1.video_path, shot_id="shot_01")],
        tmp_path / "single.mp4",
        aspect_ratio="9:16",
        resolution="768p",
        fps=24,
    )
    assert single_res.output_path.is_file()
    assert single_res.clip_count == 1
    assert single_res.codec == "h264"
    assert single_res.duration_sec >= 1.8

    # Multi-shot heterogeneous resolution + fps normalization & concat + optional drawtext overlay
    multi_res = compose_video(
        [
            ClipSpec(video_path=clip1.video_path, shot_id="shot_01", subtitle_text="FLOWFIELD: Pure Radiance"),
            ClipSpec(video_path=clip2.video_path, shot_id="shot_02", subtitle_text="50ml Studio Edition"),
        ],
        tmp_path / "multi_subtitled.mp4",
        aspect_ratio="9:16",
        resolution="768p",
        fps=24,
        burn_subtitles=True,
        cta_overlay_text="Official Store",
    )
    assert multi_res.output_path.is_file()
    assert multi_res.clip_count == 2
    assert multi_res.codec == "h264"
    assert multi_res.fps == pytest.approx(24.0, abs=0.5)
    assert multi_res.duration_sec >= 3.8
