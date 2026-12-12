"""Comprehensive test suite for Builder A:
- Draft 2020-12 JSON Schema contracts & Pydantic v2 1:1 round-trips
- Secret-safe config & budget/live-API guards
- Empirical methodology store & strategy recommender
- Stage 1 ProductBible deterministic extraction (SHA-256, CIELAB, aspect ratio, OCR,
  canonical_sheet.png, alpha_cutout.png, Gate G1 enforcement)
- Stage 2 ScriptParser & ShotPlanner (bilingual parsing, 3-6s atomic slicing,
  risk tiers, ordered ref_bindings, invariant-locked prompts, cost estimation)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from consistency_harness.bible.extractor import (
    GateG1Error,
    evaluate_gate_g1,
    extract_product_bible,
    hex_to_rgb,
    srgb_to_lab,
)
from consistency_harness.bible.reference_pack import classify_view_role
from consistency_harness.config import (
    BudgetExceededError,
    BudgetGuardConfig,
    HarnessConfig,
    HarnessPaths,
    LiveApiDisabledError,
)
from consistency_harness.methodology import (
    BUILTIN_METHODOLOGY_RULES,
    MethodologyStore,
    get_rules_for_phase,
    recommend_strategy,
)
from consistency_harness.models import (
    ArtifactType,
    AssemblyState,
    AuditDecision,
    AuditReport,
    CandidateRecord,
    Defect,
    DefectCategory,
    DefectCounts,
    DefectSource,
    EscalationReport,
    IterationState,
    KeyframeAttempt,
    KeyframeRole,
    ProductBible,
    ProviderName,
    ProviderReceipt,
    ReceiptStage,
    ReceiptState,
    RepairAction,
    RepairLevel,
    RepairRecord,
    RiskTier,
    Severity,
    ShotPlan,
    ShotRunState,
    ShotStrategy,
    SubtitleStrategy,
    ViewRole,
    utc_now,
)
from consistency_harness.planner.script_parser import parse_script
from consistency_harness.planner.shot_planner import plan_shots
from consistency_harness.schema_utils import (
    SCHEMA_NAMES,
    SchemaValidationError,
    dump_validated_json,
    load_schema,
    validate_instance,
    validate_json_file,
    validate_model,
)
from conftest import (
    BRAND_NAME,
    PRIMARY_BODY_HEX,
    PRODUCT_NAME,
    render_synthetic_product_assets,
)

# ---------------------------------------------------------------------------
# 1. JSON Schema & Pydantic v2 Model Round-Trip Tests
# ---------------------------------------------------------------------------


def test_all_four_schemas_load_and_check():
    for name in SCHEMA_NAMES:
        schema = load_schema(name)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert "properties" in schema


def test_four_top_level_models_validate_against_schemas(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    sample_audit_report: AuditReport,
    sample_iteration_state: IterationState,
    tmp_path: Path,
):
    for model, schema_name in (
        (sample_product_bible, "product_bible"),
        (sample_shot_plan, "shot_plan"),
        (sample_audit_report, "audit_report"),
        (sample_iteration_state, "iteration_state"),
    ):
        payload = validate_model(model, schema_name=schema_name)
        assert isinstance(payload, dict)
        # Round-trip re-parse into Pydantic model
        rebuilt = type(model).model_validate(payload)
        assert rebuilt.model_dump(mode="json") == payload

        # Atomic validated JSON dump + reload check
        out_file = dump_validated_json(model, tmp_path / f"{schema_name}.json")
        reloaded = validate_json_file(schema_name, out_file)
        assert reloaded["schema_version"] == "1.0.0"


def test_audit_report_variants_and_defects_validate(sample_audit_report: AuditReport):
    # Keyframe artifact with a critical OCR defect and normalized bbox
    defect = Defect(
        defect_id="def_ocr_01",
        category=DefectCategory.LOGO_GARBLE,
        severity=Severity.CRITICAL,
        hard_fail=True,
        source=DefectSource.DETERMINISTIC_OCR,
        timestamp_sec=0.0,
        frame_index=0,
        bbox_norm=(0.30, 0.35, 0.40, 0.12),
        evidence_frame_path="/tmp/kf_start.png",
        reference_asset_id="asset_front",
        expected="FLOWFIELD",
        observed="FL0WFELD",
        root_cause_hypothesis="Small text resolution in keyframe caused glyph distortion.",
        recommended_repair_level=RepairLevel.L2_KEYFRAME_REANCHOR,
        confidence=0.97,
    )
    counts = DefectCounts.from_defects([defect])
    assert counts.critical == 1 and counts.total == 1

    kf_report = sample_audit_report.model_copy(
        update={
            "audit_id": "audit_kf_001",
            "candidate_id": "kf_shot_01_start_a1",
            "artifact_type": ArtifactType.KEYFRAME,
            "passed": False,
            "decision": AuditDecision.FAIL_HARD_GATE,
            "composite_score": 82.0,
            "hard_fail_triggered": True,
            "hard_fail_reasons": ["LOGO_GARBLE"],
            "defects": [defect],
            "defect_counts": counts,
        }
    )
    validate_model(kf_report, schema_name="audit_report")

    # Assembled video variant with shot_id=None and candidate_id='assembled_final'
    asm_report = sample_audit_report.model_copy(
        update={
            "audit_id": "audit_asm_001",
            "shot_id": None,
            "candidate_id": "assembled_final",
            "artifact_type": ArtifactType.ASSEMBLED_VIDEO,
        }
    )
    validate_model(asm_report, schema_name="audit_report")

    # Non-assembled artifact with shot_id=None must fail Pydantic validation
    with pytest.raises(ValidationError):
        AuditReport.model_validate(
            {
                **sample_audit_report.model_dump(mode="json"),
                "shot_id": None,
                "artifact_type": "video_shot",
            }
        )


def test_iteration_state_full_records_and_pareto_ranking(
    sample_iteration_state: IterationState,
):
    assert ShotRunState is type(sample_iteration_state.shots[0])
    assert RepairAction is RepairRecord

    now = utc_now()
    repair = RepairAction(
        repair_id="rep_01",
        from_candidate_id="shot_01_v1",
        to_candidate_id="shot_01_v2",
        trigger_defect_ids=["def_ocr_01"],
        repair_level=RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        action_type="add_end_frame_and_halve_motion",
        rationale="LOGO_GARBLE observed at 2.5s; adding end-frame anchor and halving motion amplitude.",
        patch_diff={"motion_amplitude": [0.5, 0.25], "generate_end_frame": [False, True]},
        applied_at=now,
    )
    c1 = CandidateRecord(
        candidate_id="shot_01_v1",
        attempt_index=1,
        strategy=ShotStrategy.MULTI_REF_R2V,
        provider=ProviderName.MOCK,
        model="mock-video-v1",
        composite_score=85.0,
        critical_count=1,
        major_count=0,
        minor_count=1,
        passed=False,
        created_at=now,
    )
    c2 = CandidateRecord(
        candidate_id="shot_01_v2",
        attempt_index=2,
        parent_candidate_id="shot_01_v1",
        strategy=ShotStrategy.FIRST_LAST_FRAME_LOCK,
        provider=ProviderName.MOCK,
        model="mock-video-v1",
        repair_applied=repair,
        composite_score=99.4,
        critical_count=0,
        major_count=0,
        minor_count=0,
        passed=True,
        selected_as_best=True,
        created_at=now,
    )
    assert c2.rank_key() > c1.rank_key()

    receipt = ProviderReceipt(
        receipt_id="rcpt_test_001",
        idempotency_key="idem_shot_01_v2_abcdef1234",
        provider=ProviderName.MOCK,
        model="mock-video-v1",
        stage=ReceiptStage.VIDEO,
        shot_id="shot_01",
        candidate_id="shot_01_v2",
        external_task_id="mock-task-001",
        state=ReceiptState.COMPLETED,
        cost_cny=0.0,
        created_at=now,
        updated_at=now,
    )
    kf_attempt = KeyframeAttempt(
        attempt=1,
        role=KeyframeRole.START,
        image_path="/tmp/kf_start_a1.png",
        audit_report_path="/tmp/audit_kf_01.json",
        score=99.5,
        passed=True,
        provider=ProviderName.MOCK,
        model="mock-keyframe-v1",
        cost_cny=0.0,
    )
    esc = EscalationReport(
        reason="Max attempts exhausted on complex 360 rotation.",
        best_candidate_id="shot_01_v2",
        remaining_defect_ids=["def_ocr_01"],
        worst_evidence_frames=["/tmp/frame_04.png"],
        recommended_human_actions=["Supply high-res side-angle studio photo or split into two static shots."],
    )

    updated_shot = sample_iteration_state.shots[0].model_copy(
        update={
            "current_attempt": 2,
            "best_candidate_id": "shot_01_v2",
            "best_score": 99.4,
            "keyframe_gate_history": [kf_attempt],
            "candidates": [c1, c2],
            "repair_history": [repair],
            "escalation_report": esc,
        }
    )
    full_state = sample_iteration_state.model_copy(
        update={
            "receipts": [receipt],
            "shots": [updated_shot, *sample_iteration_state.shots[1:]],
            "assembly": AssemblyState(
                assembled_video_path="/tmp/final.mp4",
                final_audit_report_path="/tmp/final_audit.json",
                html_report_path="/tmp/audit_report.html",
                final_score=99.4,
                passed=True,
                assembled_at=now,
            ),
        }
    )
    validate_model(full_state, schema_name="iteration_state")


def test_schema_validator_rejects_bad_datetime_and_extra_fields(
    sample_product_bible: ProductBible,
):
    raw = sample_product_bible.model_dump(mode="json")
    # Extra field rejected
    bad_extra = {**raw, "unexpected_field": 123}
    with pytest.raises(SchemaValidationError):
        validate_instance("product_bible", bad_extra)

    # Naive non-RFC3339 date-time rejected by FormatChecker
    bad_dt = {**raw, "created_at": "not-a-timestamp"}
    with pytest.raises(SchemaValidationError):
        validate_instance("product_bible", bad_dt)


# ---------------------------------------------------------------------------
# 2. Config & Budget/Live-API Guards Tests
# ---------------------------------------------------------------------------


def test_config_loads_env_safely_without_leaking_secrets(tmp_path: Path):
    fake_secret = "sk-test-23e4b5d1d0"
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"TOKENSFACTORY_API_KEY={fake_secret}\n"
        "TOKENSFACTORY_BASE_URL=https://tokensfactory.cc\n"
        f"IMAGE_API_KEY={fake_secret}_img\n",
        encoding="utf-8",
    )

    cfg = HarnessConfig.load(
        project_root=tmp_path,
        env_file=env_file,
        include_fallback_env=False,
    )
    assert cfg.budget.allow_live_apis is False
    assert cfg.tokensfactory.configured is True
    assert cfg.yunwu.configured is True

    # Secrets MUST NOT appear in repr, summary dict, or provider statuses
    summary_text = json.dumps(cfg.safe_summary_dict())
    assert fake_secret not in summary_text
    assert fake_secret not in repr(cfg)
    assert "TOKENSFACTORY_API_KEY" in cfg.provider_statuses()["tokensfactory"].present_env_keys


def test_budget_and_live_api_guards(tmp_path: Path):
    guard = BudgetGuardConfig(max_total_spend_cny=10.0, allow_live_apis=False)

    # Local providers always allowed
    guard.require_live_allowed(ProviderName.MOCK)
    guard.require_live_allowed(ProviderName.LOCAL_COMPOSITE)

    # Paid provider blocked by default
    with pytest.raises(LiveApiDisabledError):
        guard.require_live_allowed(ProviderName.TOKENSFACTORY)

    # Budget guard catches overspend
    guard.check_budget(spent_cny=4.0, projected_cny=6.0)
    with pytest.raises(BudgetExceededError):
        guard.check_budget(spent_cny=4.0, projected_cny=6.5)

    # Path layout creation
    paths = HarnessPaths.from_root(project_root=tmp_path, runs_dir=tmp_path / "runs")
    layout = paths.ensure_run_layout("run_demo_001")
    assert layout["bible"].is_dir()
    assert layout["audits"].is_dir()
    assert layout["reports"].is_dir()


# ---------------------------------------------------------------------------
# 3. Methodology Store & Strategy Recommender Tests
# ---------------------------------------------------------------------------


def test_methodology_builtin_fallback_and_external_file(tmp_path: Path):
    store = MethodologyStore.load(rules_path=tmp_path / "missing_rules.json")
    assert store.loaded_from_file is False
    assert len(store.all_rules()) == len(BUILTIN_METHODOLOGY_RULES)
    assert {r.rule_id for r in store.all_rules()} >= {f"METH-{i:02d}" for i in range(1, 11)}

    planner_rules = get_rules_for_phase("planner", rules_path=tmp_path / "missing_rules.json")
    assert any(r.rule_id == "METH-02" for r in planner_rules)

    # External methodology_rules.json loading & evidence attachment
    ext_file = tmp_path / "methodology_rules.json"
    ext_file.write_text(
        json.dumps(
            {
                "rules": [
                    {
                        "rule_id": "METH-02",
                        "title": "Empirical 3-5s Atomic Slicing",
                        "phase": "planner",
                        "trigger_condition": "Long product showcase scenes",
                        "prescription": "Keep shots 3-5s with verified keyframe anchors.",
                        "evidence_post_ids": ["x_001", "dy_014"],
                    },
                    {
                        "rule_id": "METH-11",
                        "title": "Back-Label Shot Separation",
                        "phase": "planner",
                        "trigger_condition": "Script shows both front logo and back ingredients",
                        "prescription": "Prefer separate front and back shots over 180-degree spin.",
                        "evidence_post_ids": ["xhs_007"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = MethodologyStore.load(rules_path=ext_file)
    assert loaded.loaded_from_file is True
    assert loaded.get_rule("METH-02").evidence_post_ids == ["x_001", "dy_014"]
    assert loaded.get_rule("METH-11") is not None


def test_methodology_strategy_routing():
    r_l1_micro = recommend_strategy(RiskTier.L1_LOW, "logo_closeup_packshot", has_micro_text=True)
    assert r_l1_micro.shot_strategy == ShotStrategy.STATIC_PACKSHOT_MOTION
    assert r_l1_micro.provider == ProviderName.LOCAL_COMPOSITE
    assert r_l1_micro.motion_amplitude <= 0.25

    r_l1_reveal = recommend_strategy(RiskTier.L1_LOW, "studio_reveal", has_micro_text=False)
    assert r_l1_reveal.shot_strategy == ShotStrategy.MULTI_REF_R2V
    assert r_l1_reveal.require_end_frame is False

    r_l2 = recommend_strategy(RiskTier.L2_MEDIUM, "controlled_orbit", has_micro_text=False)
    assert r_l2.shot_strategy in {ShotStrategy.FIRST_LAST_FRAME_LOCK, ShotStrategy.MULTI_REF_R2V}
    assert r_l2.motion_amplitude <= 0.50

    r_l3 = recommend_strategy(RiskTier.L3_HIGH, "rotation_demo", has_micro_text=False)
    assert r_l3.shot_strategy == ShotStrategy.MULTI_REF_R2V
    assert r_l3.provider == ProviderName.AUTODL
    assert r_l3.model == "minimax_h3_zm_u24"
    assert r_l3.keyframe_provider == ProviderName.CANGYUAN

    r_l3_fast = recommend_strategy(RiskTier.L3_HIGH, "rotation_demo", has_micro_text=False, fast_mode=True)
    assert r_l3_fast.model == "minimax_h3_zm_u08"

    r_l3_tf = recommend_strategy(
        RiskTier.L3_HIGH, "rotation_demo", has_micro_text=False, provider_override="tokensfactory"
    )
    assert r_l3_tf.model == "seedance2.5"

    r_mock = recommend_strategy(RiskTier.L3_HIGH, "rotation_demo", provider_override="mock")
    assert r_mock.provider == ProviderName.MOCK
    assert r_mock.keyframe_provider == ProviderName.MOCK


# ---------------------------------------------------------------------------
# 4. Stage 1 ProductBible Extraction, Color/Geometry/OCR & Gate G1 Tests
# ---------------------------------------------------------------------------


def test_view_role_classification_bilingual_and_manifest():
    assert classify_view_role("product_front.png") == ViewRole.FRONT
    assert classify_view_role("正面主图.jpg") == ViewRole.FRONT
    assert classify_view_role("背面成分.png") == ViewRole.BACK
    assert classify_view_role("brand_logo_closeup.png") == ViewRole.LOGO_CLOSEUP
    assert classify_view_role("left_profile.png") == ViewRole.SIDE_LEFT
    assert classify_view_role("custom_01.png", role_manifest={"custom_01.png": "packaging"}) == ViewRole.PACKAGING


def test_srgb_to_lab_reference_accuracy():
    white_lab = srgb_to_lab([255, 255, 255])
    black_lab = srgb_to_lab([0, 0, 0])
    assert np.allclose(white_lab, [100.0, 0.0, 0.0], atol=0.05)
    assert np.allclose(black_lab, [0.0, 0.0, 0.0], atol=0.05)


def test_product_bible_extraction_end_to_end(synthetic_product_assets_dir: Path, tmp_path: Path):
    out_dir = tmp_path / "bible_artifacts"
    bible = extract_product_bible(
        synthetic_product_assets_dir,
        product_name=PRODUCT_NAME,
        brand_name=BRAND_NAME,
        category="skincare_bottle",
        output_dir=out_dir,
    )

    assert bible.gate_g1_status.passed is True
    assert bible.gate_g1_status.blocking_issues == []
    validate_model(bible, schema_name="product_bible")
    assert (out_dir / "product_bible.json").is_file()

    # Check canonical_sheet.png and alpha_cutout.png exist & have valid properties
    sheet_asset = bible.get_asset(bible.canonical_pack.multi_view_sheet_asset_id or "")
    cutout_asset = bible.get_asset(bible.canonical_pack.alpha_cutout_asset_id or "")
    assert sheet_asset is not None and Path(sheet_asset.file_path).is_file()
    assert cutout_asset is not None and Path(cutout_asset.file_path).is_file()
    assert cutout_asset.has_alpha is True

    # Verify alpha cutout transparency on studio corners AND solidity over interior ivory label!
    with Image.open(cutout_asset.file_path) as cutout_img:
        arr = np.asarray(cutout_img.convert("RGBA"))
        assert arr[5, 5, 3] == 0  # exterior studio backdrop is transparent
        assert arr[400, 300, 3] == 255  # interior ivory label inside bottle stays opaque!
        assert arr[250, 220, 3] == 255  # emerald bottle body is opaque

    # Verify primary & accent extracted colors match emerald #1B4D3E and gold #D4AF37 closely
    extracted_rgbs = [hex_to_rgb(c.hex) for c in bible.invariants.color_palette]
    for expected_hex in (PRIMARY_BODY_HEX, "#D4AF37"):
        target_rgb = np.array(hex_to_rgb(expected_hex), dtype=float)
        min_rgb_dist = min(
            float(np.linalg.norm(np.array(rgb, dtype=float) - target_rgb))
            for rgb in extracted_rgbs
        )
        assert min_rgb_dist <= 5.0, (
            f"Expected {expected_hex} in {bible.invariants.color_palette}"
        )

    # Verify geometry bounding-box aspect ratios (front ~0.456, narrower side ~0.230)
    ars = bible.invariants.geometry.canonical_aspect_ratios
    assert ars.front is not None and 0.40 <= ars.front <= 0.52
    assert ars.back is not None and 0.40 <= ars.back <= 0.52
    assert ars.side is not None and 0.18 <= ars.side <= 0.28
    assert ars.side < ars.front

    # Verify real local OCR ran and extracted front + back packaging copy
    assert bible.metadata["ocr_engine_used"] in ("macos_vision", "tesseract")
    ocr_texts_upper = {t.exact_text.upper() for t in bible.invariants.must_preserve_text}
    assert BRAND_NAME in ocr_texts_upper
    assert any(PRODUCT_NAME in t for t in ocr_texts_upper)
    assert any("50ML" in t for t in ocr_texts_upper)
    assert any("INGREDIENTS" in t for t in ocr_texts_upper)


def test_gate_g1_blocks_missing_front_and_contradictions(tmp_path: Path):
    # Case 1: Only a back view (no front view) -> GateG1Error
    no_front_dir = tmp_path / "only_back"
    paths = render_synthetic_product_assets(no_front_dir)
    paths["front"].unlink()
    with pytest.raises(GateG1Error) as exc_info:
        extract_product_bible(
            no_front_dir,
            product_name=PRODUCT_NAME,
            brand_name=BRAND_NAME,
            output_dir=tmp_path / "out_fail",
            enable_ocr=False,
        )
    assert any("front" in msg.lower() for msg in exc_info.value.blocking_issues)

    # Case 2: Brand name simultaneously listed in forbidden_text -> GateG1Error
    good_dir = tmp_path / "good_assets"
    render_synthetic_product_assets(good_dir)
    with pytest.raises(GateG1Error) as exc_info2:
        extract_product_bible(
            good_dir,
            product_name=PRODUCT_NAME,
            brand_name=BRAND_NAME,
            forbidden_texts=[BRAND_NAME],
            output_dir=tmp_path / "out_conflict",
            enable_ocr=False,
        )
    assert any("contradiction" in msg.lower() for msg in exc_info2.value.blocking_issues)

    # Case 3: Missing file on disk detected by evaluate_gate_g1
    bible = extract_product_bible(
        good_dir,
        product_name=PRODUCT_NAME,
        brand_name=BRAND_NAME,
        output_dir=tmp_path / "out_ok",
        enable_ocr=False,
    )
    broken_asset = bible.assets[0].model_copy(update={"file_path": str(tmp_path / "missing.png")})
    g1_missing = evaluate_gate_g1([broken_asset, *bible.assets[1:]], bible.invariants)
    assert g1_missing.passed is False
    assert any("missing on disk" in msg.lower() for msg in g1_missing.blocking_issues)


# ---------------------------------------------------------------------------
# 5. Stage 2 ScriptParser & ShotPlanner Tests
# ---------------------------------------------------------------------------


def test_script_parser_supports_zh_en_json_and_slices_long_beats(
    sample_script_zh: str,
    sample_script_en: str,
    sample_script_json: dict,
):
    beats_zh = parse_script(sample_script_zh)
    # 3 scenes where scene 3 is 10s -> sliced into 2 x 5s atomic beats => 4 total shots!
    assert len(beats_zh) == 4
    assert all(3.0 <= b.duration_sec <= 6.0 for b in beats_zh)
    assert any(b.was_sliced_from_long_beat for b in beats_zh)
    assert beats_zh[0].has_micro_text_focus is True
    assert beats_zh[0].subtitle_text is not None

    beats_en = parse_script(sample_script_en)
    assert len(beats_en) == 3
    assert all(3.0 <= b.duration_sec <= 6.0 for b in beats_en)
    assert beats_en[2].has_rotation is True
    assert beats_en[2].is_ugc_or_tryon is True

    beats_json = parse_script(sample_script_json)
    assert len(beats_json) == 2
    assert beats_json[1].is_unboxing_or_pour is True

    # Also accepts JSON string directly
    beats_json_str = parse_script(json.dumps(sample_script_json))
    assert len(beats_json_str) == 2


def test_shot_planner_risk_routing_prompt_locking_and_schema(
    sample_product_bible: ProductBible,
    sample_script_zh: str,
    tmp_path: Path,
):
    plan_file = tmp_path / "shot_plan.json"
    plan = plan_shots(
        sample_product_bible,
        sample_script_zh,
        budget_cap_cny=30.0,
        output_path=plan_file,
    )

    validate_model(plan, schema_name="shot_plan")
    assert plan_file.is_file()
    assert plan.bible_manifest_sha256 == sample_product_bible.canonical_pack.manifest_sha256
    assert plan.global_spec.subtitle_strategy == SubtitleStrategy.POST_RENDER_LOCAL

    # Verify all 3 risk tiers are routed across the Chinese script
    tiers = {s.risk_tier for s in plan.shots}
    assert RiskTier.L1_LOW in tiers
    assert RiskTier.L2_MEDIUM in tiers
    assert RiskTier.L3_HIGH in tiers

    # Verify shot durations stay atomic 3-6s
    assert all(3.0 <= s.duration_sec <= 6.0 for s in plan.shots)

    # Verify ordered ref_bindings reference real ProductBible asset_ids
    bible_asset_ids = {a.asset_id for a in sample_product_bible.assets}
    for shot in plan.shots:
        slot_indices = [rb.slot_index for rb in shot.ref_bindings]
        assert slot_indices == list(range(1, len(slot_indices) + 1))
        assert all(rb.asset_id in bible_asset_ids for rb in shot.ref_bindings)
        # Invariant-locked prompt checks: brand text, color hex, zone lock, negative constraints
        suffix = shot.video_prompt.invariant_lock_suffix
        assert BRAND_NAME in suffix
        assert any(c.hex in suffix for c in sample_product_bible.invariants.color_palette)
        assert "ZONE OWNERSHIP LOCK" in suffix
        assert "no subtitles" in shot.video_prompt.negative_prompt.lower()
        assert "no watermark" in shot.video_prompt.negative_prompt.lower()

    # Verify methodology_refs link back to actual shot_ids
    planned_ids = {s.shot_id for s in plan.shots}
    assert len(plan.methodology_refs) >= 4
    for ref in plan.methodology_refs:
        assert set(ref.applied_to_shots).issubset(planned_ids)

    # Cost estimate for live routing > 0 and checked against budget_cap
    assert plan.cost_estimate.total_cny > 0.0
    low_budget_plan = plan_shots(sample_product_bible, sample_script_zh, budget_cap_cny=0.5)
    assert low_budget_plan.cost_estimate.within_budget is False

    # Mock override produces ¥0 estimate and mock providers
    mock_plan = plan_shots(
        sample_product_bible,
        sample_script_zh,
        provider_override=ProviderName.MOCK,
        budget_cap_cny=30.0,
    )
    assert mock_plan.cost_estimate.total_cny == 0.0
    assert mock_plan.cost_estimate.within_budget is True
    assert all(s.provider == ProviderName.MOCK for s in mock_plan.shots)
    assert all(s.keyframe_spec.keyframe_provider == ProviderName.MOCK for s in mock_plan.shots)


def test_shot_planner_rejects_failed_g1_and_supports_en_and_json_scripts(
    sample_product_bible: ProductBible,
    sample_script_en: str,
    sample_script_json: dict,
):
    failed_bible = sample_product_bible.model_copy(
        update={
            "gate_g1_status": sample_product_bible.gate_g1_status.model_copy(
                update={"passed": False, "blocking_issues": ["Missing front view"]}
            )
        }
    )
    with pytest.raises(ValueError, match="Gate G1"):
        plan_shots(failed_bible, sample_script_en)

    en_plan = plan_shots(sample_product_bible, sample_script_en, provider_override=ProviderName.MOCK)
    validate_model(en_plan, schema_name="shot_plan")
    assert len(en_plan.shots) == 3

    json_plan = plan_shots(sample_product_bible, sample_script_json, provider_override=ProviderName.MOCK)
    validate_model(json_plan, schema_name="shot_plan")
    assert len(json_plan.shots) == 2


def test_script_parser_word_boundary_prevents_english_substring_false_positives(
    sample_product_bible: ProductBible,
):
    """Regression test for #27: ASCII substring hazards like 'background'/'backdrop'/'tabletop'/
    'caption'/'inside'/'beside'/'panel'/'pantone'/'handcrafted'/'hardware'/'software'/'eyewear'
    must NOT trigger spurious ViewRole or motion cues, while CJK + valid word-boundary cues still work.
    """
    from consistency_harness.models import TextZone

    # Case 1: Classic front hero packshot with background + tabletop
    beats = parse_script("Hero packshot on clean white background tabletop")
    assert len(beats) == 1
    beat = beats[0]
    assert ViewRole.FRONT in beat.required_views_hint
    assert ViewRole.BACK not in beat.required_views_hint
    assert ViewRole.TOP not in beat.required_views_hint
    assert beat.has_hand_interaction is False
    assert beat.is_ugc_or_tryon is False
    assert beat.shot_type == "hero_packshot"

    # Verify shot planner does NOT activate back-zone texts on this front-only shot
    plan = plan_shots(
        sample_product_bible,
        "Hero packshot on clean white background tabletop",
        provider_override=ProviderName.MOCK,
    )
    back_text_ids = {
        t.text_id
        for t in sample_product_bible.invariants.must_preserve_text
        if t.zone == TextZone.BACK
    }
    assert back_text_ids  # synthetic assets have INGREDIENTS / AQUA GLYCERIN / BATCH 2026
    shot_active_ids = set(plan.shots[0].audit_overrides.active_text_ids)
    assert shot_active_ids.isdisjoint(back_text_ids)
    assert ViewRole.BACK not in plan.shots[0].required_views
    assert ViewRole.TOP not in plan.shots[0].required_views

    # Case 2: All compound ASCII false-positive words together
    tricky_script = (
        "Handcrafted emerald bottle resting beside a Pantone swatch panel inside a bright "
        "studio backdrop with clean caption area and eyewear hardware accents"
    )
    tricky_beats = parse_script(tricky_script)
    assert len(tricky_beats) == 1
    tb = tricky_beats[0]
    assert ViewRole.BACK not in tb.required_views_hint
    assert ViewRole.TOP not in tb.required_views_hint
    assert ViewRole.SIDE_LEFT not in tb.required_views_hint
    assert tb.has_hand_interaction is False
    assert tb.is_ugc_or_tryon is False
    assert tb.camera_hint is None
    assert tb.shot_type == "hero_packshot"

    # Case 3: True word-boundary English & CJK cues STILL match cleanly
    pos_en = parse_script(
        "Slow pan from side profile to back ingredients label and gold cap on top"
    )[0]
    assert ViewRole.BACK in pos_en.required_views_hint
    assert ViewRole.TOP in pos_en.required_views_hint
    assert ViewRole.SIDE_LEFT in pos_en.required_views_hint
    assert pos_en.camera_hint == "slow_pan"

    pos_zh_mixed = parse_script("博主手持精华瓶做180度旋转，UGC真实质感，正面Logo特写")[0]
    assert pos_zh_mixed.has_rotation is True
    assert pos_zh_mixed.is_ugc_or_tryon is True
    assert pos_zh_mixed.has_hand_interaction is True
    assert ViewRole.FRONT in pos_zh_mixed.required_views_hint
    assert ViewRole.BACK in pos_zh_mixed.required_views_hint
    assert ViewRole.LOGO_CLOSEUP in pos_zh_mixed.required_views_hint
