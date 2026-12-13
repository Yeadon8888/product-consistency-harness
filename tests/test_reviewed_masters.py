"""Synthetic evidence only. No customer masters, credentials or network requests."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from consistency_harness.bible.extractor import extract_product_bible
from consistency_harness.bible.masters import lock_masters, verify_sources
from consistency_harness.config import HarnessConfig
from consistency_harness.controller.delivery import verify_delivery
from consistency_harness.controller.loop import preflight_autodl
from consistency_harness.controller.pipeline import HarnessPipeline
from consistency_harness.inspector.scorer import DIMENSION_WEIGHTS, apply_vlm_verdict, compute_consistency_score
from consistency_harness.models import AuditReport, ProviderName, RunStatus, ShotStatus, ViewRole
from consistency_harness.planner.shot_planner import plan_shots
from consistency_harness.providers.registry import ProviderRegistry
from consistency_harness.reporting.progress import progress
from consistency_harness.reporting.html_report import load_run_bundle

HERO = """## Shot 1: Hero Packshot Logo Close-up (2s)
Visual: Clean white studio tabletop hero packshot focusing on the front FLOWFIELD LUMIERE label.
"""


def test_joint_review_and_identity(tmp_path):
    root = tmp_path / "masters"
    root.mkdir()
    card = {
        "photo_roles": {"a.png": "back", "b.png": "front", "fit.png": "in_use"},
        "required_views": ["front", "back", "in_use"],
        "identity_reference": "fit.png",
        "rigidity": "flexible",
        "visible_brand": False,
        "structure": [{"feature_id": "feat_opening", "name": "opening", "zone": "side",
                       "count": 2, "description": "Both openings remain functional."}],
        "zone_ownership": {"front_only": ["solid panel"], "back_only": ["mesh"]},
        "trim_color_lock": {"buckle": "tone-on-tone"},
        "forbidden": ["sealed opening"],
    }
    path = root / "product_truth.json"
    path.write_text(json.dumps(card))
    for name in card["photo_roles"]:
        Image.new("RGB", (80, 100), "blue").save(root / name)
    with pytest.raises(ValueError, match="masters.lock"):
        extract_product_bible(root, product_name="Test", brand_name="Demo")
    lock_masters(root, "test reviewer")
    bible = extract_product_bible(root, product_name="Test", brand_name="Demo")
    assert bible.hero_front_asset.file_path.endswith("b.png")
    assert not bible.invariants.must_preserve_text
    plan = plan_shots(bible, "## Shot 1: Studio reveal (3s)\nVisual: Front view.")
    verify_sources(bible, plan)
    shot = plan.shots[0]
    assert "tone-on-tone" in shot.video_prompt.invariant_lock_suffix
    assert "Both openings" in shot.video_prompt.invariant_lock_suffix
    assert "sealed opening" in shot.video_prompt.negative_prompt
    assert any(bible.get_asset(b.asset_id).role == ViewRole.IN_USE for b in shot.ref_bindings)
    (root / "fit.png").write_bytes(b"changed after approval")
    with pytest.raises(ValueError, match="entire group"):
        verify_sources(bible, plan)
    Image.new("RGB", (80, 100), "orange").save(root / "fit.png")
    lock_masters(root, "second reviewer")
    with pytest.raises(ValueError, match="approval changed"):
        verify_sources(bible, plan)
    card["zone_ownership"]["front_only"] = ["new panel"]
    path.write_text(json.dumps(card))
    with pytest.raises(ValueError, match="entire group"):
        extract_product_bible(root, product_name="Test", brand_name="Demo")


def test_autodl_reference_positions_and_missing_views(sample_product_bible):
    plan = plan_shots(sample_product_bible, "## Shot 1: Studio reveal (3s)\nVisual: Front view.",
                      provider_override=ProviderName.AUTODL)
    shot = plan.shots[0]
    assert not shot.keyframe_spec.generate_end_frame
    assert "Image 1: verified opening keyframe" in shot.video_prompt.positive_prompt
    assert "Image 2: exact front" in shot.video_prompt.positive_prompt
    assert "Image 1: exact front" in shot.keyframe_spec.start_keyframe_prompt
    preflight_autodl(sample_product_bible, shot, plan)
    shot.required_views.append(ViewRole.BOTTOM)
    with pytest.raises(ValueError, match="missing required views"):
        preflight_autodl(sample_product_bible, shot, plan)


def _verdict(report):
    return {
        "audit_id": report.audit_id,
        "frames_inspected": len(report.sampled_frames),
        "reviewed_frame_indices": [f.frame_index for f in report.sampled_frames],
        "dimension_scores": dict.fromkeys(DIMENSION_WEIGHTS, 100),
        "summary": "Synthetic fixture matches its front reference.",
        "defects": [],
    }


def _pipeline(tmp_path):
    cfg = HarnessConfig.load(project_root=tmp_path, include_fallback_env=False, allow_live_apis=False)
    registry = ProviderRegistry(cfg)
    mock = registry.get_video_provider("mock")
    mock.generate_video = Mock(wraps=mock.generate_video)
    mock.generate_keyframe = Mock(wraps=mock.generate_keyframe)
    return HarnessPipeline(config=cfg, registry=registry), mock


def test_pending_review_resumes_original_media(tmp_path, synthetic_product_assets_dir, monkeypatch):
    pipe, mock = _pipeline(tmp_path)
    native = pipe.registry.get_vlm_provider("agent_native")
    monkeypatch.setattr(pipe.registry, "get_vlm_provider", lambda name: native)
    root = tmp_path / "run_review"
    result = pipe.run(synthetic_product_assets_dir, HERO, root, product_name="LUMIERE",
                      brand="FLOWFIELD", provider="mock")
    stages = []
    for _ in range(5):
        if result.passed:
            break
        state = result.iteration_state
        assert state.status == RunStatus.AWAITING_REVIEW
        pending = state.metadata["pending_review"]
        handoff = progress(load_run_bundle(root))
        assert handoff["next_action"] == "independent_review"
        assert handoff["review"]["stage"] == pending["stage"]
        stages.append(pending["stage"])
        path = Path(pending["path"])
        det = path.with_name("deterministic_report.json")
        report = AuditReport.model_validate_json(det.read_bytes())
        if len(stages) == 1:
            assert mock.generate_keyframe.call_count == 1
            mock.generate_video.assert_not_called()
            with pytest.raises(ValueError, match="still pending"):
                pipe.resume(root)
            with pytest.raises(ValueError, match="audit_id"):
                apply_vlm_verdict(report, {})
            with pytest.raises(ValueError, match="every sampled frame"):
                apply_vlm_verdict(report, {**_verdict(report), "frames_inspected": 0})
            with pytest.raises(ValueError, match="audit_id"):
                apply_vlm_verdict(report, {**_verdict(report), "audit_id": "wrong"})
        if pending["stage"] == "video_shot":
            bad = _verdict(report)
            bad["reviewed_frame_indices"].pop()
            with pytest.raises(ValueError, match="every sampled frame"):
                apply_vlm_verdict(det, bad)
        applied = apply_vlm_verdict(det, _verdict(report), out_path=path)
        assert applied.passed, applied.decision
        assert progress(load_run_bundle(root))["next_action"] == "resume"
        if pending["stage"] == "assembled_video":
            media = Path(applied.artifact_path)
            content = media.read_bytes()
            media.write_bytes(b"substitution")
            with pytest.raises(ValueError, match="changed"):
                pipe.resume(root)
            media.write_bytes(content)
        result = pipe.resume(root)
    assert result.passed
    assert stages[-2:] == ["video_shot", "assembled_video"]
    assert mock.generate_video.call_count == 1
    assert mock.generate_keyframe.call_count == stages.count("keyframe")
    assert len(result.iteration_state.shots[0].candidates) == 1
    assert result.iteration_state.budget.spent_cny == 0
    delivery = verify_delivery(root)
    assert delivery["verified_shots"] == ["shot_01"] and delivery["includes_mock_video"]
    Path(result.iteration_state.shots[0].candidates[0].video_path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_delivery(root)
    with pytest.raises(ValueError, match="No paused review"):
        pipe.resume(root)


def test_exhausted_gate_never_calls_video(tmp_path, synthetic_product_assets_dir):
    pipe, mock = _pipeline(tmp_path)
    pipe.config.budget.max_keyframe_attempts = 1
    result = pipe.run(synthetic_product_assets_dir, HERO, tmp_path / "run_failed",
                      product_name="LUMIERE", brand="FLOWFIELD", provider="mock",
                      defect_scenarios={"all": "logo_garble"})
    assert not result.passed and result.final_video_path is None
    assert result.iteration_state.shots[0].status == ShotStatus.ESCALATED
    assert not result.iteration_state.shots[0].keyframe_gate_history[0].passed
    mock.generate_video.assert_not_called()


def test_missing_evidence_and_relaxed_threshold_do_not_pass():
    perfect = dict.fromkeys(DIMENSION_WEIGHTS, 100)
    assert not compute_consistency_score({}, []).passed
    assert not compute_consistency_score(perfect, [], has_frames=False).passed
    assert not compute_consistency_score(perfect, [], spec_passed=False).passed
    assert not compute_consistency_score(dict.fromkeys(perfect, 98), [], target_score=90).passed


def test_absent_final_cannot_pass(sample_iteration_state):
    for shot in sample_iteration_state.shots:
        shot.status = ShotStatus.PASSED
    assert HarnessPipeline()._compute_run_status(iteration_state=sample_iteration_state,
        final_audit=None, any_budget_exceeded=False) != RunStatus.PASSED
