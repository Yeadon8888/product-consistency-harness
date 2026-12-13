"""End-to-end & security verification tests for Builder E:
- `reporting/html_report.py` (dashboard, diffs, ΔE00 chips, sparklines, escalation, XSS safety)
- `cli.py` & `__main__.py` (all commands: doctor, init-bible, plan, inspect, run, iterate, report)
- `web/app.py` + static UI (FastAPI TestClient, agent output, read-only dashboard, path-traversal guard)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from consistency_harness.cli import cli
from consistency_harness.models import (
    ArtifactType,
    AuditDecision,
    AuditReport,
    CandidateRecord,
    ColorMetrics,
    Defect,
    DefectCategory,
    DefectCounts,
    DefectSource,
    DeterministicMetrics,
    DimensionScore,
    DimensionScores,
    EscalationReport,
    GeometryMetrics,
    IterationState,
    OcrEngine,
    OcrExpectedMatch,
    OcrHit,
    OcrMetrics,
    PartDeltaE,
    ProductBible,
    ProviderName,
    RepairLevel,
    RepairRecord,
    RunStatus,
    SampledFrameRecord,
    Severity,
    ShotIterationState,
    ShotPlan,
    ShotStatus,
    TechSpecMetrics,
    TemporalMetrics,
    VlmAuditSummary,
    VlmProviderName,
    utc_now,
)
from consistency_harness.providers.base import VideoGenRequest
from consistency_harness.providers.mock import MockProvider
from consistency_harness.reporting.html_report import (
    ReportBundle,
    generate_html_report,
    render_html_report,
)
from consistency_harness.schema_utils import validate_json_file
from consistency_harness.web.app import create_app

SHORT_SCRIPT_ZH = """镜头1：品牌定格与Logo特写（3秒）
画面：桌面静物正面展示 FLOWFIELD LUMIERE 祖母绿精华瓶，微距镜头缓缓微推聚焦瓶身 Logo。
口播：FLOWFIELD LUMIERE，一眼高级。
"""


# ---------------------------------------------------------------------------
# 1. HTML Visual Audit Report Tests (Metrics, Diffs, Escalation & XSS Safety)
# ---------------------------------------------------------------------------


def test_html_report_renders_dashboard_diffs_chips_and_escapes_xss(
    sample_product_bible: ProductBible,
    sample_shot_plan: ShotPlan,
    tmp_path: Path,
) -> None:
    """HTML report renders 5-dim scores, ΔE00 chips, OCR diffs, prompt diff, escalation & blocks XSS."""
    xss_payload = '<script>alert("xss")</script>'
    xss_attr = '" onmouseover="alert(1)'

    evil_bible = sample_product_bible.model_copy(
        update={
            "product_name": f"LUMIERE {xss_payload}",
            "brand_name": f"FLOWFIELD {xss_attr}",
        }
    )
    shot = sample_shot_plan.shots[0]
    first_txt = sample_product_bible.invariants.must_preserve_text[0]
    first_clr = sample_product_bible.invariants.color_palette[0]

    # Real frame image so base64 embedding works cleanly
    hero_path = Path(sample_product_bible.hero_front_asset.file_path)  # type: ignore[union-attr]
    now = utc_now()

    defect_v1 = Defect(
        defect_id="def_001",
        category=DefectCategory.LOGO_GARBLE,
        severity=Severity.CRITICAL,
        hard_fail=True,
        source=DefectSource.DETERMINISTIC_OCR,
        timestamp_sec=0.5,
        frame_index=1,
        bbox_norm=(0.25, 0.35, 0.50, 0.18),
        evidence_frame_path=str(hero_path),
        reference_asset_id=sample_product_bible.canonical_pack.hero_front_asset_id,
        expected=f"FLOWFIELD {xss_payload}",
        observed=f"FL0WFI3LD {xss_payload}",
        root_cause_hypothesis=f"Motion blur corrupted typography {xss_payload}",
        recommended_repair_level=RepairLevel.L2_KEYFRAME_REANCHOR,
        confidence=0.98,
    )

    audit_v1 = AuditReport(
        audit_id="audit_shot01_v1",
        run_id="run_report_test_01",
        product_id=evil_bible.product_id,
        shot_id=shot.shot_id,
        candidate_id=f"{shot.shot_id}_v1",
        artifact_type=ArtifactType.VIDEO_SHOT,
        artifact_path=str(tmp_path / "shot_01_v1.mp4"),
        audited_at=now,
        target_score=99.0,
        passed=False,
        decision=AuditDecision.FAIL_HARD_GATE,
        composite_score=82.0,
        raw_weighted_score=86.5,
        hard_fail_triggered=True,
        hard_fail_reasons=[f"LOGO_GARBLE {xss_payload}"],
        dimension_scores=DimensionScores(
            brand_logo_text=DimensionScore(score=58.0, weight=0.25, weighted_contribution=14.5, notes="Garbled OCR"),
            geometry_silhouette=DimensionScore(score=99.0, weight=0.25, weighted_contribution=24.75, notes="OK"),
            color_material=DimensionScore(score=88.0, weight=0.20, weighted_contribution=17.6, notes="DeltaE=12.4"),
            detail_zone_ownership=DimensionScore(score=96.0, weight=0.15, weighted_contribution=14.4, notes="OK"),
            temporal_stability=DimensionScore(score=99.0, weight=0.15, weighted_contribution=14.85, notes="OK"),
        ),
        deterministic_metrics=DeterministicMetrics(
            tech_spec=TechSpecMetrics(width=768, height=1344, duration_sec=4.0, fps=24.0, codec="h264", spec_passed=True),
            ocr_results=OcrMetrics(
                engine=OcrEngine.MOCK_OCR,
                frames_scanned=4,
                expected_matches=[
                    OcrExpectedMatch(
                        text_id=first_txt.text_id,
                        expected_text="FLOWFIELD",
                        best_observed_text=f"FL0WFI3LD {xss_payload}",
                        similarity=0.667,
                        matched=False,
                        worst_frame_index=1,
                    )
                ],
                forbidden_hits=[OcrHit(text=f"Veo {xss_payload}", frame_index=1, timestamp_sec=0.5)],
                hallucinated_overlay_hits=[],
                ocr_score=58.0,
            ),
            color_metrics=ColorMetrics(
                per_part_delta_e=[
                    PartDeltaE(
                        color_id=first_clr.color_id,
                        part_name=first_clr.part_name,
                        expected_hex="#1B4D3E",
                        observed_hex="#D91E85",
                        delta_e_00=64.2,
                        max_allowed=6.0,
                        passed=False,
                    )
                ],
                max_delta_e_00=64.2,
                mean_delta_e_00=64.2,
                color_passed=False,
            ),
            geometry_metrics=GeometryMetrics(measured_aspect_ratios=[0.46], max_aspect_error_pct=0.8, silhouette_iou=0.97, geometry_passed=True),
            temporal_metrics=TemporalMetrics(frames_analyzed=4, min_adjacent_ssim=0.985, mean_adjacent_ssim=0.991, temporal_passed=True),
        ),
        vlm_audit=VlmAuditSummary(provider=VlmProviderName.MOCK, model="mock-v1", rubric_version="1.0", frames_inspected=4, summary="Defect found."),
        sampled_frames=[
            SampledFrameRecord(
                frame_index=1,
                timestamp_sec=0.5,
                file_path=str(hero_path),
                ocr_texts=[f"FL0WFI3LD {xss_payload}"],
                delta_e_00=64.2,
                ssim_from_prev=0.99,
                defect_ids=["def_001"],
            )
        ],
        defects=[defect_v1],
        defect_counts=DefectCounts(critical=1, major=0, minor=0, total=1),
    )

    audit_v2 = audit_v1.model_copy(
        update={
            "audit_id": "audit_shot01_v2",
            "candidate_id": f"{shot.shot_id}_v2",
            "passed": True,
            "decision": AuditDecision.PASS,
            "composite_score": 99.7,
            "raw_weighted_score": 99.7,
            "hard_fail_triggered": False,
            "hard_fail_reasons": [],
            "defects": [],
            "defect_counts": DefectCounts(critical=0, major=0, minor=0, total=0),
            "dimension_scores": DimensionScores(
                brand_logo_text=DimensionScore(score=100.0, weight=0.25, weighted_contribution=25.0),
                geometry_silhouette=DimensionScore(score=99.6, weight=0.25, weighted_contribution=24.9),
                color_material=DimensionScore(score=99.5, weight=0.20, weighted_contribution=19.9),
                detail_zone_ownership=DimensionScore(score=99.8, weight=0.15, weighted_contribution=14.97),
                temporal_stability=DimensionScore(score=99.5, weight=0.15, weighted_contribution=14.925),
            ),
        }
    )

    repair_rec = RepairRecord(
        repair_id="rep_001",
        from_candidate_id=f"{shot.shot_id}_v1",
        to_candidate_id=f"{shot.shot_id}_v2",
        trigger_defect_ids=["def_001"],
        repair_level=RepairLevel.L2_KEYFRAME_REANCHOR,
        action_type="keyframe_logo_reanchor",
        rationale=f"Re-anchored front logo keyframe to cure {xss_payload}",
        patch_diff={"coverage_pct": 52, "note": xss_payload},
    )

    cand_v1 = CandidateRecord(
        candidate_id=f"{shot.shot_id}_v1",
        attempt_index=1,
        strategy=shot.shot_strategy,
        provider=ProviderName.MOCK,
        model="mock-video-v1",
        prompt_snapshot="Initial tabletop prompt for FLOWFIELD bottle",
        audit_id=audit_v1.audit_id,
        composite_score=82.0,
        critical_count=1,
        passed=False,
        selected_as_best=False,
        cost_cny=0.0,
    )
    cand_v2 = CandidateRecord(
        candidate_id=f"{shot.shot_id}_v2",
        attempt_index=2,
        parent_candidate_id=cand_v1.candidate_id,
        strategy=shot.shot_strategy,
        provider=ProviderName.MOCK,
        model="mock-video-v1",
        prompt_snapshot=f"Initial tabletop prompt for FLOWFIELD bottle [REPAIR_PATCH] Lock crisp logo {xss_payload}",
        repair_applied=repair_rec,
        audit_id=audit_v2.audit_id,
        composite_score=99.7,
        critical_count=0,
        passed=True,
        selected_as_best=True,
        cost_cny=0.0,
    )

    # Also test an escalated second shot to confirm escalation checklist renders safely
    shot2 = sample_shot_plan.shots[1]
    esc_state = ShotIterationState(
        shot_id=shot2.shot_id,
        status=ShotStatus.ESCALATED,
        current_attempt=1,
        max_attempts=5,
        best_candidate_id=f"{shot2.shot_id}_v1",
        best_score=91.2,
        candidates=[
            CandidateRecord(
                candidate_id=f"{shot2.shot_id}_v1",
                attempt_index=1,
                strategy=shot2.shot_strategy,
                provider=ProviderName.MOCK,
                model="mock-video-v1",
                composite_score=91.2,
                major_count=1,
                passed=False,
                selected_as_best=True,
            )
        ],
        escalation_report=EscalationReport(
            reason=f"Budget cap reached {xss_payload}",
            best_candidate_id=f"{shot2.shot_id}_v1",
            remaining_defect_ids=["def_001"],
            recommended_human_actions=[f"Verify lighting and shoot front close-up {xss_payload}"],
        ),
    )

    iter_state = IterationState(
        run_id="run_report_test_01",
        product_id=evil_bible.product_id,
        plan_id=sample_shot_plan.plan_id,
        status=RunStatus.ESCALATED_PARTIAL,
        shots=[
            ShotIterationState(
                shot_id=shot.shot_id,
                status=ShotStatus.PASSED,
                current_attempt=2,
                max_attempts=5,
                best_candidate_id=cand_v2.candidate_id,
                best_score=99.7,
                candidates=[cand_v1, cand_v2],
                repair_history=[repair_rec],
            ),
            esc_state,
        ],
    )

    bundle = ReportBundle(
        run_dir=tmp_path,
        bible=evil_bible,
        shot_plan=sample_shot_plan,
        iteration_state=iter_state,
        final_audit=audit_v2,
        candidate_audits={
            cand_v1.candidate_id: audit_v1,
            cand_v2.candidate_id: audit_v2,
        },
    )

    html_out = render_html_report(bundle, embed_images=True)

    # Core dashboard, ΔE00 swatches, OCR diff, prompt diff, SVG bbox, escalation checklist
    assert "99.70%" in html_out
    assert "#1B4D3E" in html_out
    assert "#D91E85" in html_out
    assert "64.20" in html_out
    assert "L2_KEYFRAME_REANCHOR" in html_out
    assert "diff-add" in html_out
    assert "bbox-overlay" in html_out
    assert "Escalation Action Checklist" in html_out
    assert "data:image/" in html_out

    # Strict XSS safety checks: raw injection MUST NOT exist, escaped version MUST exist
    assert '<script>alert("xss")</script>' not in html_out
    assert 'onmouseover="alert(1)' not in html_out
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_out

    # Atomic file write check
    out_file = generate_html_report(
        tmp_path,
        bible=evil_bible,
        shot_plan=sample_shot_plan,
        iteration_state=iter_state,
        final_audit=audit_v2,
        candidate_audits={cand_v1.candidate_id: audit_v1, cand_v2.candidate_id: audit_v2},
    )
    assert out_file == (tmp_path / "audit_report.html").resolve()
    assert out_file.is_file()


# ---------------------------------------------------------------------------
# 2. Click CLI & `python -m consistency_harness` E2E Tests
# ---------------------------------------------------------------------------


def test_python_module_entrypoint_help() -> None:
    """`python -m consistency_harness --help` exits 0 and advertises all 8 commands."""
    proc = subprocess.run(
        [sys.executable, "-m", "consistency_harness", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for cmd in ("doctor", "init-bible", "plan", "run", "inspect", "iterate", "report", "ui"):
        assert cmd in proc.stdout


def test_cli_doctor_is_secret_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """`doctor` checks binaries/Python/env names and NEVER prints secret values."""
    canary_secret = "sk-test-fa209dad7b"
    monkeypatch.setenv("TOKENSFACTORY_API_KEY", canary_secret)

    runner = CliRunner()
    res_text = runner.invoke(cli, ["doctor"])
    assert res_text.exit_code == 0, res_text.output
    assert "ffmpeg" in res_text.output
    assert "TOKENSFACTORY_API_KEY" in res_text.output
    assert canary_secret not in res_text.output

    res_json = runner.invoke(cli, ["doctor", "--json"])
    assert res_json.exit_code == 0, res_json.output
    assert canary_secret not in res_json.output
    payload = json.loads(res_json.output)
    assert payload["ready_for_offline"] is True
    assert "ffmpeg" in payload["binaries"]
    assert "pydantic" in payload["python"]["packages"]
    assert payload["providers"]["tokensfactory"]["configured"] is True


def test_cli_init_bible_plan_and_inspect(
    synthetic_product_assets_dir: Path,
    tmp_path: Path,
) -> None:
    """CLI `init-bible`, `plan`, and `inspect` produce schema-validated artifacts."""
    runner = CliRunner()
    bible_dir = tmp_path / "bible_run"
    res_bible = runner.invoke(
        cli,
        [
            "init-bible",
            "--assets",
            str(synthetic_product_assets_dir),
            "--product-name",
            "LUMIERE",
            "--brand",
            "FLOWFIELD",
            "--out",
            str(bible_dir),
            "--must-text",
            "LUMIERE",
        ],
    )
    assert res_bible.exit_code == 0, res_bible.output
    bible_json = bible_dir / "product_bible.json"
    assert bible_json.is_file()
    validate_json_file("product_bible", bible_json)

    script_file = tmp_path / "script.txt"
    script_file.write_text(SHORT_SCRIPT_ZH, encoding="utf-8")
    plan_json = tmp_path / "shot_plan.json"
    res_plan = runner.invoke(
        cli,
        [
            "plan",
            "--bible",
            str(bible_json),
            "--script",
            str(script_file),
            "--out",
            str(plan_json),
            "--aspect-ratio",
            "9:16",
            "--provider",
            "mock",
        ],
    )
    assert res_plan.exit_code == 0, res_plan.output
    assert plan_json.is_file()
    validate_json_file("shot_plan", plan_json)

    # Render a real mock MP4 clip and audit it via CLI `inspect`
    bible_model = ProductBible.model_validate(json.loads(bible_json.read_text(encoding="utf-8")))
    clip_path = tmp_path / "clean_clip.mp4"
    MockProvider().generate_video(
        VideoGenRequest(
            shot_id="shot_01",
            candidate_id="shot_01_v1",
            prompt="Clean tabletop hero packshot",
            duration_sec=2.0,
            aspect_ratio="9:16",
            resolution="480p",
            fps=12,
            output_path=clip_path,
            product_bible=bible_model,
            attempt_number=1,
        )
    )

    audit_json = tmp_path / "inspect_out" / "audit.json"
    res_inspect = runner.invoke(
        cli,
        [
            "inspect",
            "--bible",
            str(bible_json),
            "--video",
            str(clip_path),
            "--out",
            str(audit_json),
            "--vlm-provider",
            "mock",
        ],
    )
    assert res_inspect.exit_code == 0, res_inspect.output
    assert audit_json.is_file()
    audit_data = validate_json_file("audit_report", audit_json)
    assert audit_data["passed"] is True
    assert audit_data["composite_score"] >= 99.0


def test_cli_run_self_healing_iterate_and_report(
    synthetic_product_assets_dir: Path,
    tmp_path: Path,
) -> None:
    """CLI `run --provider mock` self-heals injected `logo_garble`, emits HTML, then `iterate` & `report` work."""
    runner = CliRunner()
    script_file = tmp_path / "script.txt"
    script_file.write_text(SHORT_SCRIPT_ZH, encoding="utf-8")
    run_dir = tmp_path / "run_cli_e2e"

    res_run = runner.invoke(
        cli,
        [
            "run",
            "--assets",
            str(synthetic_product_assets_dir),
            "--script",
            str(script_file),
            "--product-name",
            "LUMIERE",
            "--brand",
            "FLOWFIELD",
            "--out",
            str(run_dir),
            "--provider",
            "mock",
            "--target-score",
            "99.0",
            "--max-iterations",
            "5",
            "--defect-scenario",
            "shot_01=logo_garble",
        ],
    )
    assert res_run.exit_code == 0, res_run.output
    assert (run_dir / "audit_report.html").is_file()
    assert (run_dir / "final" / "assembled.mp4").is_file()

    state_data = validate_json_file("iteration_state", run_dir / "iteration_state.json")
    assert state_data["status"] == "PASSED"
    shot01 = state_data["shots"][0]
    assert shot01["status"] == "PASSED"
    assert len(shot01["candidates"]) >= 2  # v1 failed logo_garble -> v2 healed >= 99%!
    assert shot01["candidates"][0]["passed"] is False
    assert shot01["best_score"] >= 99.0
    attempts_before = len(shot01["candidates"])

    # CLI `iterate` surgically adds another candidate and refreshes HTML report
    res_iter = runner.invoke(
        cli,
        [
            "iterate",
            "--run-dir",
            str(run_dir),
            "--shot",
            "shot_01",
            "--force-level",
            "L3_TEMPORAL_ANCHOR_TIGHTEN",
            "--prompt-override",
            "Manual precision studio lock [REPAIR_PATCH]",
            "--max-extra-iterations",
            "1",
        ],
    )
    assert res_iter.exit_code == 0, res_iter.output
    updated_state = validate_json_file("iteration_state", run_dir / "iteration_state.json")
    assert len(updated_state["shots"][0]["candidates"]) > attempts_before

    # CLI `report` refreshes audit_report.html and prints crisp summary
    res_rep = runner.invoke(cli, ["report", "--run-dir", str(run_dir)])
    assert res_rep.exit_code == 0, res_rep.output
    assert "HTML Report" in res_rep.output
    html_content = (run_dir / "audit_report.html").read_text(encoding="utf-8")
    assert "FLOWFIELD" in html_content
    assert "LUMIERE" in html_content
    assert "<video controls" in html_content


def test_cli_blocks_live_provider_without_flag(
    synthetic_product_assets_dir: Path,
    tmp_path: Path,
) -> None:
    """Running a live paid provider without `--live` fails safely before any network call."""
    runner = CliRunner()
    script_file = tmp_path / "script.txt"
    script_file.write_text(SHORT_SCRIPT_ZH, encoding="utf-8")

    res = runner.invoke(
        cli,
        [
            "run",
            "--assets",
            str(synthetic_product_assets_dir),
            "--script",
            str(script_file),
            "--product-name",
            "LUMIERE",
            "--brand",
            "FLOWFIELD",
            "--out",
            str(tmp_path / "blocked_live"),
            "--provider",
            "tokensfactory",
        ],
    )
    assert res.exit_code != 0


# ---------------------------------------------------------------------------
# 3. Read-only dashboard and artifact tests (`TestClient`)
# ---------------------------------------------------------------------------


def test_dashboard_observes_agent_repairs_and_rejects_writes(
    synthetic_product_assets_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastAPI reads the results of CLI jobs. Only the agent can start or retry a shot."""
    canary_secret = "sk-test-83a60b8390"
    monkeypatch.setenv("TOKENSFACTORY_API_KEY", canary_secret)

    runs_root = tmp_path / "studio_runs"
    app = create_app(runs_dir=runs_root)
    client = TestClient(app)

    # 1. Read-only dashboard
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "商品一致性看板" in r_index.text
    assert "<form" not in r_index.text and "<input" not in r_index.text
    assert all(not ({"POST", "PUT", "DELETE", "PATCH"} & getattr(r, "methods", set())) for r in app.routes)
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    # 2. Doctor endpoint is secret-free
    r_doc = client.get("/api/doctor")
    assert r_doc.status_code == 200
    assert canary_secret not in r_doc.text
    doc_json = r_doc.json()
    assert doc_json["ready_for_offline"] is True
    assert "ffmpeg" in doc_json["binaries"]

    # 3. Methodology rules endpoint
    r_meth = client.get("/api/methodology")
    assert r_meth.status_code == 200
    meth_json = r_meth.json()
    assert meth_json["rule_count"] >= 10
    assert any(rule["rule_id"] == "METH-01" for rule in meth_json["rules"])

    # The host agent starts a run and owns the retry loop, including defect recovery.
    assert client.post("/api/runs", data={"live_confirmed": "true"}).status_code == 405
    script = tmp_path / "agent.md"
    script.write_text(SHORT_SCRIPT_ZH)
    run_id = "agent_test"
    runner = CliRunner()
    result = runner.invoke(cli, [
        "run", "--assets", str(synthetic_product_assets_dir), "--script", str(script),
        "--brand", "FLOWFIELD", "--product-name", "LUMIERE", "--out", str(runs_root / run_id),
        "--provider", "mock", "--defect-scenario", "shot_01=logo_garble",
        "--must-text", "FLOWFIELD", "--must-text", "LUMIERE",
    ])
    assert result.exit_code == 0, result.output
    created = client.get(f"/api/runs/{run_id}").json()
    assert created["progress"]["repairs"] >= 1
    assert created["progress"]["next_action"] == "verify_delivery"
    assert created["passed"] is True
    assert created["status"] == "PASSED"
    assert created["overall_score"] >= 99.0
    assert len(created["pipeline_stages"]) == 7
    assert len(created["iteration_state"]["shots"][0]["candidates"]) >= 2
    assert created["final_video_url"] is not None

    # 6. Runs listing, run detail, HTML report, bible asset & safe file serving
    r_list = client.get("/api/runs")
    assert r_list.status_code == 200
    assert any(item["dir_name"] == run_id for item in r_list.json()["runs"])

    r_detail = client.get(f"/api/runs/{run_id}")
    assert r_detail.status_code == 200
    assert r_detail.json()["run_id"] == run_id

    r_html = client.get(f"/api/runs/{run_id}/report.html")
    assert r_html.status_code == 200
    assert "FLOWFIELD" in r_html.text
    assert "LUMIERE" in r_html.text

    hero_id = created["bible"]["canonical_pack"]["hero_front_asset_id"]
    r_asset = client.get(f"/api/runs/{run_id}/bible-assets/{hero_id}")
    assert r_asset.status_code == 200
    assert len(r_asset.content) > 100

    r_file = client.get(f"/api/runs/{run_id}/files/iteration_state.json")
    assert r_file.status_code == 200
    assert r_file.json()["status"] == "PASSED"

    # 7. Strict Path Traversal Rejection (encoded .., raw escape, symlink escape, bad run_id)
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")

    r_trav1 = client.get(f"/api/runs/{run_id}/files/%2e%2e/outside_secret.txt")
    assert r_trav1.status_code == 403
    assert "TOP_SECRET_OUTSIDE" not in r_trav1.text

    r_trav2 = client.get(f"/api/runs/{run_id}/files/subdir/%2e%2e/%2e%2e/outside_secret.txt")
    assert r_trav2.status_code == 403

    symlink_path = runs_root / run_id / "evil_link.txt"
    symlink_path.symlink_to(outside_secret)
    r_sym = client.get(f"/api/runs/{run_id}/files/evil_link.txt")
    assert r_sym.status_code == 403
    assert "TOP_SECRET_OUTSIDE" not in r_sym.text

    r_bad_run = client.get("/api/runs/%2e%2e")
    assert r_bad_run.status_code in (400, 403, 404)

    # The dashboard cannot change a run. A later agent retry is visible on the next read.
    cands_before = len(created["iteration_state"]["shots"][0]["candidates"])
    state_file = runs_root / run_id / "iteration_state.json"
    prior = state_file.read_bytes()
    assert client.post(f"/api/runs/{run_id}/shots/shot_01/iterate").status_code in (404, 405)
    assert state_file.read_bytes() == prior
    retry = runner.invoke(cli, [
        "iterate", "--run-dir", str(runs_root / run_id), "--shot", "shot_01",
        "--force-level", "L3_TEMPORAL_ANCHOR_TIGHTEN", "--max-extra-iterations", "1",
    ])
    assert retry.exit_code == 0, retry.output
    iter_data = client.get(f"/api/runs/{run_id}").json()
    assert len(iter_data["iteration_state"]["shots"][0]["candidates"]) > cands_before
    assert iter_data["status"] == "PASSED"


def test_cli_and_web_dry_run_and_404_handling(
    synthetic_product_assets_dir: Path,
    tmp_path: Path,
) -> None:
    """Dry-run mode succeeds at ¥0 spend across both CLI and FastAPI, and unknown runs return 404."""
    runner = CliRunner()
    script_file = tmp_path / "script.txt"
    script_file.write_text(SHORT_SCRIPT_ZH, encoding="utf-8")
    cli_dry_dir = tmp_path / "cli_dry_run"

    res_cli = runner.invoke(
        cli,
        [
            "run",
            "--assets",
            str(synthetic_product_assets_dir),
            "--script",
            str(script_file),
            "--product-name",
            "LUMIERE",
            "--brand",
            "FLOWFIELD",
            "--out",
            str(cli_dry_dir),
            "--provider",
            "tokensfactory",
            "--allow-extra-providers",
            "--dry-run",
        ],
    )
    assert res_cli.exit_code == 0, res_cli.output
    assert (cli_dry_dir / "product_bible.json").is_file()
    assert (cli_dry_dir / "shot_plan.json").is_file()
    assert (cli_dry_dir / "audit_report.html").is_file()

    client = TestClient(create_app(runs_dir=tmp_path))
    assert client.get("/api/runs/run_nonexistent_999").status_code == 404
    dry_payload = client.get("/api/runs/cli_dry_run").json()
    assert dry_payload["iteration_state"]["config"]["dry_run"] is True
    assert dry_payload["iteration_state"]["budget"]["spent_cny"] == 0.0
    assert dry_payload["pipeline_stages"][-1]["status"] == "skipped"
    status = runner.invoke(cli, ["status", "--run-dir", str(cli_dry_dir), "--json"])
    assert status.exit_code == 0, status.output
    assert json.loads(status.output)["next_action"] == dry_payload["progress"]["next_action"]
    assert dry_payload["progress"]["dry_run"]
    assert client.post("/api/runs/cli_dry_run/shots/shot_99/iterate").status_code == 404


def test_dashboard_receipt_handoff_is_read_only(tmp_path, sample_iteration_state):
    from consistency_harness.reporting.progress import progress

    bundle = ReportBundle(run_dir=tmp_path, iteration_state=sample_iteration_state)
    ledger = tmp_path / "receipts.json"
    for status, action in (("pending", "reconcile_submission"), ("submission_unknown", "reconcile_submission"),
                           ("accepted", "track_existing_task")):
        content = json.dumps({"receipts": [{"state": status, "external_task_id": "task-fixture"}]})
        ledger.write_text(content)
        result = progress(bundle)
        assert result["next_action"] == action
        assert "task-fixture" not in json.dumps(result)
        assert ledger.read_text() == content
    ledger.write_text("{")
    assert progress(bundle)["next_action"] == "reconcile_submission"
