"""Read-only delivery check. No generation, automatic approval or manifest repair."""
from __future__ import annotations

from pathlib import Path

from ..bible.masters import verify_sources
from ..models import (
    ArtifactType, AuditDecision, AuditReport, IterationState, ProductBible, ProviderName,
    RunStatus, ShotPlan, ShotStatus,
)
from ..schema_utils import validate_json_file
from .review import checked_report


def verify_delivery(root: Path) -> dict:
    """Walk all active source → anchor → shot → assembly references before handoff."""
    bible = ProductBible.model_validate(validate_json_file("product_bible", root / "product_bible.json"))
    plan = ShotPlan.model_validate(validate_json_file("shot_plan", root / "shot_plan.json"))
    state = IterationState.model_validate(validate_json_file("iteration_state", root / "iteration_state.json"))
    if (state.status != RunStatus.PASSED or state.metadata.get("pending_review")
            or not state.assembly or not state.assembly.passed
            or state.product_id != bible.product_id or state.plan_id != plan.plan_id):
        raise ValueError("Run is incomplete or does not match its plan.")
    verify_sources(bible, plan)

    def approved(path: str | None, artifact: str | None, kind: ArtifactType, shot_id=None) -> AuditReport:
        if not path or not artifact:
            raise ValueError(f"Missing {kind.value} evidence for {shot_id or 'assembly'}.")
        report = checked_report(Path(path), bible, Path(artifact))
        if (not report.passed or report.decision != AuditDecision.PASS
                or report.composite_score < max(99, state.config.target_score, report.target_score)
                or report.defect_counts.critical or report.defect_counts.major or report.hard_fail_triggered
                or report.run_id != state.run_id or report.shot_id != shot_id or report.artifact_type != kind):
            raise ValueError(f"Unapproved {kind.value} for {shot_id or 'assembly'}.")
        return report

    replaced = set(state.metadata.get("split_replaced_shots") or [])
    active = [shot.shot_id for shot in plan.shots if shot.shot_id not in replaced]
    if not active or set(active) != {s.shot_id for s in state.shots} - replaced:
        raise ValueError("Active shots do not match the run.")
    mock = False
    for shot_id in active:
        shot = state.get_shot_state(shot_id)
        if not shot or shot.status != ShotStatus.PASSED or not shot.best_candidate_id:
            raise ValueError(f"Missing approved candidate for {shot_id}.")
        best = shot.get_candidate(shot.best_candidate_id)
        if not best or not best.passed:
            raise ValueError(f"Unapproved candidate for {shot_id}.")
        mock |= best.provider == ProviderName.MOCK
        if best.provider == ProviderName.AUTODL and not best.start_keyframe_path:
            raise ValueError(f"Missing opening anchor for {shot_id}.")
        for anchor in (best.start_keyframe_path, best.end_keyframe_path):
            if not anchor:
                continue
            record = next((r for r in shot.keyframe_gate_history if r.image_path == anchor and r.passed), None)
            if not record:
                raise ValueError(f"Missing approval record for {shot_id} anchor.")
            approved(record.audit_report_path, anchor, ArtifactType.KEYFRAME, shot_id)
        report = approved(best.audit_report_path, best.video_path, ArtifactType.VIDEO_SHOT, shot_id)
        if report.audit_id != best.audit_id or report.candidate_id != best.candidate_id:
            raise ValueError(f"Wrong candidate audit for {shot_id}.")
    final = approved(state.assembly.final_audit_report_path, state.assembly.assembled_video_path,
                     ArtifactType.ASSEMBLED_VIDEO)
    return {
        "verified_shots": active,
        "includes_mock_video": mock,
        "reviewed_masters": bool(bible.metadata.get("master_lock_sha256")),
        "final_sha256": final.metadata["artifact_sha256"],
        "final_score": final.composite_score,
    }
