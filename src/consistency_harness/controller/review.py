"""Persist review boundaries without treating a pending audit as a failed generation."""
from __future__ import annotations

from pathlib import Path

from ..bible.reference_pack import compute_file_sha256
from ..models import AuditDecision, AuditReport, IterationState, ProductBible, RunStatus, utc_now


def pause_review(state: IterationState, run_dir: Path, report: AuditReport, **context) -> None:
    deterministic = Path(report.metadata["deterministic_report_path"])
    state.metadata["pending_review"] = {
        "audit_id": report.audit_id,
        "shot_id": report.shot_id,
        "stage": report.artifact_type.value,
        "path": str(deterministic.with_name("audit_report.json")),
        "deterministic_sha256": compute_file_sha256(deterministic),
        "plan_sha256": compute_file_sha256(run_dir / "shot_plan.json"),
        "bible_sha256": compute_file_sha256(run_dir / "product_bible.json"),
        "artifact_sha256": report.metadata["artifact_sha256"],
        "context": context,
    }
    state.status = RunStatus.AWAITING_REVIEW
    state.finished_at = None
    state.updated_at = utc_now()


def checked_report(path: Path, bible: ProductBible, artifact: Path) -> AuditReport:
    report = AuditReport.model_validate_json(path.read_bytes())
    if (report.decision == AuditDecision.NEEDS_AGENT_VLM_REVIEW
            or report.metadata.get("review_status") != "FINALIZED"):
        raise ValueError(f"Independent review still pending. Apply the verdict to {path}.")
    if (report.product_id != bible.product_id
            or report.metadata.get("manifest_sha256") != bible.canonical_pack.manifest_sha256
            or report.metadata.get("master_lock_sha256") != bible.metadata.get("master_lock_sha256")
            or Path(report.artifact_path).resolve() != artifact.resolve()
            or compute_file_sha256(artifact) != report.metadata.get("artifact_sha256")):
        raise ValueError("Artifact or its references changed since inspection.")
    if report.metadata.get("verdict_applied_at"):
        from ..inspector.scorer import apply_vlm_verdict

        replay = apply_vlm_verdict(path.with_name("deterministic_report.json"),
                                   report.metadata.get("review_evidence"), bible=bible)
        if any(getattr(replay, key) != getattr(report, key) for key in (
            "audit_id", "passed", "decision", "composite_score", "hard_fail_triggered", "defect_counts",
        )):
            raise ValueError("Merged result differs from recorded independent review.")
    return report


def read_review(state: IterationState, run_dir: Path, bible: ProductBible) -> AuditReport:
    pending = state.metadata.get("pending_review")
    if not pending or state.status != RunStatus.AWAITING_REVIEW:
        raise ValueError("No paused review in this run.")
    path = Path(pending["path"])
    original = path.with_name("deterministic_report.json")
    if (compute_file_sha256(run_dir / "shot_plan.json") != pending["plan_sha256"]
            or compute_file_sha256(run_dir / "product_bible.json") != pending["bible_sha256"]
            or compute_file_sha256(original) != pending["deterministic_sha256"]):
        raise ValueError("Plan, Bible or deterministic evidence changed while paused.")
    base = AuditReport.model_validate_json(original.read_bytes())
    report = checked_report(path, bible, Path(base.artifact_path))
    if (report.audit_id != pending["audit_id"] or report.run_id != state.run_id
            or report.metadata.get("artifact_sha256") != pending["artifact_sha256"]
            or report.candidate_id != base.candidate_id or report.artifact_type != base.artifact_type
            or report.shot_id != base.shot_id or not report.metadata.get("verdict_applied_at")
            or not report.metadata.get("reviewed_frame_indices")
            or (base.hard_fail_triggered and not report.hard_fail_triggered)):
        raise ValueError("Review does not match the pending audit.")
    return report
