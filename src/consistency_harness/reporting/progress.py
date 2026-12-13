"""Read-only handoff shared by the agent CLI and the local dashboard."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..models import RunStatus, ShotStatus
from .html_report import ReportBundle


def _receipt_states(bundle: ReportBundle) -> set[str]:
    # The ledger is persisted before polling, even when the producer later crashes.
    ledger = bundle.run_dir / "receipts.json" if bundle.run_dir else None
    if ledger and ledger.is_file():
        try:
            records = json.loads(ledger.read_text(encoding="utf-8"))["receipts"]
            return {entry["state"] for entry in records}
        except (OSError, ValueError, KeyError, TypeError):
            return {"submission_unknown"}
    return {r.state.value for r in bundle.iteration_state.receipts} if bundle.iteration_state else set()


def progress(bundle: ReportBundle) -> dict[str, Any]:
    """Describe persisted work without starting jobs, changing state or inferring authorization."""
    state, plan = bundle.iteration_state, bundle.shot_plan
    meta = plan.metadata if plan else {}
    pending = state.metadata.get("pending_review") if state else None
    shots = state.shots if state else []
    dry = bool(state and state.config.dry_run and state.status == RunStatus.INITIALIZED)
    missing = meta.get("missing_views") or {}
    issues = meta.get("route_issues") or {}
    review = None
    if pending:
        review = {k: pending.get(k) for k in ("audit_id", "shot_id", "stage")}
        try:
            verdict = json.loads(Path(pending["path"]).read_text(encoding="utf-8"))
            applied = (verdict.get("audit_id") == pending.get("audit_id")
                       and verdict.get("metadata", {}).get("verdict_applied_at"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            applied = False
        review["verdict_recorded"] = bool(applied)

    active = [s.shot_id for s in shots if s.status in {
        ShotStatus.KEYFRAME_GATE, ShotStatus.GENERATING, ShotStatus.AUDITING,
        ShotStatus.REPAIRING, ShotStatus.AWAITING_REVIEW,
    }]
    blocked = [s.shot_id for s in shots if s.status in {ShotStatus.FAILED, ShotStatus.ESCALATED}]
    receipt_states = _receipt_states(bundle)
    if "submission_unknown" in receipt_states or "pending" in receipt_states:
        action = "reconcile_submission"
    elif "accepted" in receipt_states:
        action = "track_existing_task"
    elif review:
        action = "resume" if review["verdict_recorded"] else "independent_review"
    elif state and state.status == RunStatus.PASSED:
        action = "verify_delivery"
    elif state and state.status == RunStatus.BUDGET_EXCEEDED:
        action = "budget_stop"
    elif state and state.status == RunStatus.CANCELLED:
        action = "stopped"
    elif missing or issues:
        action = "resolve_inputs"
    elif dry:
        action = "review_estimate" if plan and plan.cost_estimate.within_budget else "revise_plan"
    elif state and state.status == RunStatus.RUNNING:
        action = "monitor"
    elif blocked:
        action = "inspect_failed_shots"
    elif state and state.status in {RunStatus.FAILED, RunStatus.ESCALATED_PARTIAL}:
        action = "inspect_final"
    else:
        action = "check_plan"
    return {
        "next_action": action, "dry_run": dry,
        "provider": state.metadata.get("provider") if state else None,
        "profile": (meta.get("model_route") or {}).get("profile"),
        "fast_mode": bool(meta.get("fast_mode")), "review": review,
        "active_shots": active, "blocked_shots": blocked,
        "missing_views": missing, "route_issues": issues,
        "estimate_cny": plan.cost_estimate.total_cny if plan else None,
        "within_budget": plan.cost_estimate.within_budget if plan else None,
        "repairs": sum(len(s.repair_history) for s in shots),
        "shot_count": len(shots), "passed_shots": sum(s.status == ShotStatus.PASSED for s in shots),
        "spent_cny": state.budget.spent_cny if state else 0,
        "budget_cap_cny": state.config.max_total_spend_cny if state else None,
    }
