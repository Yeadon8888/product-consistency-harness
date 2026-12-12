"""Stage 6: Closed-Loop Per-Shot Self-Iteration Controller with Pareto Anti-Regression.

Executes `v1 -> v2 -> ... -> vK` independently for a single shot:
- Runs Stage 3 Keyframe Gate (when required or triggered by L2/L3 re-anchor).
- Runs Stage 4 Video Generation via `ProviderRegistry` with upfront budget checks.
- Runs Stage 5 Multi-Layer Consistency Inspection (`ConsistencyInspector`).
- Records `CandidateRecord`, `AuditReport`, `RepairAction`, cost ledger, and `is_regression`.
- Enforces Monotonic / Pareto Best-Candidate Retention:
  - Always updates `best_candidate` strictly when `cand.rank_key() > best.rank_key()`.
  - On regression, flags `is_regression=True`, branches next repair from `best_candidate`,
    and strictly escalates along `L1..L5` so the loop never thrashes.
- Persists schema-validated `iteration_state.json` after EVERY candidate.
- Stops immediately on `PASS >= target_score` (0 critical & 0 major) or builds a
  structured `EscalationReport` when `max_iterations` or `max_spend_cny` is exhausted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from consistency_harness.bible.masters import verify_sources
from consistency_harness.controller.review import pause_review, checked_report
from consistency_harness.planner.shot_planner import video_bindings
from consistency_harness.config import BudgetExceededError, HarnessConfig
from consistency_harness.controller.keyframe_gate import (
    resolve_reference_paths,
    run_keyframe_gate,
)
from consistency_harness.controller.repair_playbook import (
    build_escalation_report,
    plan_repair,
)
from consistency_harness.inspector.scorer import ConsistencyInspector
from consistency_harness.inspector.vlm_auditor import VLMProviderLike
from consistency_harness.methodology import MethodologyStore
from consistency_harness.models import (
    ArtifactType,
    AuditDecision,
    AuditReport,
    CandidateRecord,
    DefectCategory,
    IterationState,
    KeyframeAttempt,
    ProductBible,
    ProviderName,
    RepairAction,
    RepairLevel,
    ShotIterationState,
    ShotPlan,
    ShotSpec,
    ShotStatus,
    ShotStrategy,
    ViewRole,
    utc_now,
)
from consistency_harness.providers.base import VideoGenRequest
from consistency_harness.providers.registry import ProviderRegistry

_VIDEO_PER_SEC_EST_CNY: dict[str, float] = {
    "mock-video-v1": 0.0,
    "mock-video-v1-r2v": 0.0,
    "mock-video-v1-first-last": 0.0,
    "ffmpeg-packshot-kenburns-v1": 0.0,
    "ffmpeg-hybrid-alpha-composite-v1": 0.0,
    "minimax_h3_zm_u24": 0.05,
    "minimax_h3_zm_u08": 0.05,
    "minimax-H3-first-last": 0.13,
    "minimax-H3-fast": 0.13,
    "minimax-H3": 0.13,
    "minimax-H3-cinema": 0.23,
    "seedance2.5": 1.65,
    "seedance2.0-full": 0.60,
    "seedance2.0-933": 0.60,
    "veo3.1-components": 1.20,
    "veo3.1-fast": 0.80,
    "MiniMax-Hailuo-2.3": 0.25,
}

_VIDEO_FLAT_EST_CNY: dict[str, float] = {
    "wan3": 11.0,
    "muse-video": 0.60,
}


@dataclass
class ShotLoopResult:
    """Summary returned after running or extending the closed loop for one shot."""

    shot_id: str
    shot_state: ShotIterationState
    best_candidate: CandidateRecord | None = None
    best_audit: AuditReport | None = None
    final_shot_spec: ShotSpec | None = None
    budget_exceeded: bool = False
    split_shots: list[ShotSpec] | None = None
    split_repair_action: RepairAction | None = None
    warnings: list[str] = field(default_factory=list)


def _estimate_video_cost_cny(shot: ShotSpec) -> float:
    if shot.provider in (ProviderName.MOCK, ProviderName.LOCAL_COMPOSITE):
        return 0.0
    if shot.model in _VIDEO_FLAT_EST_CNY:
        return _VIDEO_FLAT_EST_CNY[shot.model]
    rate = _VIDEO_PER_SEC_EST_CNY.get(shot.model, 0.25)
    return round(rate * float(shot.duration_sec), 4)


def _record_budget_spend(
    iteration_state: IterationState,
    config: HarnessConfig,
    *,
    keyframe_delta: float = 0.0,
    video_delta: float = 0.0,
    audit_delta: float = 0.0,
) -> None:
    b = iteration_state.budget
    kf = round(b.keyframe_cny + max(0.0, float(keyframe_delta)), 6)
    vid = round(b.video_cny + max(0.0, float(video_delta)), 6)
    aud = round(b.audit_cny + max(0.0, float(audit_delta)), 6)
    spent = round(kf + vid + aud, 6)
    remaining = max(0.0, round(config.budget.max_total_spend_cny - spent, 6))
    iteration_state.budget = b.model_copy(
        update={
            "keyframe_cny": kf,
            "video_cny": vid,
            "audit_cny": aud,
            "spent_cny": spent,
            "remaining_cny": remaining,
        }
    )


def _resolve_vlm_for_shot(
    shot: ShotSpec,
    config: HarnessConfig,
    registry: ProviderRegistry,
) -> VLMProviderLike:
    if shot.provider == ProviderName.MOCK:
        return registry.get_vlm_provider("mock")
    if shot.provider == ProviderName.LOCAL_COMPOSITE and not config.budget.allow_live_apis:
        return registry.get_vlm_provider("mock")
    if not config.budget.allow_live_apis:
        return registry.get_vlm_provider("mock")
    return registry.get_vlm_provider("auto")


def _load_audit_report_safe(path_str: str | None) -> AuditReport | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return AuditReport.model_validate(raw)
    except (OSError, ValueError):
        return None


def _resolve_alpha_cutout_path(bible: ProductBible) -> Path | None:
    aid = bible.canonical_pack.alpha_cutout_asset_id
    if not aid:
        return None
    asset = bible.get_asset(aid)
    if asset and Path(asset.file_path).is_file():
        return Path(asset.file_path)
    return None


def _resolve_first_frame_for_local_composite(
    bible: ProductBible,
    shot: ShotSpec,
    start_kf_path: Path | None,
) -> Path | None:
    if start_kf_path is not None and start_kf_path.is_file():
        return start_kf_path
    if shot.required_views == [ViewRole.BACK]:
        backs = bible.assets_by_role(ViewRole.BACK)
        if backs and Path(backs[0].file_path).is_file():
            return Path(backs[0].file_path)
    if bible.hero_front_asset and Path(bible.hero_front_asset.file_path).is_file():
        return Path(bible.hero_front_asset.file_path)
    return None


def _video_prompt(shot: ShotSpec) -> str:
    prompt = shot.video_prompt.full_positive_prompt()
    if shot.provider != ProviderName.AUTODL:
        return prompt
    # Recompute at submission too. L2/L4 repairs can change the reference list.
    if prompt.startswith("REFERENCE BINDINGS: ") and ". SCENE: " in prompt:
        prompt = "SCENE: " + prompt.partition(". SCENE: ")[2]
    return f"REFERENCE BINDINGS: {video_bindings(shot.ref_bindings, shot.provider)}. {prompt}"


def preflight_autodl(
    bible: ProductBible, shot: ShotSpec, plan: ShotPlan, registry: ProviderRegistry | None = None,
) -> None:
    """Use the real adapter validator with placeholders before any image spend or upload."""
    from ..providers.autodl import AutoDLVideoProvider, build_autodl_video_payload

    missing = [v.value for v in shot.required_views if not bible.assets_by_role(v)]
    if missing:
        raise ValueError(f"{shot.shot_id} missing required views: {missing}")
    refs = resolve_reference_paths(bible, shot)
    if registry:
        provider = registry.get_video_provider(ProviderName.AUTODL)
        if isinstance(provider, AutoDLVideoProvider):
            if not registry.config.autodl.configured or provider.asset_host is None:
                raise ValueError("AutoDL requires credentials and a configured image staging host before keyframes.")
    build_autodl_video_payload(VideoGenRequest(
        prompt=_video_prompt(shot), negative_prompt=shot.video_prompt.negative_prompt,
        model=shot.model, strategy=shot.shot_strategy, output_path=Path("preflight.mp4"),
        duration_sec=shot.duration_sec, resolution=plan.global_spec.resolution.value,
        aspect_ratio=plan.global_spec.aspect_ratio.value,
        reference_image_urls=[f"https://example.invalid/ref-{i}" for i in range(len(refs)+1)],
        last_frame_path=Path("unsupported.png") if (
            shot.keyframe_spec.generate_end_frame or shot.shot_strategy == ShotStrategy.FIRST_LAST_FRAME_LOCK
        ) else None,
    ), base_stack=registry.config.base_stack if registry else None)


def run_shot_loop(
    *,
    bible: ProductBible,
    shot_plan: ShotPlan,
    shot: ShotSpec,
    shot_state: ShotIterationState,
    iteration_state: IterationState,
    run_dir: Path,
    config: HarnessConfig,
    registry: ProviderRegistry,
    inspector: ConsistencyInspector,
    persist_state: Callable[[], None],
    defect_scenario: str | None = None,
    methodology_store: MethodologyStore | None = None,
    force_repair_level: RepairLevel | None = None,
    prompt_override: str | None = None,
    strategy_override: ShotStrategy | None = None,
    provider_override: ProviderName | str | None = None,
    max_extra_iterations: int | None = None,
    allow_rotation_split: bool = True,
    reviewed_report: AuditReport | None = None,
    review_context: dict | None = None,
) -> ShotLoopResult:
    """Run (or resume) the Stage 3-6 closed self-iteration loop for a single shot."""
    target_score = float(config.budget.target_score)

    # Reconstruct best candidate state if resuming an already-started shot
    best_candidate: CandidateRecord | None = (
        shot_state.get_candidate(shot_state.best_candidate_id)
        if shot_state.best_candidate_id
        else None
    )
    if best_candidate is None and shot_state.candidates:
        best_candidate = max(shot_state.candidates, key=lambda c: c.rank_key())

    best_audit: AuditReport | None = (
        _load_audit_report_safe(best_candidate.audit_report_path)
        if best_candidate is not None
        else None
    )
    best_shot_spec: ShotSpec = shot.model_copy(deep=True)
    if best_candidate:
        prior_spec = iteration_state.metadata.get("best_specs", {}).get(shot.shot_id)
        if prior_spec:
            best_shot_spec = ShotSpec.model_validate(prior_spec)
    best_keyframes: tuple[Path | None, Path | None] = (
        Path(best_candidate.start_keyframe_path)
        if best_candidate and best_candidate.start_keyframe_path
        else None,
        Path(best_candidate.end_keyframe_path)
        if best_candidate and best_candidate.end_keyframe_path
        else None,
    )

    # Track historical defect categories across previous attempts for anti-loop detection
    previous_defect_categories: list[set[DefectCategory]] = []
    for prev_cand in shot_state.candidates:
        prev_audit = _load_audit_report_safe(prev_cand.audit_report_path)
        if prev_audit is not None:
            previous_defect_categories.append({d.category for d in prev_audit.defects})

    last_attempt_regressed = (
        bool(shot_state.candidates[-1].is_regression) if shot_state.candidates else False
    )

    start_attempt = shot_state.current_attempt + 1
    if max_extra_iterations is not None:
        end_attempt = min(99, shot_state.current_attempt + max(1, int(max_extra_iterations)))
        shot_state.max_attempts = max(shot_state.max_attempts, end_attempt)
    else:
        end_attempt = min(99, max(start_attempt, shot_state.max_attempts))

    warnings: list[str] = []
    budget_exceeded = False

    def _check_budget(projected_cny: float) -> None:
        config.budget.check_budget(iteration_state.budget.spent_cny, projected_cny)

    for attempt_idx in range(start_attempt, end_attempt + 1):
        is_first_loop_step = attempt_idx == start_attempt
        candidate_id = f"{shot.shot_id}_v{attempt_idx}"
        cand_dir = run_dir / "shots" / shot.shot_id / f"v{attempt_idx}"
        cand_dir.mkdir(parents=True, exist_ok=True)

        parent_candidate_id: str | None = None
        repair_action: RepairAction | None = None
        needs_kf_regen = False
        coverage_boost = 0.0

        context = review_context or {}
        resuming = is_first_loop_step and reviewed_report is not None
        resumed_video = resuming and reviewed_report.artifact_type == ArtifactType.VIDEO_SHOT
        if resuming:
            working_shot = ShotSpec.model_validate(context["shot"])
            if working_shot.shot_id != shot.shot_id or context["candidate_id"] != candidate_id:
                raise ValueError("Review does not match the current shot and attempt.")
            parent_candidate_id = context["parent"]
            if context["repair"]:
                repair_action = RepairAction.model_validate(context["repair"])
            coverage_boost = context["coverage_boost"]
            needs_kf_regen = not resumed_video
            start_kf_path = Path(context["start"]) if context.get("start") else None
            end_kf_path = Path(context["end"]) if context.get("end") else None
        elif attempt_idx == 1 and best_candidate is None:
            working_shot = best_shot_spec.model_copy(deep=True)
            # Honor optional direct overrides even if called on an unstarted shot
            if strategy_override is not None:
                working_shot = working_shot.model_copy(
                    update={"shot_strategy": ShotStrategy(strategy_override)}
                )
            if provider_override is not None:
                working_shot = working_shot.model_copy(
                    update={"provider": ProviderName(provider_override)}
                )
            if prompt_override:
                working_shot = working_shot.model_copy(
                    update={
                        "video_prompt": working_shot.video_prompt.model_copy(
                            update={"positive_prompt": prompt_override.strip()}
                        )
                    }
                )
            needs_kf_regen = (
                working_shot.provider != ProviderName.LOCAL_COMPOSITE
                and (
                    working_shot.keyframe_spec.required
                    or working_shot.shot_strategy == ShotStrategy.FIRST_LAST_FRAME_LOCK
                )
            )
            start_kf_path, end_kf_path = best_keyframes
        else:
            # Always branch repairs from Pareto-best candidate (anti-regression rule METH-10!)
            assert best_candidate is not None
            parent_candidate_id = best_candidate.candidate_id
            repair_plan = plan_repair(
                bible=bible,
                shot=best_shot_spec,
                audit_report=best_audit,
                from_candidate_id=best_candidate.candidate_id,
                to_candidate_id=candidate_id,
                from_attempt=best_candidate.attempt_index,
                to_attempt=attempt_idx,
                repair_history=shot_state.repair_history,
                previous_defect_categories=previous_defect_categories,
                previous_regressed=last_attempt_regressed,
                allow_hybrid_composite_fallback=config.budget.allow_hybrid_composite_fallback,
                force_repair_level=force_repair_level if is_first_loop_step else None,
                prompt_override=prompt_override if is_first_loop_step else None,
                strategy_override=strategy_override if is_first_loop_step else None,
                provider_override=provider_override if is_first_loop_step else None,
                methodology_store=methodology_store,
            )

            # L5 rotation split escape hatch: hand split sub-shots back to pipeline orchestrator
            if allow_rotation_split and repair_plan.split_shots:
                shot_state.repair_history.append(repair_plan.repair_action)
                shot_state.status = ShotStatus.PASSED
                shot_state.escalation_report = None
                iteration_state.updated_at = utc_now()
                persist_state()
                return ShotLoopResult(
                    shot_id=shot.shot_id,
                    shot_state=shot_state,
                    best_candidate=best_candidate,
                    best_audit=best_audit,
                    final_shot_spec=best_shot_spec,
                    budget_exceeded=False,
                    split_shots=repair_plan.split_shots,
                    split_repair_action=repair_plan.repair_action,
                    warnings=warnings,
                )

            working_shot = repair_plan.updated_shot
            repair_action = repair_plan.repair_action
            needs_kf_regen = (
                repair_plan.needs_keyframe_regen
                and working_shot.provider != ProviderName.LOCAL_COMPOSITE
            )
            coverage_boost = repair_plan.coverage_boost_pct
            start_kf_path, end_kf_path = best_keyframes

        def _pause(report: AuditReport, **extra) -> None:
            shot_state.status = ShotStatus.AWAITING_REVIEW
            pause_review(
                iteration_state, run_dir, report, shot=working_shot.model_dump(mode="json"),
                candidate_id=candidate_id, parent=parent_candidate_id, coverage_boost=coverage_boost,
                repair=repair_action.model_dump(mode="json") if repair_action else None, **extra,
            )
            persist_state()

        kf_cost_this_attempt = context["keyframe_cost"] if resumed_video else 0.0
        if working_shot.provider == ProviderName.AUTODL and not resumed_video:
            config.budget.require_live_allowed(working_shot.provider)
            if not start_kf_path:
                needs_kf_regen = True
            if not working_shot.keyframe_spec.generate_end_frame:
                end_kf_path = None
            preflight_autodl(bible, working_shot, shot_plan, registry)
        if not resumed_video:
            verify_sources(bible, shot_plan)

        # Stage 3: Pre-Video Keyframe Anchor Gate
        if needs_kf_regen:
            shot_state.status = ShotStatus.KEYFRAME_GATE
            iteration_state.updated_at = utc_now()
            persist_state()

            kf_provider = registry.get_image_provider(working_shot.keyframe_spec.keyframe_provider)
            kf_vlm = _resolve_vlm_for_shot(working_shot, config, registry)

            def _on_kf_attempt(kf_rec: KeyframeAttempt, img_c: float, aud_c: float) -> None:
                shot_state.keyframe_gate_history.append(kf_rec)
                _record_budget_spend(
                    iteration_state,
                    config,
                    keyframe_delta=img_c,
                    audit_delta=aud_c,
                )
                iteration_state.receipts = registry.ledger.to_provider_receipts()
                iteration_state.updated_at = utc_now()
                persist_state()

            try:
                kf_res = run_keyframe_gate(
                    bible=bible,
                    shot=working_shot,
                    global_spec=shot_plan.global_spec,
                    image_provider=kf_provider,
                    inspector=inspector,
                    vlm_provider=kf_vlm,
                    out_dir=cand_dir / "keyframes",
                    run_id=iteration_state.run_id,
                    max_attempts=config.budget.max_keyframe_attempts,
                    resume_history=shot_state.keyframe_gate_history if resuming else (),
                    target_score=target_score,
                    defect_scenario=defect_scenario,
                    check_budget_fn=_check_budget,
                    on_attempt_recorded=_on_kf_attempt,
                    force_regenerate=(attempt_idx > 1),
                    initial_repair_level=repair_action.repair_level if repair_action else None,
                    coverage_boost_pct=coverage_boost,
                )
            except BudgetExceededError as exc:
                budget_exceeded = True
                warnings.append(str(exc))
                shot_state.status = ShotStatus.ESCALATED
                shot_state.escalation_report = build_escalation_report(
                    reason=f"Budget cap exhausted before Stage 3 keyframe generation on {candidate_id}: {exc}",
                    best_candidate_id=best_candidate.candidate_id if best_candidate else None,
                    best_audit=best_audit,
                    shot=best_shot_spec,
                )
                iteration_state.updated_at = utc_now()
                persist_state()
                break

            start_kf_path = kf_res.start_keyframe_path
            end_kf_path = kf_res.end_keyframe_path
            kf_cost_this_attempt = kf_res.total_cost_cny
            if kf_res.warning:
                warnings.append(kf_res.warning)
            if kf_res.pending_review:
                _pause(kf_res.pending_review)
                break
            if not kf_res.passed or not start_kf_path:
                shot_state.status = ShotStatus.ESCALATED
                shot_state.escalation_report = build_escalation_report(
                    reason=kf_res.warning or "Keyframe gate blocked video generation.",
                    best_candidate_id=best_candidate.candidate_id if best_candidate else None,
                    best_audit=kf_res.end_audit or kf_res.start_audit,
                    shot=working_shot,
                )
                iteration_state.updated_at = utc_now()
                persist_state()
                break

        if resumed_video:
            audit_report = reviewed_report
            video_path = Path(audit_report.artifact_path)
            video_provider_name = ProviderName(context["provider"])
            video_model = context["model"]
            video_cost = context["video_cost"]
        else:
            # Stage 4: Pre-Video Budget Check & Video Generation
            est_video_cost = _estimate_video_cost_cny(working_shot)
            if est_video_cost > 0.0:
                try:
                    _check_budget(est_video_cost)
                except BudgetExceededError as exc:
                    budget_exceeded = True
                    warnings.append(str(exc))
                    shot_state.status = ShotStatus.ESCALATED
                    shot_state.escalation_report = build_escalation_report(
                        reason=f"Budget cap exhausted before Stage 4 video generation on {candidate_id}: {exc}",
                        best_candidate_id=best_candidate.candidate_id if best_candidate else None,
                        best_audit=best_audit,
                        shot=best_shot_spec,
                    )
                    iteration_state.updated_at = utc_now()
                    persist_state()
                    break

            shot_state.status = ShotStatus.GENERATING
            iteration_state.updated_at = utc_now()
            persist_state()

            verify_sources(bible, shot_plan)
            if working_shot.provider == ProviderName.AUTODL:
                for anchor in (start_kf_path, end_kf_path):
                    if anchor:
                        receipt = next((k for k in shot_state.keyframe_gate_history
                                        if k.image_path == str(anchor) and k.passed), None)
                        if not receipt or not checked_report(Path(receipt.audit_report_path), bible, anchor).passed:
                            raise ValueError("Cannot reuse an unverified keyframe.")
            video_provider = registry.get_video_provider(working_shot.provider)
            ref_paths = resolve_reference_paths(bible, working_shot)
            alpha_path = _resolve_alpha_cutout_path(bible)
            first_frame_for_vid = (
                _resolve_first_frame_for_local_composite(bible, working_shot, start_kf_path)
                if working_shot.provider == ProviderName.LOCAL_COMPOSITE
                else start_kf_path
            )

            vid_out_path = cand_dir / f"{candidate_id}.mp4"
            vid_req = VideoGenRequest(
                prompt=_video_prompt(working_shot),
                output_path=vid_out_path,
                model=working_shot.model,
                negative_prompt=working_shot.video_prompt.negative_prompt,
                strategy=working_shot.shot_strategy,
                duration_sec=working_shot.duration_sec,
                aspect_ratio=shot_plan.global_spec.aspect_ratio.value,
                resolution=shot_plan.global_spec.resolution.value,
                fps=shot_plan.global_spec.fps,
                camera_motion=working_shot.camera_motion,
                motion_amplitude=working_shot.motion_amplitude,
                first_frame_path=first_frame_for_vid,
                last_frame_path=end_kf_path,
                reference_image_paths=ref_paths,
                alpha_cutout_path=alpha_path,
                watermark=False,
                fast_mode=config.fast_mode,
                product_bible=bible,
                shot=working_shot,
                shot_id=working_shot.shot_id,
                candidate_id=candidate_id,
                attempt_number=attempt_idx,
                repair_level=repair_action.repair_level if repair_action else None,
                defect_scenario=defect_scenario,
            )

            try:
                vid_res = video_provider.generate_video(vid_req)
            except BudgetExceededError as exc:
                budget_exceeded = True
                warnings.append(str(exc))
                shot_state.status = ShotStatus.ESCALATED
                shot_state.escalation_report = build_escalation_report(
                    reason=f"Provider budget guard blocked video generation on {candidate_id}: {exc}",
                    best_candidate_id=best_candidate.candidate_id if best_candidate else None,
                    best_audit=best_audit,
                    shot=best_shot_spec,
                )
                iteration_state.updated_at = utc_now()
                persist_state()
                break

            _record_budget_spend(iteration_state, config, video_delta=vid_res.cost_cny)
            iteration_state.receipts = registry.ledger.to_provider_receipts()

            # Stage 5: Multi-Layer Consistency Inspection
            shot_state.status = ShotStatus.AUDITING
            iteration_state.updated_at = utc_now()
            persist_state()

            vlm_provider = _resolve_vlm_for_shot(working_shot, config, registry)
            audit_report = inspector.inspect_video(
                bible=bible,
                shot=working_shot,
                video_path=vid_res.video_path,
                out_dir=cand_dir,
                vlm_provider=vlm_provider,
                run_id=iteration_state.run_id,
                candidate_id=candidate_id,
                attempt=attempt_idx,
                target_score=target_score,
            )
            _record_budget_spend(iteration_state, config, audit_delta=audit_report.audit_cost_cny)
            iteration_state.receipts = registry.ledger.to_provider_receipts()

            video_path = vid_res.video_path
            video_provider_name = vid_res.provider
            video_model = vid_res.model
            video_cost = vid_res.cost_cny
            if audit_report.decision == AuditDecision.NEEDS_AGENT_VLM_REVIEW:
                _pause(audit_report, video_cost=video_cost, provider=video_provider_name.value,
                       model=video_model, keyframe_cost=kf_cost_this_attempt,
                       start=str(start_kf_path) if start_kf_path else None,
                       end=str(end_kf_path) if end_kf_path else None)
                break

        # Stage 6: Candidate Recording & Monotonic/Pareto Best-Candidate Selection
        candidate_cost = round(
            float(kf_cost_this_attempt)
            + float(video_cost)
            + float(audit_report.audit_cost_cny),
            6,
        )
        candidate = CandidateRecord(
            candidate_id=candidate_id,
            attempt_index=attempt_idx,
            parent_candidate_id=parent_candidate_id,
            strategy=working_shot.shot_strategy,
            provider=video_provider_name,
            model=video_model,
            start_keyframe_path=str(start_kf_path) if start_kf_path else None,
            end_keyframe_path=str(end_kf_path) if end_kf_path else None,
            video_path=str(video_path),
            prompt_snapshot=_video_prompt(working_shot),
            repair_applied=repair_action,
            audit_id=audit_report.audit_id,
            audit_report_path=str(cand_dir / "audit_report.json"),
            composite_score=audit_report.composite_score,
            critical_count=audit_report.defect_counts.critical,
            major_count=audit_report.defect_counts.major,
            minor_count=audit_report.defect_counts.minor,
            passed=audit_report.passed,
            is_regression=False,
            selected_as_best=False,
            cost_cny=candidate_cost,
            created_at=utc_now(),
        )

        if best_candidate is None or candidate.rank_key() > best_candidate.rank_key():
            # Strictly better on Pareto rank -> promote as new best
            for prev in shot_state.candidates:
                if prev.selected_as_best:
                    prev.selected_as_best = False
            candidate.selected_as_best = True
            best_candidate = candidate
            best_shot_spec = working_shot
            iteration_state.metadata.setdefault("best_specs", {})[shot.shot_id] = working_shot.model_dump(mode="json")
            best_audit = audit_report
            best_keyframes = (start_kf_path, end_kf_path)
            shot_state.best_candidate_id = candidate.candidate_id
            shot_state.best_score = candidate.composite_score
            shot_state.best_critical_count = candidate.critical_count
            shot_state.best_major_count = candidate.major_count
            last_attempt_regressed = False
        else:
            if candidate.rank_key() < best_candidate.rank_key():
                candidate.is_regression = True
                last_attempt_regressed = True
            else:
                last_attempt_regressed = False

        shot_state.candidates.append(candidate)
        if repair_action is not None:
            shot_state.repair_history.append(repair_action)
        shot_state.current_attempt = attempt_idx
        previous_defect_categories.append({d.category for d in audit_report.defects})

        # Evaluate stopping criteria
        if candidate.passed:
            shot_state.status = ShotStatus.PASSED
            shot_state.escalation_report = None
            iteration_state.updated_at = utc_now()
            persist_state()
            break

        if attempt_idx >= end_attempt:
            # Retain PASSED if an earlier candidate had already passed (e.g. manual iterate_shot regressed)
            if best_candidate is not None and best_candidate.passed:
                shot_state.status = ShotStatus.PASSED
                shot_state.escalation_report = None
            else:
                shot_state.status = ShotStatus.ESCALATED
                shot_state.escalation_report = build_escalation_report(
                    reason=(
                        f"Exhausted {shot_state.current_attempt}/{shot_state.max_attempts} iteration(s) "
                        f"on {shot.shot_id} without reaching target score >= {target_score:.1f} "
                        f"(best={shot_state.best_score:.2f}, critical={shot_state.best_critical_count}, "
                        f"major={shot_state.best_major_count})."
                    ),
                    best_candidate_id=best_candidate.candidate_id if best_candidate else None,
                    best_audit=best_audit,
                    shot=best_shot_spec,
                )
            iteration_state.updated_at = utc_now()
            persist_state()
            break

        shot_state.status = ShotStatus.REPAIRING
        iteration_state.updated_at = utc_now()
        persist_state()

    return ShotLoopResult(
        shot_id=shot.shot_id,
        shot_state=shot_state,
        best_candidate=best_candidate,
        best_audit=best_audit,
        final_shot_spec=best_shot_spec,
        budget_exceeded=budget_exceeded,
        warnings=warnings,
    )


__all__ = [
    "ShotLoopResult",
    "run_shot_loop",
]
