"""End-to-End 7-Stage Product Consistency Video Harness Orchestrator (`HarnessPipeline`).

Coordinates:
- Stage 1: Product Bible extraction & Gate G1 (`product_bible.json`)
- Stage 2: Consistency-aware script-to-shot planning (`shot_plan.json`)
- Stages 3-6: Per-shot closed-loop keyframe gate, video gen, multi-layer audit &
  Pareto self-iteration (`iteration_state.json`, `shots/<shot_id>/v<N>/`)
- Stage 7: FFmpeg final assembly & whole-video consistency audit
  (`final/assembled.mp4`, `final/audit_report.json`)

Also supports surgical post-run single-shot re-iteration (`iterate_shot`) with
automatic re-assembly and state persistence.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from consistency_harness.assembly.composer import ClipSpec, compose_video
from consistency_harness.bible.extractor import extract_product_bible
from consistency_harness.config import HarnessConfig
from consistency_harness.bible.masters import verify_sources
from consistency_harness.controller.loop import preflight_autodl, run_shot_loop
from consistency_harness.controller.review import checked_report, pause_review, read_review
from consistency_harness.inspector.scorer import ConsistencyInspector
from consistency_harness.inspector.vlm_auditor import VLMProviderLike
from consistency_harness.methodology import MethodologyStore, load_methodology
from consistency_harness.models import (
    AspectRatio,
    AssemblyState,
    ArtifactType,
    AuditDecision,
    AuditReport,
    BudgetState,
    IterationState,
    ProductBible,
    ProviderName,
    RepairLevel,
    RunStatus,
    ShotIterationState,
    ShotPlan,
    ShotSpec,
    ShotStatus,
    ShotStrategy,
    utc_now,
)
from consistency_harness.planner.shot_planner import plan_shots
from consistency_harness.providers.mock import MockProvider
from consistency_harness.providers.registry import ProviderRegistry
from consistency_harness.schema_utils import dump_validated_json, validate_json_file

_RUN_ID_RE = re.compile(r"^run_[a-zA-Z0-9_-]{3,63}$")


@dataclass
class RunResult:
    """Public return contract for `HarnessPipeline.run(...)`."""

    run_dir: Path
    bible: ProductBible
    shot_plan: ShotPlan
    iteration_state: IterationState
    final_video_path: Path | None
    final_audit_report: AuditReport | None
    status: str
    passed: bool


def _make_run_id(run_dir: Path) -> str:
    raw = re.sub(r"[^a-zA-Z0-9_-]+", "_", run_dir.name).strip("_")
    if _RUN_ID_RE.match(raw):
        return raw
    suffix = raw[4:] if raw.startswith("run_") else raw
    suffix = suffix.strip("_")
    if len(suffix) < 3:
        digest = hashlib.sha256(str(run_dir.resolve()).encode("utf-8")).hexdigest()[:8]
        suffix = f"{suffix}_{digest}" if suffix else digest
    candidate = f"run_{suffix}"[:67]
    if not _RUN_ID_RE.match(candidate):
        digest = hashlib.sha256(str(run_dir.resolve()).encode("utf-8")).hexdigest()[:10]
        return f"run_{digest}"
    return candidate


def _normalize_defect_scenarios(
    defect_scenarios: dict[str, str] | None,
) -> tuple[str, dict[str, str]]:
    if not defect_scenarios:
        return ("none", {})
    default_scen = "none"
    per_shot: dict[str, str] = {}
    for k, v in defect_scenarios.items():
        key = str(k).strip()
        val = str(v).strip().lower()
        if not val:
            continue
        if key in ("*", "default", "all"):
            default_scen = val
        else:
            per_shot[key] = val
    return (default_scen, per_shot)


def _resolve_shot_defect_scenario(
    shot_id: str,
    default_scenario: str,
    per_shot_scenarios: dict[str, str],
) -> str | None:
    scen = per_shot_scenarios.get(shot_id) or default_scenario
    return None if scen == "none" else scen


def _resolve_final_vlm_provider(
    provider: str,
    config: HarnessConfig,
    registry: ProviderRegistry,
) -> VLMProviderLike:
    norm = (provider or "mock").strip().lower()
    if norm in (ProviderName.MOCK.value, ProviderName.LOCAL_COMPOSITE.value):
        return registry.get_vlm_provider("mock")
    if not config.budget.allow_live_apis:
        return registry.get_vlm_provider("mock")
    return registry.get_vlm_provider("auto")


class HarnessPipeline:
    """End-to-end Product Consistency Video Harness orchestrator."""

    def __init__(
        self,
        config: HarnessConfig | None = None,
        registry: ProviderRegistry | None = None,
        inspector: ConsistencyInspector | None = None,
    ) -> None:
        self.config: HarnessConfig = config or HarnessConfig.load()
        self._custom_registry: ProviderRegistry | None = registry
        self.registry: ProviderRegistry = registry or ProviderRegistry(self.config)
        self.inspector: ConsistencyInspector = inspector or ConsistencyInspector(
            target_score=self.config.budget.target_score
        )
        self.methodology_store: MethodologyStore = load_methodology(
            rules_path=self.config.paths.methodology_rules_path
        )

    def _build_run_config(
        self,
        *,
        target_score: float,
        max_iterations: int,
        max_spend_cny: float | None,
        dry_run: bool,
        fast_mode: bool | None = None,
        allow_extra_providers: bool | None = None,
    ) -> HarnessConfig:
        budget_update: dict[str, Any] = {
            "target_score": float(target_score),
            "max_iterations_per_shot": int(max_iterations),
            "dry_run": bool(dry_run),
        }
        if max_spend_cny is not None:
            budget_update["max_total_spend_cny"] = float(max_spend_cny)
        eff_fast = self.config.fast_mode if fast_mode is None else bool(fast_mode)
        eff_extra = (
            self.config.allow_extra_providers
            if allow_extra_providers is None
            else bool(allow_extra_providers)
        )
        return self.config.model_copy(
            update={
                "budget": self.config.budget.model_copy(update=budget_update),
                "fast_mode": eff_fast,
                "allow_extra_providers": eff_extra,
                "autodl": self.config.autodl.model_copy(update={"fast_mode": eff_fast}),
            }
        )

    def _build_run_registry(
        self,
        run_config: HarnessConfig,
        run_dir: Path,
        defect_scenarios: dict[str, str] | None,
    ) -> ProviderRegistry:
        default_scen, per_shot = _normalize_defect_scenarios(defect_scenarios)
        if self._custom_registry is not None:
            # Keep custom injected registry (e.g. custom MockProvider in tests)
            self._custom_registry.config = run_config
            if defect_scenarios:
                self._custom_registry._mock.defect_scenario = default_scen
                self._custom_registry._mock.shot_scenarios.update(per_shot)
            return self._custom_registry

        mock_provider = MockProvider(
            defect_scenario=default_scen,
            shot_scenarios=per_shot,
        )
        return ProviderRegistry(
            run_config,
            ledger_path=run_dir / "receipts.json",
            mock_provider=mock_provider,
        )

    def _persist_iteration_state(self, state: IterationState, run_dir: Path) -> Path:
        return dump_validated_json(
            state,
            run_dir / "iteration_state.json",
            schema_name="iteration_state",
        )

    def _assemble_and_audit_final(
        self,
        *,
        bible: ProductBible,
        shot_plan: ShotPlan,
        iteration_state: IterationState,
        run_dir: Path,
        run_config: HarnessConfig,
        registry: ProviderRegistry,
        provider_label: str,
        target_score: float,
        preserve_html_report_path: str | None = None,
    ) -> tuple[Path | None, AuditReport | None]:
        verify_sources(bible, shot_plan)
        iteration_state.assembly = None
        replaced_ids = set(iteration_state.metadata.get("split_replaced_shots") or [])
        clips: list[ClipSpec] = []

        # Order active shots by shot_plan sequence order
        ordered_shots = sorted(shot_plan.shots, key=lambda s: (s.sequence_index, s.shot_id))
        for shot in ordered_shots:
            if shot.shot_id in replaced_ids:
                continue
            s_state = iteration_state.get_shot_state(shot.shot_id)
            if s_state is None or not s_state.best_candidate_id:
                continue
            best_cand = s_state.get_candidate(s_state.best_candidate_id)
            if best_cand is None or not best_cand.video_path:
                continue
            vpath = Path(best_cand.video_path)
            if vpath.is_file():
                report = checked_report(Path(best_cand.audit_report_path), bible, vpath)
                if report.audit_id != best_cand.audit_id or report.passed != best_cand.passed:
                    raise ValueError(f"Candidate approval changed for {shot.shot_id}.")
                clips.append(
                    ClipSpec(
                        video_path=vpath,
                        shot_id=shot.shot_id,
                        subtitle_text=shot.post_subtitle_text,
                    )
                )

        if not clips or len(clips) != sum(s.shot_id not in replaced_ids for s in ordered_shots):
            return (None, None)

        final_dir = run_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        assembled_path = final_dir / "assembled.mp4"

        compose_video(
            clips,
            assembled_path,
            aspect_ratio=shot_plan.global_spec.aspect_ratio.value,
            resolution=shot_plan.global_spec.resolution.value,
            fps=shot_plan.global_spec.fps,
            burn_subtitles=False,
        )

        final_vlm = _resolve_final_vlm_provider(provider_label, run_config, registry)
        final_audit = self.inspector.inspect_assembled_video(
            bible=bible,
            video_path=assembled_path,
            out_dir=final_dir,
            vlm_provider=final_vlm,
            run_id=iteration_state.run_id,
            target_score=target_score,
        )

        final_audit_path = final_dir / "audit_report.json"
        if not final_audit_path.is_file():
            dump_validated_json(final_audit, final_audit_path, schema_name="audit_report")

        # Account for any final audit VLM cost
        if final_audit.audit_cost_cny > 0.0:
            b = iteration_state.budget
            new_audit = round(b.audit_cny + float(final_audit.audit_cost_cny), 6)
            new_spent = round(b.keyframe_cny + b.video_cny + new_audit, 6)
            new_rem = max(0.0, round(run_config.budget.max_total_spend_cny - new_spent, 6))
            iteration_state.budget = b.model_copy(
                update={
                    "audit_cny": new_audit,
                    "spent_cny": new_spent,
                    "remaining_cny": new_rem,
                }
            )

        iteration_state.assembly = AssemblyState(
            assembled_video_path=str(assembled_path),
            final_audit_report_path=str(final_audit_path),
            html_report_path=preserve_html_report_path,
            final_score=final_audit.composite_score,
            passed=final_audit.passed,
            assembled_at=utc_now(),
        )
        if final_audit.decision == AuditDecision.NEEDS_AGENT_VLM_REVIEW:
            pause_review(iteration_state, run_dir, final_audit)
        return (assembled_path, final_audit)

    def _compute_run_status(
        self,
        *,
        iteration_state: IterationState,
        final_audit: AuditReport | None,
        any_budget_exceeded: bool,
    ) -> RunStatus:
        replaced_ids = set(iteration_state.metadata.get("split_replaced_shots") or [])
        active_shots = [s for s in iteration_state.shots if s.shot_id not in replaced_ids]
        if iteration_state.metadata.get("pending_review"):
            return RunStatus.AWAITING_REVIEW
        if not active_shots:
            return RunStatus.FAILED

        all_shots_passed = all(s.status == ShotStatus.PASSED for s in active_shots)
        any_candidate = any(bool(s.candidates) for s in active_shots)

        if any_budget_exceeded and not all_shots_passed:
            return RunStatus.BUDGET_EXCEEDED
        if (all_shots_passed and final_audit and final_audit.passed and iteration_state.assembly
                and iteration_state.assembly.passed and Path(final_audit.artifact_path).is_file()
                and iteration_state.assembly.assembled_video_path == final_audit.artifact_path):
            return RunStatus.PASSED
        if any_candidate:
            return RunStatus.ESCALATED_PARTIAL
        return RunStatus.FAILED

    def run(
        self,
        assets_dir: Path,
        script_text: str,
        run_dir: Path,
        *,
        product_name: str,
        brand: str,
        provider: str = "mock",
        target_score: float = 99.0,
        max_iterations: int = 5,
        max_spend_cny: float | None = None,
        dry_run: bool = False,
        defect_scenarios: dict[str, str] | None = None,
        must_preserve_text: list[str] | None = None,
        forbidden_text: list[str] | None = None,
        aspect_ratio: str = "9:16",
        fast_mode: bool | None = None,
        allow_extra_providers: bool | None = None,
    ) -> RunResult:
        """Execute the full 7-stage Product Consistency Video Harness pipeline."""
        src_assets = Path(assets_dir).resolve()
        out_run_dir = Path(run_dir).resolve()
        out_run_dir.mkdir(parents=True, exist_ok=True)

        run_config = self._build_run_config(
            target_score=target_score,
            max_iterations=max_iterations,
            max_spend_cny=max_spend_cny,
            dry_run=dry_run,
            fast_mode=fast_mode,
            allow_extra_providers=allow_extra_providers,
        )
        norm_provider = (provider or "mock").strip().lower()
        run_config.validate_provider_allowed(norm_provider)

        previous = out_run_dir / "iteration_state.json"
        if previous.is_file() and json.loads(previous.read_text()).get("metadata", {}).get("pending_review"):
            raise ValueError("This run has an open review. Use resume or choose a new directory.")

        # Stage 1: Product Bible Extraction & Gate G1
        bible = extract_product_bible(
            src_assets,
            product_name=product_name,
            brand_name=brand,
            output_dir=out_run_dir / "bible",
            must_preserve_texts=must_preserve_text,
            forbidden_texts=forbidden_text,
            target_aspect_ratio=AspectRatio(aspect_ratio),
            target_consistency_score=target_score,
            enforce_g1=True,
        )
        dump_validated_json(bible, out_run_dir / "product_bible.json", schema_name="product_bible")

        # Stage 2: Consistency-Aware Script-to-Shot Planner
        provider_override = None if norm_provider == "auto" else ProviderName(norm_provider)
        shot_plan = plan_shots(
            bible,
            script_text,
            aspect_ratio=aspect_ratio,
            budget_cap_cny=run_config.budget.max_total_spend_cny,
            provider_override=provider_override,
            base_stack=run_config.base_stack,
            fast_mode=run_config.fast_mode,
            methodology_store=self.methodology_store,
            output_path=out_run_dir / "shot_plan.json",
        )

        # Initialize persistent IterationState
        run_id = _make_run_id(out_run_dir)
        now = utc_now()
        shot_states = [
            ShotIterationState(
                shot_id=shot.shot_id,
                status=ShotStatus.PENDING,
                current_attempt=0,
                max_attempts=max_iterations,
            )
            for shot in shot_plan.shots
        ]
        iteration_state = IterationState(
            run_id=run_id,
            product_id=bible.product_id,
            plan_id=shot_plan.plan_id,
            status=RunStatus.INITIALIZED,
            started_at=now,
            updated_at=now,
            finished_at=None,
            config=run_config.budget.to_iteration_config(),
            budget=BudgetState(
                spent_cny=0.0,
                keyframe_cny=0.0,
                video_cny=0.0,
                audit_cny=0.0,
                remaining_cny=run_config.budget.max_total_spend_cny,
            ),
            receipts=[],
            shots=shot_states,
            assembly=None,
            metadata={
                "provider": norm_provider,
                "model_route": shot_plan.metadata["model_route"],
                "fast_mode": run_config.fast_mode,
                "allow_extra_providers": run_config.allow_extra_providers,
                "autodl_workflow": run_config.autodl.active_workflow_id,
                "assets_dir": str(src_assets),
                "defect_scenarios": dict(defect_scenarios or {}),
                "split_replaced_shots": [],
            },
        )
        self._persist_iteration_state(iteration_state, out_run_dir)

        # Dry-run mode: emit validated Bible + ShotPlan + IterationState + cost estimate at ¥0 spend
        if dry_run:
            iteration_state.metadata["dry_run_cost_estimate"] = (
                shot_plan.cost_estimate.model_dump(mode="json")
            )
            iteration_state.finished_at = utc_now()
            iteration_state.updated_at = utc_now()
            self._persist_iteration_state(iteration_state, out_run_dir)
            return RunResult(
                run_dir=out_run_dir,
                bible=bible,
                shot_plan=shot_plan,
                iteration_state=iteration_state,
                final_video_path=None,
                final_audit_report=None,
                status=iteration_state.status.value,
                passed=False,
            )

        return self._produce(out_run_dir, bible, shot_plan, iteration_state, run_config)

    def resume(self, run_dir: Path) -> RunResult:
        """Consume a single bound verdict. Only this invocation may authorize new spend."""
        root = Path(run_dir).resolve()
        bible = ProductBible.model_validate(validate_json_file("product_bible", root / "product_bible.json"))
        plan = ShotPlan.model_validate(validate_json_file("shot_plan", root / "shot_plan.json"))
        state = IterationState.model_validate(validate_json_file("iteration_state", root / "iteration_state.json"))
        verify_sources(bible, plan)
        review = read_review(state, root, bible)
        if review.artifact_type == ArtifactType.ASSEMBLED_VIDEO:
            assembly = state.assembly
            if not assembly or assembly.assembled_video_path != review.artifact_path:
                raise ValueError("Assembly was replaced while waiting for review.")
            state.metadata.pop("pending_review")
            assembly.final_score = review.composite_score
            assembly.passed = review.passed
            state.status = self._compute_run_status(
                iteration_state=state, final_audit=review, any_budget_exceeded=False,
            )
            state.finished_at = state.updated_at = utc_now()
            self._persist_iteration_state(state, root)
            return RunResult(root, bible, plan, state, Path(review.artifact_path), review,
                             state.status.value, state.status == RunStatus.PASSED)

        cfg = self._build_run_config(
            target_score=state.config.target_score, max_iterations=state.config.max_iterations_per_shot,
            max_spend_cny=state.config.max_total_spend_cny, dry_run=False,
            fast_mode=state.metadata.get("fast_mode", False),
        )
        cfg.budget.max_keyframe_attempts = state.config.max_keyframe_attempts
        cfg.budget.allow_hybrid_composite_fallback = state.config.allow_hybrid_composite_fallback
        if state.config.allow_live_apis or review.shot_id and any(
            s.shot_id == review.shot_id and s.provider == ProviderName.AUTODL for s in plan.shots
        ):
            cfg.budget.require_live_allowed(ProviderName.AUTODL)
        return self._produce(root, bible, plan, state, cfg, review)

    @staticmethod
    def _verify_route(plan: ShotPlan, state: IterationState, config: HarnessConfig) -> None:
        expected = plan.metadata.get("model_route")
        if not expected and not state.metadata.get("model_route"):
            if config.base_stack.profile_name != "standard":
                raise ValueError("Legacy run has no routing record. Replan to change profiles.")
            return
        actual = config.base_stack.route_summary(config.fast_mode)
        if actual != expected or state.metadata.get("model_route") != expected:
            raise ValueError("Model profile, endpoint or pricing changed. Restore the planned profile or start a new run.")
        if config.budget.allow_live_apis:
            config.require_channel_access()

    def _produce(
        self, out_run_dir: Path, bible: ProductBible, shot_plan: ShotPlan,
        iteration_state: IterationState, run_config: HarnessConfig,
        review: AuditReport | None = None,
    ) -> RunResult:
        verify_sources(bible, shot_plan)
        self._verify_route(shot_plan, iteration_state, run_config)
        if issues := shot_plan.metadata.get("route_issues"):
            raise ValueError(f"Selected profile cannot run these shots: {issues}")
        norm_provider = iteration_state.metadata["provider"]
        max_iterations = iteration_state.config.max_iterations_per_shot
        target_score = iteration_state.config.target_score
        scenarios = iteration_state.metadata.get("defect_scenarios")
        registry = self._build_run_registry(run_config, out_run_dir, scenarios)
        default_scen, per_shot_scen = _normalize_defect_scenarios(scenarios)
        pending_queue = []
        for spec in shot_plan.shots:
            prior = iteration_state.get_shot_state(spec.shot_id)
            if prior and prior.status not in (ShotStatus.PENDING, ShotStatus.AWAITING_REVIEW):
                continue
            if spec.provider == ProviderName.AUTODL:
                run_config.budget.require_live_allowed(spec.provider)
                preflight_autodl(bible, spec, shot_plan, registry)
            pending_queue.append(spec)
        if review and (not pending_queue or review.shot_id != pending_queue[0].shot_id):
            raise ValueError("Review does not match the first paused shot.")
        context = iteration_state.metadata.pop("pending_review", {}).get("context")
        # Stages 3-6: Per-Shot Closed-Loop Production
        iteration_state.status = RunStatus.RUNNING
        iteration_state.updated_at = utc_now()
        self._persist_iteration_state(iteration_state, out_run_dir)

        any_budget_exceeded = False

        def _persist() -> None:
            self._persist_iteration_state(iteration_state, out_run_dir)

        while pending_queue:
            shot = pending_queue.pop(0)
            shot_state = iteration_state.get_shot_state(shot.shot_id)
            if shot_state is None:
                shot_state = ShotIterationState(
                    shot_id=shot.shot_id,
                    status=ShotStatus.PENDING,
                    current_attempt=0,
                    max_attempts=max_iterations,
                )
                iteration_state.shots.append(shot_state)
                _persist()

            shot_defect = _resolve_shot_defect_scenario(
                shot.shot_id, default_scen, per_shot_scen
            )
            loop_res = run_shot_loop(
                bible=bible,
                shot_plan=shot_plan,
                shot=shot,
                shot_state=shot_state,
                iteration_state=iteration_state,
                run_dir=out_run_dir,
                config=run_config,
                registry=registry,
                inspector=self.inspector,
                persist_state=_persist,
                defect_scenario=shot_defect,
                methodology_store=self.methodology_store,
                allow_rotation_split=True,
                reviewed_report=review,
                review_context=context,
            )
            review, context = None, None
            if shot_state.status == ShotStatus.AWAITING_REVIEW:
                return RunResult(out_run_dir, bible, shot_plan, iteration_state, None, None,
                                 iteration_state.status.value, False)
            if loop_res.budget_exceeded:
                any_budget_exceeded = True

            # Handle L5 rotation split into separate front + back deterministic sub-shots
            if loop_res.split_shots:
                replaced: list[str] = list(
                    iteration_state.metadata.get("split_replaced_shots") or []
                )
                if shot.shot_id not in replaced:
                    replaced.append(shot.shot_id)
                iteration_state.metadata["split_replaced_shots"] = replaced

                insert_pos = next(
                    (i for i, s in enumerate(shot_plan.shots) if s.shot_id == shot.shot_id),
                    len(shot_plan.shots) - 1,
                ) + 1
                new_plan_shots = list(shot_plan.shots)
                for offset, sub in enumerate(loop_res.split_shots):
                    new_plan_shots.insert(insert_pos + offset, sub)
                # Re-number sequence_index cleanly
                reindexed: list[ShotSpec] = [
                    s.model_copy(update={"sequence_index": idx})
                    for idx, s in enumerate(new_plan_shots, start=1)
                ]
                shot_plan = shot_plan.model_copy(update={"shots": reindexed})
                dump_validated_json(
                    shot_plan, out_run_dir / "shot_plan.json", schema_name="shot_plan"
                )
                for sub in reversed(loop_res.split_shots):
                    pending_queue.insert(0, sub)
                _persist()

        # Stage 7: Final FFmpeg Assembly & Whole-Video Audit
        final_video_path, final_audit = self._assemble_and_audit_final(
            bible=bible,
            shot_plan=shot_plan,
            iteration_state=iteration_state,
            run_dir=out_run_dir,
            run_config=run_config,
            registry=registry,
            provider_label=norm_provider,
            target_score=target_score,
        )

        iteration_state.status = self._compute_run_status(
            iteration_state=iteration_state,
            final_audit=final_audit,
            any_budget_exceeded=any_budget_exceeded,
        )
        iteration_state.finished_at = None if iteration_state.status == RunStatus.AWAITING_REVIEW else utc_now()
        iteration_state.updated_at = utc_now()
        self._persist_iteration_state(iteration_state, out_run_dir)

        return RunResult(
            run_dir=out_run_dir,
            bible=bible,
            shot_plan=shot_plan,
            iteration_state=iteration_state,
            final_video_path=final_video_path,
            final_audit_report=final_audit,
            status=iteration_state.status.value,
            passed=(iteration_state.status == RunStatus.PASSED),
        )

    def iterate_shot(
        self,
        run_dir: Path,
        shot_id: str,
        *,
        force_repair_level: RepairLevel | None = None,
        prompt_override: str | None = None,
        strategy_override: ShotStrategy | None = None,
        provider_override: str | None = None,
        max_extra_iterations: int = 2,
    ) -> IterationState:
        """Run surgical manual or escalated re-iteration on a single shot in an existing `run_dir`."""
        target_run_dir = Path(run_dir).resolve()
        bible_path = target_run_dir / "product_bible.json"
        plan_path = target_run_dir / "shot_plan.json"
        state_path = target_run_dir / "iteration_state.json"

        for required_path, label in (
            (bible_path, "product_bible.json"),
            (plan_path, "shot_plan.json"),
            (state_path, "iteration_state.json"),
        ):
            if not required_path.is_file():
                raise FileNotFoundError(f"Missing required run artifact '{label}' in {target_run_dir}")

        bible = ProductBible.model_validate(validate_json_file("product_bible", bible_path))
        shot_plan = ShotPlan.model_validate(validate_json_file("shot_plan", plan_path))
        iteration_state = IterationState.model_validate(
            validate_json_file("iteration_state", state_path)
        )

        verify_sources(bible, shot_plan)
        if iteration_state.metadata.get("pending_review"):
            raise ValueError("Apply the pending verdict and use resume before iterating.")
        shot = shot_plan.get_shot(shot_id)
        shot_state = iteration_state.get_shot_state(shot_id)
        if shot is None or shot_state is None:
            known = [s.shot_id for s in shot_plan.shots]
            raise KeyError(f"Unknown shot_id '{shot_id}' in {target_run_dir}; available: {known}")

        # Reconstruct runtime config from persisted IterationConfig
        persisted_cfg = iteration_state.config
        run_config = self.config.model_copy(
            update={
                "budget": self.config.budget.model_copy(
                    update={
                        "target_score": persisted_cfg.target_score,
                        "max_iterations_per_shot": max(
                            persisted_cfg.max_iterations_per_shot,
                            shot_state.current_attempt + max(1, int(max_extra_iterations)),
                        ),
                        "max_keyframe_attempts": persisted_cfg.max_keyframe_attempts,
                        "max_total_spend_cny": persisted_cfg.max_total_spend_cny,
                        "allow_live_apis": self.config.budget.allow_live_apis,
                        "allow_hybrid_composite_fallback": persisted_cfg.allow_hybrid_composite_fallback,
                        "dry_run": False,
                    }
                )
            }
        )

        self._verify_route(shot_plan, iteration_state, run_config)
        stored_scenarios = iteration_state.metadata.get("defect_scenarios")
        defect_map = stored_scenarios if isinstance(stored_scenarios, dict) else None
        registry = self._build_run_registry(run_config, target_run_dir, defect_map)
        default_scen, per_shot_scen = _normalize_defect_scenarios(defect_map)
        shot_defect = _resolve_shot_defect_scenario(shot_id, default_scen, per_shot_scen)

        parsed_level = (
            RepairLevel(force_repair_level) if force_repair_level is not None else None
        )
        parsed_strategy = (
            ShotStrategy(strategy_override) if strategy_override is not None else None
        )
        parsed_provider = None
        if provider_override is not None:
            run_config.validate_provider_allowed(provider_override)
            parsed_provider = ProviderName(provider_override)

        run_config.budget.require_live_allowed(parsed_provider or shot.provider)

        prior_html_path = (
            iteration_state.assembly.html_report_path
            if iteration_state.assembly is not None
            else None
        )

        iteration_state.status = RunStatus.RUNNING
        iteration_state.finished_at = None
        iteration_state.updated_at = utc_now()
        self._persist_iteration_state(iteration_state, target_run_dir)

        def _persist() -> None:
            self._persist_iteration_state(iteration_state, target_run_dir)

        loop_res = run_shot_loop(
            bible=bible,
            shot_plan=shot_plan,
            shot=shot,
            shot_state=shot_state,
            iteration_state=iteration_state,
            run_dir=target_run_dir,
            config=run_config,
            registry=registry,
            inspector=self.inspector,
            persist_state=_persist,
            defect_scenario=shot_defect,
            methodology_store=self.methodology_store,
            force_repair_level=parsed_level,
            prompt_override=prompt_override,
            strategy_override=parsed_strategy,
            provider_override=parsed_provider,
            max_extra_iterations=max(1, int(max_extra_iterations)),
            allow_rotation_split=False,
        )

        if shot_state.status == ShotStatus.AWAITING_REVIEW:
            return iteration_state
        provider_label = str(
            provider_override
            or iteration_state.metadata.get("provider")
            or shot.provider.value
        )
        _, final_audit = self._assemble_and_audit_final(
            bible=bible,
            shot_plan=shot_plan,
            iteration_state=iteration_state,
            run_dir=target_run_dir,
            run_config=run_config,
            registry=registry,
            provider_label=provider_label,
            target_score=persisted_cfg.target_score,
            preserve_html_report_path=prior_html_path,
        )

        iteration_state.status = self._compute_run_status(
            iteration_state=iteration_state,
            final_audit=final_audit,
            any_budget_exceeded=loop_res.budget_exceeded,
        )
        iteration_state.finished_at = None if iteration_state.status == RunStatus.AWAITING_REVIEW else utc_now()
        iteration_state.updated_at = utc_now()
        self._persist_iteration_state(iteration_state, target_run_dir)
        return iteration_state


__all__ = [
    "RunResult",
    "HarnessPipeline",
]
