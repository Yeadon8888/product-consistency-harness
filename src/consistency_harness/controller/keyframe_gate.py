"""Stage 3: Pre-Video Zero-Waste Keyframe Anchor Gate.

Stops 80%+ of product-consistency failures at low keyframe cost (~¥0.25/image)
before launching expensive video diffusion:
1. Generates `start` (and `end` if `first_last_frame_lock` or `generate_end_frame`)
   keyframes via the configured `ImageProvider`.
2. Immediately audits each candidate with `ConsistencyInspector.inspect_keyframe(...)`.
3. On failure, synthesizes defect-guided prompt patches and retries up to
   `max_keyframe_attempts` (default 3) until `score >= target_score` with 0 critical
   and 0 major defects, retaining the Pareto-best candidate via `CandidateRecord.rank_key()`
   semantics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from consistency_harness.config import BaseStackSpec, BudgetExceededError
from .review import checked_report
from consistency_harness.inspector.scorer import ConsistencyInspector
from consistency_harness.inspector.vlm_auditor import VLMProviderLike
from consistency_harness.models import (
    AuditDecision,
    AuditReport,
    Defect,
    DefectCategory,
    GlobalShotSpec,
    KeyframeAttempt,
    KeyframeRole,
    ProductBible,
    ProviderName,
    RepairLevel,
    ShotSpec,
    ShotStrategy,
    ViewRole,
)
from consistency_harness.providers.base import ImageGenRequest, ImageProvider

_KEYFRAME_ESTIMATED_COST_CNY: dict[ProviderName, float] = {
    ProviderName.MOCK: 0.0,
    ProviderName.LOCAL_COMPOSITE: 0.0,
    ProviderName.YUNWU: 0.25,
    ProviderName.TOKENSFACTORY: 0.30,
    ProviderName.BLTCY: 0.30,
    ProviderName.MINIMAX_CLI: 0.25,
}


@dataclass
class KeyframeGateResult:
    """Output of Stage 3 keyframe anchor synthesis & verification for a single shot."""

    shot_id: str
    start_keyframe_path: Path | None = None
    end_keyframe_path: Path | None = None
    start_audit: AuditReport | None = None
    end_audit: AuditReport | None = None
    attempts: list[KeyframeAttempt] = field(default_factory=list)
    passed: bool = True
    keyframe_cost_cny: float = 0.0
    audit_cost_cny: float = 0.0
    total_cost_cny: float = 0.0
    warning: str | None = None
    pending_review: AuditReport | None = None


def _audit_rank_key(report: AuditReport) -> tuple[int, int, int, float, int]:
    """Exact Pareto rank key matching `CandidateRecord.rank_key()`."""
    return (
        1 if report.passed else 0,
        -report.defect_counts.critical,
        -report.defect_counts.major,
        round(report.composite_score, 3),
        -report.defect_counts.minor,
    )


def resolve_reference_paths(
    bible: ProductBible,
    shot: ShotSpec,
    *,
    prioritize_logo_and_sheet: bool = False,
) -> list[Path]:
    """Resolve ordered `shot.ref_bindings` into readable image paths on disk."""
    ordered: list[Path] = []
    seen: set[str] = set()

    def _push(asset_id: str | None) -> None:
        if not asset_id:
            return
        asset = bible.get_asset(asset_id)
        if asset is None:
            return
        p = Path(asset.file_path)
        key = str(p.resolve()) if p.exists() else str(p)
        if p.is_file() and key not in seen:
            seen.add(key)
            ordered.append(p)

    # First respect explicit ordered slot bindings
    for binding in sorted(shot.ref_bindings, key=lambda b: b.slot_index):
        previous = len(ordered)
        _push(binding.asset_id)
        if len(ordered) == previous or binding.slot_index != len(ordered):
            raise ValueError(f"Missing, duplicate or out-of-order reference slot {binding.slot_index}.")

    # On keyframe re-anchor retries, ensure closeup + canonical multi-view sheet are present
    if prioritize_logo_and_sheet:
        _push(bible.canonical_pack.logo_closeup_asset_id)
        _push(bible.canonical_pack.multi_view_sheet_asset_id)

    # Guarantee at least hero front (or back if back-only shot)
    if not ordered:
        if shot.required_views == [ViewRole.BACK]:
            backs = bible.assets_by_role(ViewRole.BACK)
            if backs:
                _push(backs[0].asset_id)
        _push(bible.canonical_pack.hero_front_asset_id)

    return ordered


def patch_keyframe_prompt_from_defects(
    base_prompt: str,
    negative_prompt: str,
    defects: Sequence[Defect],
    bible: ProductBible,
    *,
    attempt: int,
    coverage_pct: float = 50.0,
) -> tuple[str, str]:
    """Synthesize surgical defect-guided prompt + negative patch for keyframe retry."""
    categories = {d.category for d in defects}
    clauses: list[str] = []
    extra_negatives: list[str] = []

    if categories.intersection(
        {DefectCategory.LOGO_GARBLE, DefectCategory.BRAND_TEXT_CORRUPTION}
    ):
        exact_texts = ", ".join(
            f'"{t.exact_text}"' for t in bible.invariants.must_preserve_text[:4]
        )
        clauses.append(
            f"Render product larger (~{int(max(50.0, coverage_pct))}% centered frame coverage) "
            f"with razor-sharp, unwarped, verbatim typography: {exact_texts}."
        )
        extra_negatives.extend(["no misspelled letters", "no blurry logo", "no gibberish text"])

    if categories.intersection(
        {DefectCategory.FORBIDDEN_TEXT, DefectCategory.HALLUCINATED_OVERLAY_TEXT}
    ):
        clauses.append(
            "Clean border-to-border studio frame with ZERO subtitles, ZERO captions, "
            "ZERO badges, and ZERO corner watermarks."
        )
        extra_negatives.extend(
            ["no watermark", "no AI badge", "no text outside product label", "no captions"]
        )

    if categories.intersection({DefectCategory.COLOR_SHIFT, DefectCategory.MATERIAL_DRIFT}):
        palette_desc = "; ".join(
            f"{c.part_name}={c.hex} ({c.finish.value}, dE00<={c.max_delta_e_00:.1f})"
            for c in bible.invariants.color_palette
        )
        clauses.append(
            f"Strict neutral 5500K studio lighting with zero color cast; match exact albedo: {palette_desc}."
        )
        extra_negatives.extend(["no color tint", "no hue shift", "no tinted gel lighting"])

    if categories.intersection(
        {DefectCategory.ASPECT_DISTORTION, DefectCategory.SHAPE_MUTATION}
    ):
        ar_front = bible.invariants.geometry.canonical_aspect_ratios.front
        ar_hint = f"{ar_front:.3f}" if ar_front else "canonical"
        clauses.append(
            f"Orthographic eye-level studio framing preserving exact rigid silhouette "
            f"aspect ratio ({ar_hint}) without horizontal stretch or lens distortion."
        )
        extra_negatives.extend(["no stretched bottle", "no wide-angle warp", "no squashed geometry"])

    if categories.intersection(
        {
            DefectCategory.STRUCTURAL_HALLUCINATION,
            DefectCategory.MISSING_COMPONENT,
            DefectCategory.TRIM_HARDWARE_MISMATCH,
            DefectCategory.SCALE_INCONSISTENCY,
        }
    ):
        feats = "; ".join(
            f"{f.count}x {f.name} ({f.zone})" for f in bible.invariants.structural_features
        )
        if feats:
            clauses.append(f"Enforce exact mandatory structural components: {feats}.")
        extra_negatives.extend(["no extra parts", "no missing cap or trim"])

    if categories.intersection(
        {DefectCategory.FRONT_BACK_INVERSION, DefectCategory.ZONE_VIOLATION}
    ):
        zones = bible.invariants.zone_ownership
        clauses.append(
            f"Strict zone isolation: front_only={zones.front_only}; back_only={zones.back_only}. "
            "Never blend front and back graphics onto the same face."
        )
        extra_negatives.extend(["no front-back bleed", "no mirrored label"])

    if not clauses:
        clauses.append(
            "Maximize canonical reference fidelity across brand typography, silhouette geometry, "
            "and CIELAB surface colors."
        )

    tag = f"[REPAIR_PATCH L2_KEYFRAME_REANCHOR keyframe_attempt={attempt}]"
    patched_prompt = f"{base_prompt.strip()} {tag} {' '.join(clauses)}".strip()

    neg_parts = [p.strip() for p in (negative_prompt or "").split(",") if p.strip()]
    for item in extra_negatives:
        if item.lower() not in {p.lower() for p in neg_parts}:
            neg_parts.append(item)
    patched_negative = ", ".join(neg_parts)
    return (patched_prompt, patched_negative)


def run_keyframe_gate(
    *,
    bible: ProductBible,
    shot: ShotSpec,
    global_spec: GlobalShotSpec,
    image_provider: ImageProvider,
    base_stack: BaseStackSpec | None = None,
    inspector: ConsistencyInspector,
    vlm_provider: VLMProviderLike = None,
    out_dir: Path | str,
    run_id: str,
    max_attempts: int | None = None,
    resume_history: Sequence[KeyframeAttempt] = (),
    target_score: float | None = None,
    defect_scenario: str | None = None,
    check_budget_fn: Callable[[float], None] | None = None,
    on_attempt_recorded: Callable[[KeyframeAttempt, float, float], None] | None = None,
    force_regenerate: bool = False,
    initial_repair_level: RepairLevel | None = None,
    coverage_boost_pct: float = 0.0,
) -> KeyframeGateResult:
    """Execute Stage 3 keyframe generation + audit gate for a single shot.

    Args:
        on_attempt_recorded: Optional callback `(kf_attempt, image_cost_cny, audit_cost_cny)`
            invoked after every single keyframe attempt for live budget/state persistence.
    """
    needs_start = (
        shot.keyframe_spec.required
        or shot.shot_strategy == ShotStrategy.FIRST_LAST_FRAME_LOCK
        or force_regenerate
    )
    if not needs_start:
        return KeyframeGateResult(shot_id=shot.shot_id, passed=True)

    needs_end = (
        shot.keyframe_spec.generate_end_frame
        or shot.shot_strategy == ShotStrategy.FIRST_LAST_FRAME_LOCK
    )
    roles: list[KeyframeRole] = [KeyframeRole.START]
    if needs_end:
        roles.append(KeyframeRole.END)

    spec_max = getattr(shot.keyframe_spec, "max_keyframe_attempts", None)
    eff_max_attempts = max(1, int(spec_max or max_attempts or 3))
    eff_target = float(
        target_score
        if target_score is not None
        else shot.keyframe_spec.min_keyframe_score
    )

    work_dir = Path(out_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    result = KeyframeGateResult(shot_id=shot.shot_id, passed=True)
    warnings: list[str] = []

    for role in roles:
        base_prompt = (
            shot.keyframe_spec.start_keyframe_prompt
            if role == KeyframeRole.START
            else shot.keyframe_spec.end_keyframe_prompt
        )
        if not base_prompt:
            phase_label = "opening" if role == KeyframeRole.START else "closing"
            base_prompt = (
                f"KEYFRAME {role.value.upper()} — Clean 2K {phase_label} still frame for: "
                f"{shot.script_segment} {shot.video_prompt.invariant_lock_suffix}"
            )

        current_prompt = base_prompt
        current_negative = shot.video_prompt.negative_prompt
        current_repair_level = initial_repair_level
        if coverage_boost_pct > 0.0:
            target_cov = min(70.0, shot.product_screen_coverage_pct + coverage_boost_pct)
            current_prompt = (
                f"{current_prompt} [REPAIR_PATCH L2_KEYFRAME_REANCHOR] "
                f"Increase product framing coverage to ~{int(target_cov)}% for crisp logo legibility."
            )

        best_path: Path | None = None
        best_audit: AuditReport | None = None
        best_rank: tuple[int, int, int, float, int] | None = None

        for attempt in range(1, eff_max_attempts + 1):
            cand_id = f"kf_{shot.shot_id}_{role.value}_a{attempt}"
            img_out_path = work_dir / f"kf_{role.value}_a{attempt}.png"
            audit_dir = work_dir / f"kf_{role.value}_a{attempt}_audit"
            audit_path = audit_dir / "audit_report.json"
            cached = next((r for r in resume_history if r.audit_report_path == str(audit_path)), None)
            if cached:
                audit = checked_report(audit_path, bible, Path(cached.image_path))
                if audit.candidate_id != cand_id or audit.run_id != run_id:
                    raise ValueError("Keyframe review belongs to another attempt.")
                cached.score, cached.passed = audit.composite_score, audit.passed
                kf_record = cached
                result.attempts.append(cached)
                result.keyframe_cost_cny += cached.cost_cny
                result.total_cost_cny += cached.cost_cny
            else:
                est_kf_cost = _KEYFRAME_ESTIMATED_COST_CNY.get(
                    image_provider.provider_name, 0.25
                )
                if image_provider.provider_name == ProviderName.CANGYUAN:
                    from ..providers.cangyuan import estimate_cangyuan_image_cost_cny
                    est_kf_cost = estimate_cangyuan_image_cost_cny(shot.keyframe_spec.keyframe_model, base_stack)
                if check_budget_fn is not None and est_kf_cost > 0.0:
                    try:
                        check_budget_fn(est_kf_cost)
                    except BudgetExceededError:
                        if best_path is not None:
                            warnings.append(
                                f"Budget cap reached during {role.value} keyframe retry {attempt}; "
                                "retaining best verified keyframe."
                            )
                            break
                        raise

                refs = resolve_reference_paths(
                    bible,
                    shot,
                    prioritize_logo_and_sheet=(attempt >= 2 or coverage_boost_pct > 0.0),
                )
                req = ImageGenRequest(
                    prompt=current_prompt,
                    output_path=img_out_path,
                    model=shot.keyframe_spec.keyframe_model,
                    negative_prompt=current_negative,
                    reference_image_paths=refs,
                    aspect_ratio=global_spec.aspect_ratio.value,
                    resolution="2K",
                    product_bible=bible,
                    shot=shot,
                    shot_id=shot.shot_id,
                    candidate_id=cand_id,
                    attempt_number=attempt,
                    repair_level=current_repair_level,
                    defect_scenario=defect_scenario,
                    keyframe_role=role.value,
                )
                img_res = image_provider.generate_keyframe(req)

                audit = inspector.inspect_keyframe(
                    bible=bible,
                    shot=shot,
                    image_path=img_res.image_path,
                    out_dir=audit_dir,
                    vlm_provider=vlm_provider,
                    run_id=run_id,
                    candidate_id=cand_id,
                    keyframe_role=role.value,
                    attempt=attempt,
                    target_score=eff_target,
                    require_2k=image_provider.provider_name != ProviderName.MOCK,
                )

                img_cost = max(0.0, float(img_res.cost_cny))
                aud_cost = max(0.0, float(audit.audit_cost_cny))
                attempt_cost = round(img_cost + aud_cost, 6)

                kf_record = KeyframeAttempt(
                    attempt=attempt,
                    role=role,
                    image_path=str(img_res.image_path),
                    audit_report_path=str(audit_dir / "audit_report.json"),
                    score=audit.composite_score,
                    passed=audit.passed,
                    provider=img_res.provider,
                    model=img_res.model,
                    cost_cny=attempt_cost,
                )
                result.attempts.append(kf_record)
                result.keyframe_cost_cny = round(result.keyframe_cost_cny + img_cost, 6)
                result.audit_cost_cny = round(result.audit_cost_cny + aud_cost, 6)
                result.total_cost_cny = round(
                    result.keyframe_cost_cny + result.audit_cost_cny, 6
                )

                if on_attempt_recorded is not None:
                    on_attempt_recorded(kf_record, img_cost, aud_cost)

            if audit.decision == AuditDecision.NEEDS_AGENT_VLM_REVIEW:
                result.passed = False
                result.pending_review = audit
                return result

            rank = _audit_rank_key(audit)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_path = Path(kf_record.image_path)
                best_audit = audit

            if audit.passed:
                break

            if audit.metadata.get("uncertain_mask_frames") and audit.hard_fail_triggered:
                warnings.append("Foreground mask covers nearly the entire frame. Check framing before retry.")
                break
            if attempt < eff_max_attempts:
                current_prompt, current_negative = patch_keyframe_prompt_from_defects(
                    base_prompt,
                    shot.video_prompt.negative_prompt,
                    audit.defects,
                    bible,
                    attempt=attempt + 1,
                    coverage_pct=shot.product_screen_coverage_pct + coverage_boost_pct + 8.0 * attempt,
                )
                current_repair_level = RepairLevel.L2_KEYFRAME_REANCHOR

        if role == KeyframeRole.START:
            result.start_keyframe_path = best_path
            result.start_audit = best_audit
        else:
            result.end_keyframe_path = best_path
            result.end_audit = best_audit

        if best_audit is None or not best_audit.passed:
            result.passed = False
            score_val = best_audit.composite_score if best_audit else 0.0
            warnings.append(
                f"{role.value} keyframe did not reach target {eff_target:.1f} within "
                f"{attempt} attempt(s) (best score={score_val:.2f})."
            )
            break

    if warnings:
        result.warning = " ".join(warnings)
    return result


__all__ = [
    "KeyframeGateResult",
    "resolve_reference_paths",
    "patch_keyframe_prompt_from_defects",
    "run_keyframe_gate",
]
