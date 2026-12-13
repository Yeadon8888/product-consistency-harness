"""Stage 6: Defect-to-Repair Playbook Engine (L1..L5 Strict Escalation Ladder).

Maps structured `AuditReport.defects` to surgical `RepairAction` patches honoring
`docs/architecture.md` section 6.1 and `methodology.py` (`METH-07`, `METH-09`, `METH-10`):
- `L1_PROMPT_PATCH`: tightens invariant clauses, neutral 5500K lighting, negative locks, zone isolation.
- `L2_KEYFRAME_REANCHOR`: triggers multi-ref keyframe regen with larger framing & closeup bindings.
- `L3_TEMPORAL_ANCHOR_TIGHTEN`: upgrades to `first_last_frame_lock`, halves motion budget, trims duration.
- `L4_PROVIDER_STRATEGY_SWITCH`: switches provider/model/strategy (`minimax-H3-first-last` / `seedance2.5` / `minimax-H3-cinema` / `multi_ref_r2v`).
- `L5_HYBRID_COMPOSITE_OR_SPLIT`: falls back to deterministic `local_composite` (`hybrid_composite` using `alpha_cutout.png` or `static_packshot_motion`) OR splits impossible 180°/360° front+back rotation into separate front + back shots.

Enforces strict anti-loop escalation whenever a prior attempt regressed or repeated
the same defect category.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from consistency_harness.config import BaseStackSpec
from consistency_harness.methodology import MethodologyStore, load_methodology
from consistency_harness.models import (
    AuditOverrides,
    AuditReport,
    CameraMotion,
    Defect,
    DefectCategory,
    EscalationReport,
    KeyframeSpec,
    ProductAsset,
    ProductBible,
    ProviderName,
    RefBinding,
    RefPurpose,
    RepairAction,
    RepairLevel,
    Severity,
    ShotSpec,
    ShotStrategy,
    TextZone,
    VideoPrompt,
    ViewRole,
    utc_now,
)

REPAIR_LEVEL_ORDER: tuple[RepairLevel, ...] = (
    RepairLevel.L1_PROMPT_PATCH,
    RepairLevel.L2_KEYFRAME_REANCHOR,
    RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
    RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
    RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
)

_LEVEL_RANK: dict[RepairLevel, int] = {
    level: idx for idx, level in enumerate(REPAIR_LEVEL_ORDER)
}

_SEVERITY_PRIORITY: dict[Severity, int] = {
    Severity.CRITICAL: 3,
    Severity.MAJOR: 2,
    Severity.MINOR: 1,
}

# Exact escalation paths from docs/architecture.md section 6.1
DEFECT_ESCALATION_LADDERS: dict[DefectCategory, tuple[RepairLevel, ...]] = {
    DefectCategory.HALLUCINATED_OVERLAY_TEXT: (
        RepairLevel.L1_PROMPT_PATCH,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.FORBIDDEN_TEXT: (
        RepairLevel.L1_PROMPT_PATCH,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.COLOR_SHIFT: (
        RepairLevel.L1_PROMPT_PATCH,
        RepairLevel.L2_KEYFRAME_REANCHOR,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.MATERIAL_DRIFT: (
        RepairLevel.L1_PROMPT_PATCH,
        RepairLevel.L2_KEYFRAME_REANCHOR,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.LOGO_GARBLE: (
        RepairLevel.L2_KEYFRAME_REANCHOR,
        RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.BRAND_TEXT_CORRUPTION: (
        RepairLevel.L2_KEYFRAME_REANCHOR,
        RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.SHAPE_MUTATION: (
        RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.ASPECT_DISTORTION: (
        RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.TEMPORAL_FLICKER: (
        RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.STRUCTURAL_HALLUCINATION: (
        RepairLevel.L2_KEYFRAME_REANCHOR,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.MISSING_COMPONENT: (
        RepairLevel.L2_KEYFRAME_REANCHOR,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.TRIM_HARDWARE_MISMATCH: (
        RepairLevel.L2_KEYFRAME_REANCHOR,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.SCALE_INCONSISTENCY: (
        RepairLevel.L2_KEYFRAME_REANCHOR,
        RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.FRONT_BACK_INVERSION: (
        RepairLevel.L1_PROMPT_PATCH,
        RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.ZONE_VIOLATION: (
        RepairLevel.L1_PROMPT_PATCH,
        RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
    DefectCategory.TECHNICAL_SPEC_VIOLATION: (
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ),
}

_CAMERA_DOWNGRADE: dict[CameraMotion, CameraMotion] = {
    CameraMotion.DYNAMIC_TRACKING: CameraMotion.SLOW_PAN,
    CameraMotion.HANDHELD_MILD: CameraMotion.SLOW_PAN,
    CameraMotion.CONTROLLED_ORBIT: CameraMotion.MICRO_PUSH,
    CameraMotion.SLOW_PAN: CameraMotion.MICRO_PUSH,
    CameraMotion.SLOW_TILT: CameraMotion.MICRO_PUSH,
    CameraMotion.MICRO_PUSH: CameraMotion.STATIC,
    CameraMotion.STATIC: CameraMotion.STATIC,
}


@dataclass
class RepairPlan:
    """Actionable output of `plan_repair` ready for execution by `controller/loop.py`."""

    repair_action: RepairAction
    updated_shot: ShotSpec
    needs_keyframe_regen: bool
    regenerate_end_frame: bool
    coverage_boost_pct: float = 0.0
    split_shots: list[ShotSpec] | None = None
    methodology_rule_ids: list[str] = field(default_factory=list)


def _prioritize_defects(defects: Sequence[Defect]) -> list[Defect]:
    return sorted(
        defects,
        key=lambda d: (
            _SEVERITY_PRIORITY.get(d.severity, 0),
            1 if d.hard_fail else 0,
            _LEVEL_RANK[DEFECT_ESCALATION_LADDERS.get(d.category, REPAIR_LEVEL_ORDER)[0]],
            round(float(d.confidence), 4),
        ),
        reverse=True,
    )


def _make_repair_id(shot_id: str, from_attempt: int, to_attempt: int, level: RepairLevel) -> str:
    lvl_short = level.value.split("_", 1)[0].lower()
    raw = f"rep_{shot_id}_v{from_attempt}_v{to_attempt}_{lvl_short}".lower()
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", raw)
    if not cleaned.startswith("rep_"):
        cleaned = f"rep_{cleaned}"
    return cleaned[:52]


def _extract_trigger_defect_ids(
    defects: Sequence[Defect],
    *,
    is_manual_override: bool = False,
) -> list[str]:
    valid_pat = re.compile(r"^def_[a-z0-9_-]{1,48}$")
    ids = [d.defect_id for d in defects if valid_pat.match(d.defect_id)]
    if ids:
        return list(dict.fromkeys(ids))
    if is_manual_override:
        return ["def_manual_override"]
    return ["def_score_below_target"]


def select_next_repair_level(
    *,
    defects: Sequence[Defect],
    shot: ShotSpec,
    repair_history: Sequence[RepairAction],
    previous_defect_categories: Sequence[set[DefectCategory]] = (),
    previous_regressed: bool = False,
    allow_hybrid_composite_fallback: bool = True,
    force_repair_level: RepairLevel | None = None,
) -> RepairLevel:
    """Choose the next `RepairLevel` along the defect ladder without ever looping in circles."""
    if force_repair_level is not None:
        return RepairLevel(force_repair_level)

    prioritized = _prioritize_defects(defects)
    current_categories = {d.category for d in prioritized}
    primary_category = prioritized[0].category if prioritized else None

    tried_levels = [r.repair_level for r in repair_history]
    tried_set = set(tried_levels)
    max_tried_rank = max((_LEVEL_RANK[lv] for lv in tried_levels), default=-1)

    repeated_same_defect = False
    if current_categories and previous_defect_categories:
        last_prev = previous_defect_categories[-1]
        if primary_category is not None and primary_category in last_prev:
            repeated_same_defect = True
        elif current_categories.issubset(last_prev):
            repeated_same_defect = True

    must_strictly_escalate = previous_regressed or repeated_same_defect or bool(tried_levels)

    if primary_category is not None:
        ladder: Sequence[RepairLevel] = DEFECT_ESCALATION_LADDERS.get(
            primary_category, REPAIR_LEVEL_ORDER
        )
    else:
        ladder = tuple(shot.fallback_escalation_order) or REPAIR_LEVEL_ORDER

    def _allowed(lv: RepairLevel) -> bool:
        if lv == RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT and not allow_hybrid_composite_fallback:
            # Still allow L5 if it's a front+back rotation split
            can_split = ViewRole.FRONT in shot.required_views and ViewRole.BACK in shot.required_views
            return can_split
        return True

    # 1. Try the primary defect's prescribed ladder first
    for level in ladder:
        if not _allowed(level):
            continue
        rank = _LEVEL_RANK[level]
        if must_strictly_escalate:
            if rank > max_tried_rank:
                return level
        else:
            if level not in tried_set:
                return level

    # 2. Walk shot.fallback_escalation_order then global REPAIR_LEVEL_ORDER for strict escalation
    for fallback_seq in (shot.fallback_escalation_order, REPAIR_LEVEL_ORDER):
        for level in fallback_seq:
            if not _allowed(level):
                continue
            if _LEVEL_RANK[level] > max_tried_rank:
                return level

    # 3. If every level up to L5 (or L4 if L5 disabled) was already tried, stay at highest permitted
    if _allowed(RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT):
        return RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT
    return RepairLevel.L4_PROVIDER_STRATEGY_SWITCH


def _merge_ref_bindings(
    existing: Sequence[RefBinding],
    additions: Sequence[tuple[ProductAsset | None, str, RefPurpose]],
) -> list[RefBinding]:
    """Append missing canonical product refs while maintaining sequential 1..N `slot_index`."""
    kept: list[RefBinding] = []
    seen_ids: set[str] = set()
    for rb in sorted(existing, key=lambda b: b.slot_index):
        if rb.asset_id not in seen_ids:
            seen_ids.add(rb.asset_id)
            kept.append(rb)
    for asset, desc, purpose in additions:
        if asset is None or asset.asset_id in seen_ids:
            continue
        seen_ids.add(asset.asset_id)
        slot = len(kept) + 1
        kept.append(
            RefBinding(
                slot_index=slot,
                asset_id=asset.asset_id,
                role_in_prompt=f"Image {slot}: {desc}"[:120],
                purpose=purpose,
            )
        )
    # Re-index cleanly 1..N
    reindexed: list[RefBinding] = []
    for idx, rb in enumerate(kept, start=1):
        role_text = re.sub(r"^Image \d+:\s*", "", rb.role_in_prompt)
        reindexed.append(
            rb.model_copy(
                update={
                    "slot_index": idx,
                    "role_in_prompt": f"Image {idx}: {role_text}"[:120],
                }
            )
        )
    return reindexed


def _build_defect_prompt_clauses(
    defects: Sequence[Defect],
    bible: ProductBible,
) -> tuple[list[str], list[str]]:
    """Return `(positive_clauses, extra_negatives)` tailored to observed defects."""
    categories = {d.category for d in defects}
    clauses: list[str] = []
    extra_neg: list[str] = []

    if categories.intersection(
        {DefectCategory.FORBIDDEN_TEXT, DefectCategory.HALLUCINATED_OVERLAY_TEXT}
    ):
        forb = ", ".join(bible.invariants.forbidden_text[:6])
        clauses.append(
            f"STRICT CLEAN-FRAME LOCK: zero subtitles, zero captions, zero corner watermarks, "
            f"zero badges, and strictly forbid: {forb}."
        )
        extra_neg.extend(
            [
                "no watermark",
                "no AI watermark",
                "no subtitles",
                "no captions",
                "no text banners",
                "no overlay badges",
            ]
        )

    if categories.intersection({DefectCategory.COLOR_SHIFT, DefectCategory.MATERIAL_DRIFT}):
        palette_str = "; ".join(
            f"{c.part_name}={c.hex} ({c.finish.value}, dE00<={c.max_delta_e_00:.1f})"
            for c in bible.invariants.color_palette
        )
        clauses.append(
            f"NEUTRAL LIGHTING & ALBEDO LOCK: balanced 5500K neutral studio light with zero "
            f"ambient color tint; preserve exact product colors: {palette_str}."
        )
        extra_neg.extend(["no color cast", "no hue drift", "no tinted lighting", "no finish change"])

    if categories.intersection(
        {DefectCategory.LOGO_GARBLE, DefectCategory.BRAND_TEXT_CORRUPTION}
    ):
        exact_texts = ", ".join(
            f'"{t.exact_text}"' for t in bible.invariants.must_preserve_text[:4]
        )
        clauses.append(
            f"TYPOGRAPHY FIDELITY LOCK: render crisp, high-resolution, verbatim brand copy "
            f"with zero letter distortion: {exact_texts}."
        )
        extra_neg.extend(["no garbled logo", "no misspelled brand text", "no blurry typography"])

    if categories.intersection(
        {
            DefectCategory.SHAPE_MUTATION,
            DefectCategory.ASPECT_DISTORTION,
            DefectCategory.TEMPORAL_FLICKER,
        }
    ):
        ar_front = bible.invariants.geometry.canonical_aspect_ratios.front
        ar_str = f"{ar_front:.3f}" if ar_front else "canonical"
        clauses.append(
            f"RIGID SILHOUETTE & TEMPORAL LOCK: preserve exact rigid aspect ratio ({ar_str}) "
            "and smooth frame-to-frame luminance with zero flashes, morphing, or stretch."
        )
        extra_neg.extend(
            [
                "no aspect ratio stretch",
                "no silhouette morphing",
                "no luminance flash",
                "no temporal flicker",
            ]
        )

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
            clauses.append(f"STRUCTURAL COMPONENT LOCK: preserve exact {feats}.")
        extra_neg.extend(["no hallucinated parts", "no missing cap", "no altered trim"])

    if categories.intersection(
        {DefectCategory.FRONT_BACK_INVERSION, DefectCategory.ZONE_VIOLATION}
    ):
        zo = bible.invariants.zone_ownership
        clauses.append(
            f"EXPLICIT ZONE LOCK (forbid 180-degree flip): front_only={zo.front_only}; "
            f"back_only={zo.back_only}. Maintain strict camera angle <= 30 degrees."
        )
        extra_neg.extend(["no 180-degree flip", "no front-back bleed", "no mirrored brand mark"])

    if not clauses:
        clauses.append(
            "Tighten canonical ProductBible adherence across typography, silhouette geometry, "
            "CIELAB surface color, and smooth temporal continuity."
        )

    return (clauses, extra_neg)


def _append_negatives(existing: str, additions: Sequence[str]) -> str:
    parts = [p.strip() for p in (existing or "").split(",") if p.strip()]
    seen = {p.lower() for p in parts}
    for item in additions:
        if item.lower() not in seen:
            seen.add(item.lower())
            parts.append(item)
    return ", ".join(parts)


def _should_split_rotation_shot(shot: ShotSpec, defects: Sequence[Defect], bible: ProductBible) -> bool:
    """Return True when L5 should split an impossible front+back rotation into two clean shots."""
    has_front_and_back = (
        ViewRole.FRONT in shot.required_views and ViewRole.BACK in shot.required_views
    )
    if not has_front_and_back:
        return False
    has_back_asset = bool(bible.assets_by_role(ViewRole.BACK))
    if not has_back_asset:
        return False
    zone_or_rotation_issue = any(
        d.category
        in {
            DefectCategory.FRONT_BACK_INVERSION,
            DefectCategory.ZONE_VIOLATION,
            DefectCategory.BRAND_TEXT_CORRUPTION,
            DefectCategory.LOGO_GARBLE,
            DefectCategory.SHAPE_MUTATION,
        }
        for d in defects
    )
    return zone_or_rotation_issue


def _build_split_front_back_shots(shot: ShotSpec, bible: ProductBible) -> list[ShotSpec]:
    """Split an impossible front+back rotation shot into deterministic front + back sub-shots."""
    front_zones = {
        TextZone.FRONT_TOP,
        TextZone.FRONT_CENTER,
        TextZone.FRONT_BOTTOM,
        TextZone.LABEL_ANY,
    }
    front_text_ids = [
        t.text_id for t in bible.invariants.must_preserve_text if t.zone in front_zones
    ]
    back_text_ids = [
        t.text_id for t in bible.invariants.must_preserve_text if t.zone == TextZone.BACK
    ]
    if not front_text_ids and bible.invariants.must_preserve_text:
        front_text_ids = [bible.invariants.must_preserve_text[0].text_id]

    alpha_asset = (
        bible.get_asset(bible.canonical_pack.alpha_cutout_asset_id)
        if bible.canonical_pack.alpha_cutout_asset_id
        else None
    )
    hero_front = bible.hero_front_asset
    back_assets = bible.assets_by_role(ViewRole.BACK)
    hero_back = back_assets[0] if back_assets else hero_front

    product_label = f"{bible.brand_name} {bible.product_name}".strip()
    half_dur = round(max(3.0, min(6.0, shot.duration_sec / 2.0)), 2)

    front_bindings = _merge_ref_bindings(
        [],
        [
            (hero_front, f"exact front hero view of {product_label}", RefPurpose.PRIMARY_PRODUCT),
            (alpha_asset, f"clean alpha cutout of {product_label}", RefPurpose.ALPHA_OVERLAY),
        ],
    )
    back_bindings = _merge_ref_bindings(
        [],
        [
            (hero_back, f"exact back view of {product_label}", RefPurpose.PRIMARY_PRODUCT),
        ],
    )

    # Ensure split shot_ids match `^shot_[0-9]{2,3}(_[a-z0-9]+)?$`
    m_prefix = re.match(r"^(shot_[0-9]{2,3})", shot.shot_id)
    base_prefix = m_prefix.group(1) if m_prefix else shot.shot_id
    front_id = f"{base_prefix}_front"
    back_id = f"{base_prefix}_back"

    front_shot = shot.model_copy(
        update={
            "shot_id": front_id,
            "scene_title": f"{shot.scene_title[:100]} (Front Split)",
            "duration_sec": half_dur,
            "shot_strategy": (
                ShotStrategy.HYBRID_COMPOSITE
                if alpha_asset is not None
                else ShotStrategy.STATIC_PACKSHOT_MOTION
            ),
            "provider": ProviderName.LOCAL_COMPOSITE,
            "model": (
                "ffmpeg-hybrid-alpha-composite-v1"
                if alpha_asset is not None
                else "ffmpeg-packshot-kenburns-v1"
            ),
            "camera_motion": CameraMotion.MICRO_PUSH,
            "motion_amplitude": 0.15,
            "required_views": [ViewRole.FRONT],
            "ref_bindings": front_bindings,
            "keyframe_spec": KeyframeSpec(
                required=False,
                generate_end_frame=False,
                start_keyframe_prompt=None,
                end_keyframe_prompt=None,
                keyframe_provider=ProviderName.LOCAL_COMPOSITE,
                keyframe_model="ffmpeg-packshot-keyframe-v1",
                min_keyframe_score=shot.keyframe_spec.min_keyframe_score,
            ),
            "video_prompt": VideoPrompt(
                positive_prompt=(
                    f"[REPAIR_PATCH L5_HYBRID_COMPOSITE_OR_SPLIT front_split] "
                    f"Clean front-only showcase of {product_label}; zero 180-degree rotation."
                ),
                invariant_lock_suffix=shot.video_prompt.invariant_lock_suffix,
                negative_prompt=shot.video_prompt.negative_prompt,
            ),
            "audit_overrides": AuditOverrides(
                min_score=shot.audit_overrides.min_score,
                active_text_ids=front_text_ids,
                active_color_ids=list(shot.audit_overrides.active_color_ids),
                active_feature_ids=list(shot.audit_overrides.active_feature_ids),
                sample_fps=shot.audit_overrides.sample_fps,
            ),
        }
    )

    back_shot = shot.model_copy(
        update={
            "shot_id": back_id,
            "sequence_index": shot.sequence_index + 1,
            "scene_title": f"{shot.scene_title[:100]} (Back Split)",
            "duration_sec": half_dur,
            "shot_strategy": ShotStrategy.STATIC_PACKSHOT_MOTION,
            "provider": ProviderName.LOCAL_COMPOSITE,
            "model": "ffmpeg-packshot-kenburns-v1",
            "camera_motion": CameraMotion.MICRO_PUSH,
            "motion_amplitude": 0.15,
            "required_views": [ViewRole.BACK],
            "ref_bindings": back_bindings,
            "keyframe_spec": KeyframeSpec(
                required=False,
                generate_end_frame=False,
                start_keyframe_prompt=None,
                end_keyframe_prompt=None,
                keyframe_provider=ProviderName.LOCAL_COMPOSITE,
                keyframe_model="ffmpeg-packshot-keyframe-v1",
                min_keyframe_score=shot.keyframe_spec.min_keyframe_score,
            ),
            "video_prompt": VideoPrompt(
                positive_prompt=(
                    f"[REPAIR_PATCH L5_HYBRID_COMPOSITE_OR_SPLIT back_split] "
                    f"Clean back-only ingredients/label showcase of {product_label}; zero flip."
                ),
                invariant_lock_suffix=shot.video_prompt.invariant_lock_suffix,
                negative_prompt=shot.video_prompt.negative_prompt,
            ),
            "audit_overrides": AuditOverrides(
                min_score=shot.audit_overrides.min_score,
                active_text_ids=back_text_ids or front_text_ids,
                active_color_ids=list(shot.audit_overrides.active_color_ids),
                active_feature_ids=[],
                sample_fps=shot.audit_overrides.sample_fps,
            ),
        }
    )

    return [front_shot, back_shot]


def plan_repair(
    *,
    bible: ProductBible,
    shot: ShotSpec,
    audit_report: AuditReport | None,
    from_candidate_id: str,
    to_candidate_id: str,
    from_attempt: int,
    to_attempt: int,
    repair_history: Sequence[RepairAction] = (),
    previous_defect_categories: Sequence[set[DefectCategory]] = (),
    previous_regressed: bool = False,
    allow_hybrid_composite_fallback: bool = True,
    force_repair_level: RepairLevel | None = None,
    prompt_override: str | None = None,
    strategy_override: ShotStrategy | None = None,
    provider_override: ProviderName | str | None = None,
    methodology_store: MethodologyStore | None = None,
    base_stack: BaseStackSpec | None = None,
    fast_mode: bool = False,
) -> RepairPlan:
    """Compile a surgical `RepairPlan` (`RepairAction` + mutated `ShotSpec`) from audit defects."""
    spec = base_stack or BaseStackSpec.load()
    store = methodology_store or load_methodology()
    repair_rules = store.get_rules_for_phase("repair")
    rule_ids = [r.rule_id for r in repair_rules] or ["METH-09", "METH-10"]

    defects = list(audit_report.defects) if audit_report is not None else []
    prioritized = _prioritize_defects(defects)
    is_manual = any(
        x is not None
        for x in (force_repair_level, prompt_override, strategy_override, provider_override)
    )

    chosen_level = select_next_repair_level(
        defects=prioritized,
        shot=shot,
        repair_history=repair_history,
        previous_defect_categories=previous_defect_categories,
        previous_regressed=previous_regressed,
        allow_hybrid_composite_fallback=allow_hybrid_composite_fallback,
        force_repair_level=force_repair_level,
    )

    clauses, extra_neg = _build_defect_prompt_clauses(prioritized, bible)
    patch_diff: dict[str, Any] = {}
    needs_kf_regen = False
    regenerate_end = False
    coverage_boost = 0.0
    split_shots: list[ShotSpec] | None = None

    updated = shot.model_copy(deep=True)
    product_label = f"{bible.brand_name} {bible.product_name}".strip()

    if chosen_level == RepairLevel.L1_PROMPT_PATCH:
        action_type = "tighten_invariant_and_negative_prompt"
        patch_tag = f"[REPAIR_PATCH {chosen_level.value} v{to_attempt}]"
        added_clause = f"{patch_tag} {' '.join(clauses)}"
        new_pos = f"{updated.video_prompt.positive_prompt.strip()} {added_clause}".strip()
        new_neg = _append_negatives(updated.video_prompt.negative_prompt, extra_neg)
        patch_diff["positive_prompt_appended"] = added_clause
        if new_neg != updated.video_prompt.negative_prompt:
            patch_diff["negative_prompt_added"] = extra_neg
        updated = updated.model_copy(
            update={
                "video_prompt": updated.video_prompt.model_copy(
                    update={"positive_prompt": new_pos, "negative_prompt": new_neg}
                )
            }
        )

    elif chosen_level == RepairLevel.L2_KEYFRAME_REANCHOR:
        action_type = "reanchor_multiref_keyframe_with_closeup"
        old_cov = updated.product_screen_coverage_pct
        new_cov = min(65.0, max(old_cov + 10.0, 48.0))
        coverage_boost = max(0.0, new_cov - old_cov)

        logo_asset = (
            bible.get_asset(bible.canonical_pack.logo_closeup_asset_id)
            if bible.canonical_pack.logo_closeup_asset_id
            else None
        )
        sheet_asset = (
            bible.get_asset(bible.canonical_pack.multi_view_sheet_asset_id)
            if bible.canonical_pack.multi_view_sheet_asset_id
            else None
        )
        new_bindings = _merge_ref_bindings(
            updated.ref_bindings,
            [
                (logo_asset, f"exact logo wordmark close-up of {bible.brand_name}", RefPurpose.LOGO_LOCK),
                (sheet_asset, f"canonical multi-view sheet of {product_label}", RefPurpose.MULTI_ANGLE_LOCK),
            ],
        )

        patch_tag = f"[REPAIR_PATCH {chosen_level.value} v{to_attempt}]"
        added_clause = (
            f"{patch_tag} Re-anchor multi-reference 2K keyframe at ~{int(new_cov)}% coverage. "
            f"{' '.join(clauses)}"
        )
        new_start_kf_prompt = (
            f"{(updated.keyframe_spec.start_keyframe_prompt or updated.video_prompt.positive_prompt).strip()} "
            f"{added_clause}"
        )
        new_pos = f"{updated.video_prompt.positive_prompt.strip()} {added_clause}".strip()
        new_neg = _append_negatives(updated.video_prompt.negative_prompt, extra_neg)

        patch_diff["product_screen_coverage_pct"] = [old_cov, new_cov]
        patch_diff["ref_bindings_count"] = [len(updated.ref_bindings), len(new_bindings)]
        patch_diff["keyframe_reanchor"] = True

        updated = updated.model_copy(
            update={
                "product_screen_coverage_pct": new_cov,
                "ref_bindings": new_bindings,
                "keyframe_spec": updated.keyframe_spec.model_copy(
                    update={
                        "required": True,
                        "start_keyframe_prompt": new_start_kf_prompt,
                    }
                ),
                "video_prompt": updated.video_prompt.model_copy(
                    update={"positive_prompt": new_pos, "negative_prompt": new_neg}
                ),
            }
        )
        needs_kf_regen = True
        regenerate_end = updated.keyframe_spec.generate_end_frame

    elif chosen_level == RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN:
        use_end = updated.provider != ProviderName.AUTODL
        strategy = ShotStrategy.FIRST_LAST_FRAME_LOCK if use_end else ShotStrategy.MULTI_REF_R2V
        action_type = "first_last_sandwich_and_halve_motion" if use_end else "multi_ref_and_halve_motion"
        old_strategy = updated.shot_strategy
        old_motion = updated.motion_amplitude
        old_cam = updated.camera_motion
        old_dur = updated.duration_sec

        new_motion = round(max(0.05, old_motion * 0.5), 3)
        new_cam = _CAMERA_DOWNGRADE.get(old_cam, CameraMotion.MICRO_PUSH)
        new_dur = round(max(3.0, old_dur - 1.0), 2) if old_dur > 4.0 else old_dur

        patch_tag = f"[REPAIR_PATCH {chosen_level.value} v{to_attempt}]"
        added_clause = (
            f"{patch_tag} Use {strategy.value}, halve motion amplitude to "
            f"<= {new_motion:.2f} ({new_cam.value}), lock camera angle <= 30 degrees. {' '.join(clauses)}"
        )
        end_kf_prompt = updated.keyframe_spec.end_keyframe_prompt or (
            f"KEYFRAME END — Clean 2K closing still frame after subtle {new_cam.value} for: "
            f"{updated.script_segment} {updated.video_prompt.invariant_lock_suffix}"
        )
        end_kf_prompt = f"{end_kf_prompt.strip()} {patch_tag}"
        new_pos = f"{updated.video_prompt.positive_prompt.strip()} {added_clause}".strip()
        new_neg = _append_negatives(updated.video_prompt.negative_prompt, extra_neg)

        patch_diff["shot_strategy"] = [old_strategy.value, strategy.value]
        patch_diff["motion_amplitude"] = [old_motion, new_motion]
        patch_diff["camera_motion"] = [old_cam.value, new_cam.value]
        patch_diff["generate_end_frame"] = [updated.keyframe_spec.generate_end_frame, use_end]
        if new_dur != old_dur:
            patch_diff["duration_sec"] = [old_dur, new_dur]

        updated = updated.model_copy(
            update={
                "shot_strategy": strategy,
                "motion_amplitude": new_motion,
                "camera_motion": new_cam,
                "duration_sec": new_dur,
                "keyframe_spec": updated.keyframe_spec.model_copy(
                    update={
                        "required": True,
                        "generate_end_frame": use_end,
                        "end_keyframe_prompt": end_kf_prompt if use_end else None,
                    }
                ),
                "video_prompt": updated.video_prompt.model_copy(
                    update={"positive_prompt": new_pos, "negative_prompt": new_neg}
                ),
            }
        )
        needs_kf_regen = True
        regenerate_end = use_end

    elif chosen_level == RepairLevel.L4_PROVIDER_STRATEGY_SWITCH:
        action_type = "switch_provider_model_and_strategy"
        old_provider = updated.provider
        old_model = updated.model
        old_strategy = updated.shot_strategy

        structural_categories = {
            DefectCategory.STRUCTURAL_HALLUCINATION,
            DefectCategory.MISSING_COMPONENT,
            DefectCategory.TRIM_HARDWARE_MISMATCH,
        }
        needs_multi_ref = bool({d.category for d in prioritized}.intersection(structural_categories))

        if old_provider == ProviderName.MOCK:
            # Stay offline in mock mode while switching strategy + model label cleanly
            new_provider = ProviderName.MOCK
            if needs_multi_ref or old_strategy == ShotStrategy.FIRST_LAST_FRAME_LOCK:
                new_strategy = ShotStrategy.MULTI_REF_R2V
                new_model = "mock-video-v1-r2v"
                gen_end = False
            else:
                new_strategy = ShotStrategy.FIRST_LAST_FRAME_LOCK
                new_model = "mock-video-v1-first-last"
                gen_end = True
        elif old_provider in (ProviderName.AUTODL, ProviderName.CANGYUAN, ProviderName.LOCAL_COMPOSITE):
            # Stay strictly inside authorized base stack (AutoDL + Cangyuan fallback model!)
            new_provider = ProviderName.AUTODL
            new_model = spec.workflow(fast_mode or old_model == spec.autodl_fast_workflow_id)
            if needs_multi_ref or old_strategy != ShotStrategy.MULTI_REF_R2V:
                new_strategy = ShotStrategy.MULTI_REF_R2V
                gen_end = False
            else:
                new_strategy = ShotStrategy.KEYFRAME_I2V
                gen_end = False
        else:
            new_provider = ProviderName.TOKENSFACTORY
            if needs_multi_ref:
                new_strategy = ShotStrategy.MULTI_REF_R2V
                new_model = "seedance2.5" if old_model != "seedance2.5" else "minimax-H3-cinema"
                gen_end = False
            elif old_strategy == ShotStrategy.MULTI_REF_R2V:
                new_strategy = ShotStrategy.FIRST_LAST_FRAME_LOCK
                new_model = "minimax-H3-first-last"
                gen_end = True
            elif old_model == "minimax-H3-first-last":
                new_strategy = ShotStrategy.MULTI_REF_R2V
                new_model = "minimax-H3-cinema"
                gen_end = False
            else:
                new_strategy = ShotStrategy.FIRST_LAST_FRAME_LOCK
                new_model = "minimax-H3-first-last"
                gen_end = True

        # Bind all canonical multi-view refs on L4 switch
        extra_ref_tuples: list[tuple[ProductAsset | None, str, RefPurpose]] = [
            (
                bible.get_asset(bible.canonical_pack.logo_closeup_asset_id)
                if bible.canonical_pack.logo_closeup_asset_id
                else None,
                f"exact brand wordmark of {bible.brand_name}",
                RefPurpose.LOGO_LOCK,
            ),
            (
                bible.get_asset(bible.canonical_pack.multi_view_sheet_asset_id)
                if bible.canonical_pack.multi_view_sheet_asset_id
                else None,
                f"canonical multi-view sheet of {product_label}",
                RefPurpose.MULTI_ANGLE_LOCK,
            ),
        ]
        new_bindings = _merge_ref_bindings(updated.ref_bindings, extra_ref_tuples)

        patch_tag = f"[REPAIR_PATCH {chosen_level.value} v{to_attempt}]"
        added_clause = (
            f"{patch_tag} Switch strategy {old_strategy.value}->{new_strategy.value} "
            f"and model {old_model}->{new_model}. {' '.join(clauses)}"
        )
        new_pos = f"{updated.video_prompt.positive_prompt.strip()} {added_clause}".strip()
        new_neg = _append_negatives(updated.video_prompt.negative_prompt, extra_neg)

        patch_diff["provider"] = [old_provider.value, new_provider.value]
        patch_diff["model"] = [old_model, new_model]
        patch_diff["shot_strategy"] = [old_strategy.value, new_strategy.value]

        kf_updates: dict[str, Any] = {
            "required": True,
            "generate_end_frame": gen_end,
        }
        if new_provider == ProviderName.AUTODL and updated.keyframe_spec.keyframe_provider == ProviderName.CANGYUAN:
            if spec.image_fallback_enabled and updated.keyframe_spec.keyframe_model != spec.cangyuan_image_fallback_model:
                kf_updates["keyframe_model"] = spec.cangyuan_image_fallback_model
                patch_diff["keyframe_model"] = [
                    updated.keyframe_spec.keyframe_model,
                    spec.cangyuan_image_fallback_model,
                ]

        updated = updated.model_copy(
            update={
                "provider": new_provider,
                "model": new_model,
                "shot_strategy": new_strategy,
                "ref_bindings": new_bindings,
                "keyframe_spec": updated.keyframe_spec.model_copy(update=kf_updates),
                "video_prompt": updated.video_prompt.model_copy(
                    update={"positive_prompt": new_pos, "negative_prompt": new_neg}
                ),
            }
        )
        needs_kf_regen = gen_end or "keyframe_model" in kf_updates
        regenerate_end = gen_end

    else:  # RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT
        if _should_split_rotation_shot(updated, prioritized, bible):
            action_type = "split_rotation_into_front_and_back_shots"
            split_shots = _build_split_front_back_shots(updated, bible)
            patch_diff["split_into_shot_ids"] = [s.shot_id for s in split_shots]
            patch_diff["provider"] = [updated.provider.value, ProviderName.LOCAL_COMPOSITE.value]
            patch_diff["shot_strategy"] = [
                updated.shot_strategy.value,
                ShotStrategy.STATIC_PACKSHOT_MOTION.value,
            ]
            # Also point `updated` cleanly to the front split for single-shot callers
            updated = split_shots[0].model_copy(update={"shot_id": shot.shot_id})
        else:
            alpha_asset = (
                bible.get_asset(bible.canonical_pack.alpha_cutout_asset_id)
                if bible.canonical_pack.alpha_cutout_asset_id
                else None
            )
            use_hybrid = alpha_asset is not None and updated.required_views != [ViewRole.BACK]
            new_strategy = (
                ShotStrategy.HYBRID_COMPOSITE
                if use_hybrid
                else ShotStrategy.STATIC_PACKSHOT_MOTION
            )
            new_model = (
                "ffmpeg-hybrid-alpha-composite-v1"
                if use_hybrid
                else "ffmpeg-packshot-kenburns-v1"
            )
            action_type = (
                "fallback_local_hybrid_alpha_composite"
                if use_hybrid
                else "fallback_local_static_packshot_motion"
            )
            new_motion = round(min(updated.motion_amplitude, 0.18), 3)
            new_bindings = _merge_ref_bindings(
                updated.ref_bindings,
                [
                    (
                        alpha_asset,
                        f"clean alpha cutout silhouette of {product_label}",
                        RefPurpose.ALPHA_OVERLAY,
                    )
                ]
                if use_hybrid
                else [],
            )

            patch_tag = f"[REPAIR_PATCH {chosen_level.value} v{to_attempt}]"
            added_clause = (
                f"{patch_tag} Fallback to deterministic local_composite ({new_strategy.value}) "
                f"using canonical product asset for >=99.5% fidelity."
            )
            new_pos = f"{updated.video_prompt.positive_prompt.strip()} {added_clause}".strip()

            patch_diff["provider"] = [updated.provider.value, ProviderName.LOCAL_COMPOSITE.value]
            patch_diff["model"] = [updated.model, new_model]
            patch_diff["shot_strategy"] = [updated.shot_strategy.value, new_strategy.value]
            patch_diff["motion_amplitude"] = [updated.motion_amplitude, new_motion]

            updated = updated.model_copy(
                update={
                    "provider": ProviderName.LOCAL_COMPOSITE,
                    "model": new_model,
                    "shot_strategy": new_strategy,
                    "camera_motion": CameraMotion.MICRO_PUSH,
                    "motion_amplitude": new_motion,
                    "ref_bindings": new_bindings,
                    "keyframe_spec": updated.keyframe_spec.model_copy(
                        update={"required": False, "generate_end_frame": False}
                    ),
                    "video_prompt": updated.video_prompt.model_copy(
                        update={"positive_prompt": new_pos}
                    ),
                }
            )
            needs_kf_regen = False
            regenerate_end = False

    # Apply explicit manual overrides (from `iterate_shot`) on top of the selected repair plan
    if prompt_override:
        override_text = prompt_override.strip()
        if "[repair" not in override_text.lower():
            override_text = f"[REPAIR_PATCH {chosen_level.value} manual_override] {override_text}"
        patch_diff["prompt_override"] = override_text
        updated = updated.model_copy(
            update={
                "video_prompt": updated.video_prompt.model_copy(
                    update={"positive_prompt": override_text}
                )
            }
        )

    if strategy_override is not None:
        strat = ShotStrategy(strategy_override)
        patch_diff["strategy_override"] = [updated.shot_strategy.value, strat.value]
        gen_end = strat == ShotStrategy.FIRST_LAST_FRAME_LOCK
        updated = updated.model_copy(
            update={
                "shot_strategy": strat,
                "keyframe_spec": updated.keyframe_spec.model_copy(
                    update={
                        "required": strat
                        not in (ShotStrategy.STATIC_PACKSHOT_MOTION, ShotStrategy.HYBRID_COMPOSITE),
                        "generate_end_frame": gen_end,
                    }
                ),
            }
        )
        if gen_end:
            needs_kf_regen = True
            regenerate_end = True

    if provider_override is not None:
        prov = ProviderName(provider_override)
        patch_diff["provider_override"] = [updated.provider.value, prov.value]
        default_model_map = {
            ProviderName.MOCK: "mock-video-v1",
            ProviderName.LOCAL_COMPOSITE: (
                "ffmpeg-hybrid-alpha-composite-v1"
                if updated.shot_strategy == ShotStrategy.HYBRID_COMPOSITE
                else "ffmpeg-packshot-kenburns-v1"
            ),
            ProviderName.AUTODL: spec.workflow(fast_mode),
            ProviderName.CANGYUAN: spec.workflow(fast_mode),
            ProviderName.HYPIT: "ffmpeg-packshot-kenburns-v1",
            ProviderName.TOKENSFACTORY: "minimax-H3-first-last",
            ProviderName.BLTCY: "veo3.1-components",
            ProviderName.MINIMAX_CLI: "MiniMax-Hailuo-2.3",
        }
        updated = updated.model_copy(
            update={
                "provider": prov,
                "model": default_model_map.get(prov, updated.model),
                "keyframe_spec": updated.keyframe_spec.model_copy(
                    update={
                        "keyframe_provider": (
                            ProviderName.MOCK
                            if prov == ProviderName.MOCK
                            else (
                                ProviderName.LOCAL_COMPOSITE
                                if prov in (ProviderName.LOCAL_COMPOSITE, ProviderName.HYPIT)
                                else (
                                    ProviderName.CANGYUAN
                                    if prov in (ProviderName.AUTODL, ProviderName.CANGYUAN)
                                    else updated.keyframe_spec.keyframe_provider
                                )
                            )
                        )
                    }
                ),
            }
        )

    # Compose clear rationale tracing defects -> escalation level -> methodology rules
    defect_summary = (
        ", ".join(
            f"{d.category.value}({d.severity.value})" for d in prioritized[:3]
        )
        if prioritized
        else "score below target / manual re-iteration"
    )
    regression_note = " Previous attempt regressed; rolled back to best candidate and strictly escalated." if previous_regressed else ""
    rationale = (
        f"Diagnosed [{defect_summary}]; applying {chosen_level.value} ({action_type}) "
        f"per {', '.join(rule_ids[:3])}.{regression_note}"
    )

    repair_action = RepairAction(
        repair_id=_make_repair_id(shot.shot_id, from_attempt, to_attempt, chosen_level),
        from_candidate_id=from_candidate_id,
        to_candidate_id=to_candidate_id,
        trigger_defect_ids=_extract_trigger_defect_ids(prioritized, is_manual_override=is_manual),
        repair_level=chosen_level,
        action_type=action_type[:80],
        rationale=rationale,
        patch_diff=patch_diff,
        applied_at=utc_now(),
    )

    return RepairPlan(
        repair_action=repair_action,
        updated_shot=updated,
        needs_keyframe_regen=needs_kf_regen,
        regenerate_end_frame=regenerate_end,
        coverage_boost_pct=coverage_boost,
        split_shots=split_shots,
        methodology_rule_ids=rule_ids,
    )


def build_escalation_report(
    *,
    reason: str,
    best_candidate_id: str | None,
    best_audit: AuditReport | None,
    shot: ShotSpec,
) -> EscalationReport:
    """Create a schema-valid `EscalationReport` with worst-frame evidence and studio/human fixes."""
    defects = list(best_audit.defects) if best_audit is not None else []
    prioritized = _prioritize_defects(defects)

    valid_def_pat = re.compile(r"^def_[a-z0-9_-]{1,48}$")
    remaining_ids = [d.defect_id for d in prioritized if valid_def_pat.match(d.defect_id)]

    evidence_frames: list[str] = []
    seen_frames: set[str] = set()
    for d in prioritized:
        if d.evidence_frame_path and d.evidence_frame_path not in seen_frames:
            seen_frames.add(d.evidence_frame_path)
            evidence_frames.append(d.evidence_frame_path)
    if not evidence_frames and best_audit is not None and best_audit.sampled_frames:
        evidence_frames.append(best_audit.sampled_frames[0].file_path)

    categories = {d.category for d in prioritized}
    human_actions: list[str] = []
    if categories.intersection({DefectCategory.LOGO_GARBLE, DefectCategory.BRAND_TEXT_CORRUPTION}):
        human_actions.append(
            "Provide a higher-resolution macro logo_closeup reference or composite the vector brand label in post-production."
        )
    if categories.intersection({DefectCategory.COLOR_SHIFT, DefectCategory.MATERIAL_DRIFT}):
        human_actions.append(
            "Verify canonical studio front photo white balance (5500K neutral) and consider L5 alpha composite over a graded scene plate."
        )
    if categories.intersection(
        {DefectCategory.ASPECT_DISTORTION, DefectCategory.SHAPE_MUTATION, DefectCategory.TEMPORAL_FLICKER}
    ):
        human_actions.append(
            f"Shorten shot '{shot.shot_id}' to <=3-4s with static/micro_push motion or re-render via local_composite with alpha_cutout.png."
        )
    if categories.intersection({DefectCategory.FRONT_BACK_INVERSION, DefectCategory.ZONE_VIOLATION}):
        human_actions.append(
            "Split 180°/360° rotation into separate front-only and back-only studio cuts instead of a single continuous spin."
        )
    if categories.intersection({DefectCategory.FORBIDDEN_TEXT, DefectCategory.HALLUCINATED_OVERLAY_TEXT}):
        human_actions.append(
            "Switch video provider with watermark=False verified and keep all subtitles/CTAs strictly in Stage 7 post-overlay."
        )
    if not human_actions:
        human_actions.append(
            f"Review worst evidence frames for '{shot.shot_id}' and run manual `iterate --force-level L5_HYBRID_COMPOSITE_OR_SPLIT` or studio reshoot."
        )

    return EscalationReport(
        reason=reason if len(reason) >= 3 else "Iteration cap exhausted before hitting target score.",
        best_candidate_id=best_candidate_id,
        remaining_defect_ids=remaining_ids,
        worst_evidence_frames=evidence_frames,
        recommended_human_actions=human_actions,
    )


__all__ = [
    "REPAIR_LEVEL_ORDER",
    "DEFECT_ESCALATION_LADDERS",
    "RepairPlan",
    "select_next_repair_level",
    "plan_repair",
    "build_escalation_report",
]
