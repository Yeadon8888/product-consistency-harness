"""Stage 2: Consistency-Aware Script-to-Shot Planner.

Compiles a `ProductBible` + user script into a schema-validated `ShotPlan`:
- Atomic 3-6s shot decomposition (`METH-02`)
- Risk tier classification (`L1_LOW`, `L2_MEDIUM`, `L3_HIGH`)
- Strategy & provider/model routing via `MethodologyStore` (`METH-03`, `METH-07`)
- Ordered `ref_bindings[]` slot assignment (`METH-04`)
- Invariant-locked positive + negative prompts with post-gen subtitle isolation (`METH-05`)
- Upfront CNY cost estimation vs `budget_cap_cny`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from consistency_harness.config import BaseStackSpec
from consistency_harness.methodology import MethodologyStore, load_methodology
from consistency_harness.models import (
    AspectRatio,
    AudioStrategy,
    AuditOverrides,
    CostEstimate,
    GlobalShotSpec,
    KeyframeSpec,
    MethodologyRef,
    ProductAsset,
    ProductBible,
    ProviderName,
    RefBinding,
    RefPurpose,
    RepairLevel,
    Resolution,
    RiskTier,
    ShotPlan,
    ShotSpec,
    ShotStrategy,
    SubtitleStrategy,
    TextZone,
    VideoPrompt,
    ViewRole,
    utc_now,
)
from consistency_harness.planner.script_parser import ScriptBeat, parse_script
from consistency_harness.schema_utils import dump_validated_json, validate_model

DEFAULT_GLOBAL_NEGATIVE_CONSTRAINTS: tuple[str, ...] = (
    "no subtitles",
    "no captions",
    "no on-screen text overlays",
    "no watermark",
    "no extra logos",
    "no deformed geometry",
    "no aspect ratio stretching",
    "no color shift",
    "no garbled typography",
)

# Live-verified rates from config/base_stack.yaml & docs/local_capabilities.md (CNY)
_KEYFRAME_UNIT_COST_CNY: dict[ProviderName, float] = {
    ProviderName.MOCK: 0.0,
    ProviderName.LOCAL_COMPOSITE: 0.0,
    ProviderName.HYPIT: 0.0,
    ProviderName.CANGYUAN: 0.015,
    ProviderName.AUTODL: 0.015,
    ProviderName.YUNWU: 0.25,
    ProviderName.TOKENSFACTORY: 0.30,
    ProviderName.BLTCY: 0.30,
    ProviderName.MINIMAX_CLI: 0.25,
}

_VIDEO_PER_SEC_COST_CNY: dict[str, float] = {
    "mock-video-v1": 0.0,
    "ffmpeg-packshot-kenburns-v1": 0.0,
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

_VIDEO_FLAT_COST_CNY: dict[str, float] = {
    "wan3": 11.00,
    "muse-video": 0.60,
}

_VLM_AUDIT_COST_PER_SHOT_CNY = 0.08


def classify_beat_risk_tier(beat: ScriptBeat) -> RiskTier:
    """Assign `L1_LOW`, `L2_MEDIUM`, or `L3_HIGH` based on motion & occlusion risk."""
    if beat.has_rotation or beat.is_ugc_or_tryon:
        return RiskTier.L3_HIGH
    if (
        beat.has_hand_interaction
        or beat.is_unboxing_or_pour
        or beat.shot_type in {"controlled_orbit", "hand_hold_reveal", "unboxing_or_pour"}
        or ViewRole.BACK in beat.required_views_hint
    ):
        return RiskTier.L2_MEDIUM
    return RiskTier.L1_LOW


def _build_ref_bindings(
    bible: ProductBible,
    required_views: list[ViewRole],
    risk_tier: RiskTier,
    strategy: ShotStrategy,
) -> list[RefBinding]:
    bindings: list[RefBinding] = []
    seen_ids: set[str] = set()

    def _bind(asset: ProductAsset | None, role_desc: str, purpose: RefPurpose) -> None:
        if asset is None or asset.asset_id in seen_ids:
            return
        seen_ids.add(asset.asset_id)
        slot = len(bindings) + 1
        bindings.append(
            RefBinding(
                slot_index=slot,
                asset_id=asset.asset_id,
                role_in_prompt=f"Image {slot}: {role_desc}"[:120],
                purpose=purpose,
            )
        )

    hero_front = bible.hero_front_asset
    logo_closeup = (
        bible.get_asset(bible.canonical_pack.logo_closeup_asset_id)
        if bible.canonical_pack.logo_closeup_asset_id
        else None
    )
    canonical_sheet = (
        bible.get_asset(bible.canonical_pack.multi_view_sheet_asset_id)
        if bible.canonical_pack.multi_view_sheet_asset_id
        else None
    )
    alpha_cutout = (
        bible.get_asset(bible.canonical_pack.alpha_cutout_asset_id)
        if bible.canonical_pack.alpha_cutout_asset_id
        else None
    )

    product_label = f"{bible.brand_name} {bible.product_name}".strip()

    # Slot 1: primary front hero (or pure back view if shot is exclusively back)
    if required_views == [ViewRole.BACK]:
        back_assets = bible.assets_by_role(ViewRole.BACK)
        if back_assets:
            _bind(back_assets[0], f"exact back view of {product_label}", RefPurpose.PRIMARY_PRODUCT)
        _bind(hero_front, f"exact front view reference of {product_label}", RefPurpose.MULTI_ANGLE_LOCK)
    else:
        _bind(hero_front, f"exact front hero view of {product_label}", RefPurpose.PRIMARY_PRODUCT)

    # Slot 2: logo close-up lock whenever front or logo is visible
    if logo_closeup and (
        ViewRole.FRONT in required_views or ViewRole.LOGO_CLOSEUP in required_views
    ):
        _bind(
            logo_closeup,
            f"exact brand wordmark and logo close-up of {bible.brand_name}",
            RefPurpose.LOGO_LOCK,
        )

    if identity := bible.metadata.get("identity_reference"):
        anchor = next(a for a in bible.assets if Path(a.file_path).name == identity)
        _bind(anchor, "approved identity and fit reference, preserve across shots", RefPurpose.SCENE_STYLE)

    # Requested non-front views available in the bible
    for view in required_views:
        if view in (ViewRole.FRONT, ViewRole.LOGO_CLOSEUP):
            continue
        if view == ViewRole.IN_USE and identity:
            continue
        matching = bible.assets_by_role(view)
        if matching:
            _bind(
                matching[0],
                f"exact {view.value} view of {product_label}",
                RefPurpose.MULTI_ANGLE_LOCK,
            )

    # Multi-view canonical sheet for L2/L3 or multi-angle shots
    if canonical_sheet and (risk_tier != RiskTier.L1_LOW or len(required_views) > 1):
        _bind(
            canonical_sheet,
            f"canonical multi-view reference sheet of {product_label}",
            RefPurpose.MULTI_ANGLE_LOCK,
        )

    # Clean alpha cutout for packshot or hybrid composite strategies
    if alpha_cutout and strategy in (
        ShotStrategy.STATIC_PACKSHOT_MOTION,
        ShotStrategy.HYBRID_COMPOSITE,
    ):
        _bind(
            alpha_cutout,
            f"clean alpha cutout silhouette of {product_label}",
            RefPurpose.ALPHA_OVERLAY,
        )

    # Safety net: guarantee >= 1 binding
    if not bindings and bible.assets:
        _bind(bible.assets[0], f"primary reference of {product_label}", RefPurpose.PRIMARY_PRODUCT)

    return bindings


def video_bindings(bindings: list[RefBinding], provider: ProviderName) -> str:
    """AutoDL places the verified opening image before all product references."""
    if provider != ProviderName.AUTODL:
        return "; ".join(rb.role_in_prompt for rb in bindings)
    return "; ".join([
        "Image 1: verified opening keyframe",
        *(f"Image {rb.slot_index + 1}: {rb.role_in_prompt.partition(': ')[2] or rb.role_in_prompt}"
          for rb in bindings),
    ])


def video_prompt_for_shot(shot: ShotSpec) -> str:
    prompt = shot.video_prompt.full_positive_prompt()
    if shot.provider != ProviderName.AUTODL:
        return prompt
    # Recompute at submission too. L2/L4 repairs can change the reference list.
    if prompt.startswith("REFERENCE BINDINGS: ") and ". SCENE: " in prompt:
        prompt = "SCENE: " + prompt.partition(". SCENE: ")[2]
    return f"REFERENCE BINDINGS: {video_bindings(shot.ref_bindings, shot.provider)}. {prompt}"


def validate_video_route(
    shot: ShotSpec, global_spec: GlobalShotSpec, ref_count: int, spec: BaseStackSpec | None,
) -> None:
    """Check the actual adapter contract offline, including the opening frame."""
    from ..providers.autodl import build_autodl_video_payload
    from ..providers.base import VideoGenRequest

    build_autodl_video_payload(VideoGenRequest(
        prompt=video_prompt_for_shot(shot), negative_prompt=shot.video_prompt.negative_prompt,
        model=shot.model, strategy=shot.shot_strategy, output_path=Path("preflight.mp4"),
        duration_sec=shot.duration_sec, resolution=global_spec.resolution.value,
        aspect_ratio=global_spec.aspect_ratio.value,
        reference_image_urls=[f"https://example.invalid/ref-{i}" for i in range(ref_count + 1)],
        last_frame_path=Path("unsupported.png") if (
            shot.keyframe_spec.generate_end_frame or shot.shot_strategy == ShotStrategy.FIRST_LAST_FRAME_LOCK
        ) else None,
    ), base_stack=spec)


def _compile_invariant_lock_suffix(
    bible: ProductBible,
    required_views: list[ViewRole],
) -> str:
    clauses: list[str] = []

    # 1. Exact brand / packaging text strings
    active_texts = _select_active_texts(bible, required_views)
    if active_texts:
        quoted = ", ".join(f'"{t.exact_text}"' for t in active_texts)
        clauses.append(f"EXACT TEXT LOCK (case-sensitive, zero spelling drift): {quoted}.")

    # 2. Exact CIELAB / Hex color palette + finish
    color_specs = ", ".join(
        f"{c.part_name}={c.hex} ({c.finish.value}, dE00<={c.max_delta_e_00:.1f})"
        for c in bible.invariants.color_palette
    )
    clauses.append(f"EXACT COLOR & FINISH LOCK: {color_specs}.")

    # 3. Geometry & silhouette rigidity
    ar_front = bible.invariants.geometry.canonical_aspect_ratios.front
    ar_clause = f"front aspect ratio {ar_front:.3f}" if ar_front else "canonical silhouette proportions"
    clauses.append(
        f"GEOMETRY LOCK ({bible.invariants.geometry.rigidity.value}): preserve exact {ar_clause} "
        f"(tolerance <= {bible.invariants.geometry.aspect_tolerance_pct:.1f}%)."
    )

    # 4. Zone ownership rules (front_only / back_only / bleed isolation)
    zones = bible.invariants.zone_ownership
    zone_parts: list[str] = []
    if zones.front_only:
        zone_parts.append(f"front_only=[{'; '.join(zones.front_only)}]")
    if zones.back_only:
        zone_parts.append(f"back_only=[{'; '.join(zones.back_only)}]")
    if zones.side_only:
        zone_parts.append(f"side_only=[{'; '.join(zones.side_only)}]")
    if zones.prohibited_bleed_rules:
        zone_parts.append("; ".join(zones.prohibited_bleed_rules))
    if zone_parts:
        clauses.append(f"ZONE OWNERSHIP LOCK: {' | '.join(zone_parts)}.")

    # 5. Mandatory structural features
    if bible.invariants.structural_features:
        feat_desc = "; ".join(
            f"{f.count}x {f.name} ({f.zone}) {f.description}" for f in bible.invariants.structural_features
        )
        clauses.append(f"STRUCTURAL FEATURES LOCK: {feat_desc}.")

    if not bible.metadata.get("visible_brand", True):
        clauses.append("No visible brand. Never invent a printed logo or label.")
    return " ".join(clauses)


def _compile_negative_prompt(
    bible: ProductBible,
    global_negatives: list[str],
) -> str:
    items: list[str] = list(global_negatives)
    for forbidden in bible.invariants.forbidden_text:
        items.append(f"no '{forbidden}'")
    items.extend(bible.invariants.prohibited_drifts)
    return ", ".join(dict.fromkeys(items))


def _select_active_texts(bible: ProductBible, required_views: list[ViewRole]):
    front_visible = any(
        v in required_views for v in (ViewRole.FRONT, ViewRole.LOGO_CLOSEUP, ViewRole.THREE_QUARTER)
    )
    back_visible = ViewRole.BACK in required_views
    packaging_visible = ViewRole.PACKAGING in required_views

    selected = []
    for txt in bible.invariants.must_preserve_text:
        if txt.zone in (TextZone.FRONT_TOP, TextZone.FRONT_CENTER, TextZone.FRONT_BOTTOM, TextZone.LABEL_ANY):
            if front_visible:
                selected.append(txt)
        elif txt.zone == TextZone.BACK:
            if back_visible:
                selected.append(txt)
        elif txt.zone == TextZone.PACKAGING:
            if packaging_visible:
                selected.append(txt)
        else:
            selected.append(txt)

    if not selected and bible.invariants.must_preserve_text and front_visible:
        selected = [bible.invariants.must_preserve_text[0]]
    return selected


def _select_active_feature_ids(bible: ProductBible, required_views: list[ViewRole]) -> list[str]:
    view_set = set(required_views)
    ids: list[str] = []
    for feat in bible.invariants.structural_features:
        if not feat.required_visibility_views or view_set.intersection(feat.required_visibility_views):
            ids.append(feat.feature_id)
    return ids


def _fallback_escalation_order(risk_tier: RiskTier) -> list[RepairLevel]:
    if risk_tier == RiskTier.L1_LOW:
        return [
            RepairLevel.L1_PROMPT_PATCH,
            RepairLevel.L2_KEYFRAME_REANCHOR,
            RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
            RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
            RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        ]
    return [
        RepairLevel.L1_PROMPT_PATCH,
        RepairLevel.L2_KEYFRAME_REANCHOR,
        RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
        RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
        RepairLevel.L5_HYBRID_COMPOSITE_OR_SPLIT,
    ]


def _estimate_shot_cost(shot: ShotSpec, *, spec: BaseStackSpec, resolution: Resolution = Resolution.P768) -> tuple[float, float, float]:
    # Keyframe cost
    kf_count = 0
    if shot.keyframe_spec.required:
        kf_count = 2 if shot.keyframe_spec.generate_end_frame else 1
    if shot.keyframe_spec.keyframe_provider == ProviderName.CANGYUAN:
        from ..providers.cangyuan import estimate_cangyuan_image_cost_cny
        kf_unit = estimate_cangyuan_image_cost_cny(shot.keyframe_spec.keyframe_model, spec)
    else:
        kf_unit = _KEYFRAME_UNIT_COST_CNY.get(shot.keyframe_spec.keyframe_provider, 0.25)
    kf_cny = round(kf_count * kf_unit, 4)

    # Video cost
    if shot.provider in (ProviderName.MOCK, ProviderName.LOCAL_COMPOSITE, ProviderName.HYPIT):
        vid_cny = 0.0
    elif shot.provider == ProviderName.AUTODL:
        from ..providers.autodl import estimate_autodl_video_cost_cny
        vid_cny = estimate_autodl_video_cost_cny(shot.duration_sec, resolution.value, base_stack=spec)
    elif shot.model in _VIDEO_FLAT_COST_CNY:
        vid_cny = _VIDEO_FLAT_COST_CNY[shot.model]
    else:
        rate = _VIDEO_PER_SEC_COST_CNY.get(shot.model, 0.25)
        vid_cny = round(rate * shot.duration_sec, 4)

    # VLM audit cost (primary agent-native Gemini is ¥0; reserve modest ¥0.03 Cangyuan fallback budget when live)
    if shot.provider == ProviderName.MOCK:
        vlm_cny = 0.0
    elif shot.provider in (ProviderName.AUTODL, ProviderName.CANGYUAN, ProviderName.LOCAL_COMPOSITE):
        vlm_cny = spec.vision_cost_cny
    else:
        vlm_cny = _VLM_AUDIT_COST_PER_SHOT_CNY
    return (kf_cny, vid_cny, vlm_cny)


def plan_shots(
    bible: ProductBible,
    script_input: str | dict[str, Any] | list[Any],
    *,
    plan_id: str | None = None,
    aspect_ratio: AspectRatio | str | None = None,
    resolution: Resolution | str = Resolution.P768,
    fps: int = 24,
    budget_cap_cny: float = 30.0,
    provider_override: ProviderName | str | None = None,
    fast_mode: bool = False,
    methodology_store: MethodologyStore | None = None,
    base_stack: BaseStackSpec | None = None,
    audio_strategy: AudioStrategy | str = AudioStrategy.EXTERNAL_TTS,
    subtitle_strategy: SubtitleStrategy | str = SubtitleStrategy.POST_RENDER_LOCAL,
    style_guide: str = "",
    output_path: Path | str | None = None,
) -> ShotPlan:
    """Compile a validated `ProductBible` + user script into a schema-valid `ShotPlan`."""
    if not bible.gate_g1_status.passed:
        issues = "; ".join(bible.gate_g1_status.blocking_issues) or "Gate G1 not passed"
        raise ValueError(f"Cannot plan shots before Gate G1 passes: {issues}")

    spec = base_stack or BaseStackSpec.load()
    store = methodology_store or load_methodology()
    beats = parse_script(script_input, enforce_atomic_window=True)

    resolved_ar = AspectRatio(aspect_ratio) if aspect_ratio else bible.user_requirements.target_aspect_ratio
    resolved_res = Resolution(resolution)
    resolved_audio = AudioStrategy(audio_strategy)
    resolved_sub = SubtitleStrategy(subtitle_strategy)
    target_score = bible.user_requirements.target_consistency_score

    global_negatives = list(DEFAULT_GLOBAL_NEGATIVE_CONSTRAINTS)
    for rule in bible.user_requirements.compliance_rules:
        if rule not in global_negatives:
            global_negatives.append(rule)

    shots: list[ShotSpec] = []
    rule_to_shots: dict[str, list[str]] = {}
    total_kf_cny = 0.0
    total_vid_cny = 0.0
    total_vlm_cny = 0.0

    for idx, beat in enumerate(beats, start=1):
        shot_id = f"shot_{idx:02d}"
        risk_tier = classify_beat_risk_tier(beat)
        rec = store.recommend_strategy(
            risk_tier=risk_tier,
            shot_type=beat.shot_type,
            has_micro_text=beat.has_micro_text_focus,
            provider_override=provider_override,
            fast_mode=fast_mode,
            base_stack=spec,
        )

        # Ensure required_views always has >=1 entry
        required_views = list(beat.required_views_hint) or [ViewRole.FRONT]
        ref_bindings = _build_ref_bindings(bible, required_views, risk_tier, rec.shot_strategy)

        slot_summary = "; ".join(rb.role_in_prompt for rb in ref_bindings)
        invariant_suffix = _compile_invariant_lock_suffix(bible, required_views)
        negative_prompt = _compile_negative_prompt(bible, global_negatives)

        positive_prompt = (
            f"REFERENCE BINDINGS: {video_bindings(ref_bindings, rec.provider)}. "
            f"SCENE: {beat.description} "
            f"CAMERA: {rec.camera_motion.value} (motion amplitude <= {rec.motion_amplitude:.2f}), "
            f"product fills ~{int(rec.recommended_coverage_pct)}% of frame in crisp neutral studio lighting. "
            f"Do NOT render any subtitles, captions, or watermarks."
        )
        if style_guide:
            positive_prompt = f"{positive_prompt} STYLE: {style_guide}."

        start_kf_prompt = (
            f"KEYFRAME START — {slot_summary}. "
            f"Clean 2K still frame opening for: {beat.description} "
            f"{invariant_suffix} Negative: {negative_prompt}"
        )
        end_kf_prompt = (
            f"KEYFRAME END — {slot_summary}. "
            f"Clean 2K closing frame after {rec.camera_motion.value} for: {beat.description} "
            f"{invariant_suffix} Negative: {negative_prompt}"
            if rec.require_end_frame
            else None
        )

        active_texts = _select_active_texts(bible, required_views)
        audit_overrides = AuditOverrides(
            min_score=target_score,
            active_text_ids=[t.text_id for t in active_texts],
            active_color_ids=[c.color_id for c in bible.invariants.color_palette],
            active_feature_ids=_select_active_feature_ids(bible, required_views),
            sample_fps=2.5 if risk_tier == RiskTier.L3_HIGH else 2.0,
        )

        shot = ShotSpec(
            shot_id=shot_id,
            sequence_index=idx,
            scene_title=beat.title,
            script_segment=beat.description,
            voiceover_text=beat.voiceover_text,
            post_subtitle_text=(
                beat.subtitle_text
                if resolved_sub == SubtitleStrategy.POST_RENDER_LOCAL
                else None
            ),
            duration_sec=beat.duration_sec,
            risk_tier=risk_tier,
            shot_strategy=rec.shot_strategy,
            provider=rec.provider,
            model=rec.model,
            camera_motion=rec.camera_motion,
            motion_amplitude=rec.motion_amplitude,
            product_screen_coverage_pct=rec.recommended_coverage_pct,
            required_views=required_views,
            ref_bindings=ref_bindings,
            keyframe_spec=KeyframeSpec(
                required=rec.require_start_keyframe,
                generate_end_frame=rec.require_end_frame,
                start_keyframe_prompt=start_kf_prompt if rec.require_start_keyframe else None,
                end_keyframe_prompt=end_kf_prompt,
                keyframe_provider=rec.keyframe_provider,
                keyframe_model=rec.keyframe_model,
                min_keyframe_score=target_score,
            ),
            video_prompt=VideoPrompt(
                positive_prompt=positive_prompt,
                invariant_lock_suffix=invariant_suffix,
                negative_prompt=negative_prompt,
            ),
            audit_overrides=audit_overrides,
            fallback_escalation_order=_fallback_escalation_order(risk_tier),
        )
        shots.append(shot)

        kf_cny, vid_cny, vlm_cny = _estimate_shot_cost(shot, spec=spec, resolution=resolved_res)
        total_kf_cny += kf_cny
        total_vid_cny += vid_cny
        total_vlm_cny += vlm_cny

        # Track methodology rule provenance per shot
        shot_rule_ids = list(rec.applied_rule_ids)
        if "METH-01" not in shot_rule_ids:
            shot_rule_ids.insert(0, "METH-01")
        for rid in shot_rule_ids:
            rule_to_shots.setdefault(rid, []).append(shot_id)

    # Assemble methodology_refs[] with traceable summaries
    methodology_refs: list[MethodologyRef] = []
    for rid, applied_shots in sorted(rule_to_shots.items()):
        rule = store.get_rule(rid)
        summary = (
            f"{rule.title}: {rule.prescription}"[:300]
            if rule is not None
            else f"Applied empirical consistency rule {rid}"
        )
        methodology_refs.append(
            MethodologyRef(
                rule_id=rid,
                summary=summary,
                applied_to_shots=applied_shots,
            )
        )

    total_duration = round(sum(s.duration_sec for s in shots), 2)
    total_cny = round(total_kf_cny + total_vid_cny + total_vlm_cny, 4)

    source_script_str = (
        script_input
        if isinstance(script_input, str)
        else json.dumps(script_input, ensure_ascii=False, indent=2)
    )
    resolved_plan_id = plan_id or _make_plan_id(bible.product_id, source_script_str)

    plan = ShotPlan(
        plan_id=resolved_plan_id,
        product_id=bible.product_id,
        bible_manifest_sha256=bible.canonical_pack.manifest_sha256,
        created_at=utc_now(),
        source_script=source_script_str,
        global_spec=GlobalShotSpec(
            aspect_ratio=resolved_ar,
            resolution=resolved_res,
            fps=fps,
            target_total_duration_sec=min(total_duration, 180.0),
            target_consistency_score=target_score,
            style_guide=style_guide,
            negative_constraints=global_negatives,
            audio_strategy=resolved_audio,
            subtitle_strategy=resolved_sub,
        ),
        methodology_refs=methodology_refs,
        shots=shots,
        cost_estimate=CostEstimate(
            keyframe_cny=round(total_kf_cny, 4),
            video_cny=round(total_vid_cny, 4),
            vlm_audit_cny=round(total_vlm_cny, 4),
            total_cny=total_cny,
            budget_cap_cny=round(budget_cap_cny, 4),
            within_budget=total_cny <= budget_cap_cny + 1e-9,
        ),
        metadata={
            "methodology_loaded_from_file": store.loaded_from_file,
            "provider_override": str(provider_override) if provider_override else None,
            "fast_mode": bool(fast_mode),
            "autodl_workflow": spec.workflow(fast_mode),
            "model_route": spec.route_summary(fast_mode),
            "shot_count": len(shots),
            "master_lock_sha256": bible.metadata.get("master_lock_sha256"),
            "missing_views": {
                s.shot_id: missing for s in shots
                if (missing := [v.value for v in s.required_views if not bible.assets_by_role(v)])
            },
        },
    )

    from ..providers.base import CapabilityMismatchError

    issues = {}
    for shot in shots:
        if shot.provider != ProviderName.AUTODL:
            continue
        try:
            validate_video_route(shot, plan.global_spec, len(shot.ref_bindings), spec)
        except CapabilityMismatchError as exc:
            issues[shot.shot_id] = str(exc)
        if (shot.keyframe_spec.keyframe_provider == ProviderName.CANGYUAN
                and len(shot.ref_bindings) > spec.cangyuan_image_default_max_refs):
            issues[shot.shot_id] = (
                f"{spec.cangyuan_image_default_model} supports at most "
                f"{spec.cangyuan_image_default_max_refs} reference images, got {len(shot.ref_bindings)}. "
                + issues.get(shot.shot_id, "")
            ).strip()
    plan.metadata["route_issues"] = issues
    validate_model(plan, schema_name="shot_plan")

    if output_path is not None:
        dump_validated_json(plan, output_path, schema_name="shot_plan")

    return plan


def _make_plan_id(product_id: str, script_text: str) -> str:
    digest = hashlib.sha256(f"{product_id}:{script_text}".encode("utf-8")).hexdigest()[:10]
    short_prod = product_id[:24]
    return f"plan_{short_prod}_{digest}"[:68]


__all__ = [
    "DEFAULT_GLOBAL_NEGATIVE_CONSTRAINTS",
    "classify_beat_risk_tier",
    "plan_shots",
]
