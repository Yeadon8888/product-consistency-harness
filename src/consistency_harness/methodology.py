"""Empirical methodology rule loader and consistency strategy recommender.

Loads verified rules from `docs/methodology_rules.json` when available and
provides battle-tested built-in fallback rules (`METH-01`..`METH-10`) so the
planner, inspector, and repair controller work identically before and after
Phase 2 corpus synthesis populates `docs/methodology_rules.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from consistency_harness.config import BaseStackSpec
from consistency_harness.models import (
    CameraMotion,
    ProviderName,
    RiskTier,
    ShotStrategy,
)
from consistency_harness.schema_utils import get_project_root

MethodologyPhase = Literal["bible", "planner", "keyframe", "video", "inspector", "repair"]


class MethodologyRule(BaseModel):
    model_config = ConfigDict(extra="ignore")

    rule_id: str = Field(min_length=2, max_length=40)
    title: str = Field(min_length=2, max_length=160)
    phase: MethodologyPhase
    trigger_condition: str = Field(min_length=3, max_length=400)
    prescription: str = Field(min_length=3, max_length=600)
    evidence_post_ids: list[str] = Field(default_factory=list)
    priority: int = Field(default=1, ge=1, le=10)
    tags: list[str] = Field(default_factory=list)


class StrategyRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shot_strategy: ShotStrategy
    provider: ProviderName
    model: str
    camera_motion: CameraMotion
    motion_amplitude: float = Field(ge=0.0, le=1.0)
    require_start_keyframe: bool
    require_end_frame: bool
    keyframe_provider: ProviderName
    keyframe_model: str
    recommended_coverage_pct: float = Field(ge=5.0, le=100.0)
    applied_rule_ids: list[str] = Field(default_factory=list)
    rationale: str


BUILTIN_METHODOLOGY_RULES: tuple[MethodologyRule, ...] = (
    MethodologyRule(
        rule_id="METH-01",
        title="Single-Source Immutable Product Bible & Gate G1",
        phase="bible",
        trigger_condition="Before any keyframe or video generation begins.",
        prescription=(
            "Lock canonical multi-view sheet, alpha cutout, SHA-256 asset digests, "
            "exact OCR must_preserve_text, CIELAB D65 color palette, foreground aspect "
            "ratios, and front/back zone ownership in product_bible.json."
        ),
        priority=1,
        tags=["bible", "g1", "invariants"],
    ),
    MethodologyRule(
        rule_id="METH-02",
        title="Atomic 3-6s Shot Slicing",
        phase="planner",
        trigger_condition="Any script beat longer than 6 seconds where product fidelity matters.",
        prescription=(
            "Slice long scenes into independent 3-6 second atomic shots to prevent "
            "exponential diffusion drift in geometry, brand typography, and surface color."
        ),
        priority=1,
        tags=["planner", "duration", "anti_drift"],
    ),
    MethodologyRule(
        rule_id="METH-03",
        title="Risk-Tiered Strategy & Provider Routing",
        phase="planner",
        trigger_condition="Every planned shot classified into L1_LOW, L2_MEDIUM, or L3_HIGH.",
        prescription=(
            "Route L1 hero/packshots to static_packshot_motion or first_last_frame_lock; "
            "L2 controlled orbit/hand-hold/unboxing to first_last_frame_lock or multi_ref_r2v; "
            "L3 180/360 rotation or active UGC demo to multi_ref_r2v with L5 hybrid/split fallback."
        ),
        priority=1,
        tags=["planner", "risk_tier", "routing"],
    ),
    MethodologyRule(
        rule_id="METH-04",
        title="Ordered Reference Slot Binding & Zone Ownership Lock",
        phase="planner",
        trigger_condition="Multi-reference image or video generation with >1 product view.",
        prescription=(
            "Bind explicit slot indices (Image 1 = front view, Image 2 = logo close-up, "
            "Image 3+ = side/back/canonical sheet) and explicitly state front_only vs "
            "back_only zone isolation in every prompt."
        ),
        priority=1,
        tags=["planner", "ref_bindings", "zone_ownership"],
    ),
    MethodologyRule(
        rule_id="METH-05",
        title="Post-Generation Text & Subtitle Isolation",
        phase="planner",
        trigger_condition="Any script containing subtitles, promotional callouts, or CTAs.",
        prescription=(
            "Strictly forbid AI video models from rendering subtitles, captions, badges, "
            "or watermarks; render all copy deterministically in Stage 7 assembly."
        ),
        priority=1,
        tags=["planner", "subtitles", "negative_prompt"],
    ),
    MethodologyRule(
        rule_id="METH-06",
        title="Pre-Video Zero-Waste Keyframe Anchor Gate",
        phase="keyframe",
        trigger_condition="Before launching paid video diffusion for any keyframe-anchored shot.",
        prescription=(
            "Synthesize 2K multi-ref start (and end) keyframes first and audit them to >=99% "
            "consistency before animating, stopping 80%+ of defects at ~¥0.25 instead of video cost."
        ),
        priority=1,
        tags=["keyframe", "gate", "cost_control"],
    ),
    MethodologyRule(
        rule_id="METH-07",
        title="Micro-Text & Rigid Packshot Protection",
        phase="video",
        trigger_condition="Shot features ultra-small packaging copy, hero logo close-up, or rigid tabletop reveal.",
        prescription=(
            "Prefer static_packshot_motion (local_composite) or first_last_frame_lock "
            "(minimax-H3-first-last) with motion_amplitude <= 0.25 and product coverage >= 35%."
        ),
        priority=1,
        tags=["video", "micro_text", "packshot", "ocr"],
    ),
    MethodologyRule(
        rule_id="METH-08",
        title="Deterministic-First Audit with Hard-Fail Vetoes",
        phase="inspector",
        trigger_condition="Every generated keyframe, shot clip, and final assembled video.",
        prescription=(
            "Run ¥0 dense frame extraction, local OCR, CIEDE2000 Delta-E, silhouette/aspect, "
            "and adjacent SSIM before side-by-side VLM audit; veto any critical defect regardless "
            "of overall aesthetics."
        ),
        priority=1,
        tags=["inspector", "deterministic", "hard_fail"],
    ),
    MethodologyRule(
        rule_id="METH-09",
        title="5-Level Defect-to-Repair Escalation Ladder",
        phase="repair",
        trigger_condition="Any shot scoring below target_score (99.0) or triggering critical/major defects.",
        prescription=(
            "Map exact defects through L1 prompt patch -> L2 keyframe re-anchor -> "
            "L3 end-frame sandwich & 50% motion cut -> L4 provider/strategy switch -> "
            "L5 deterministic hybrid alpha composite or front/back shot split."
        ),
        priority=1,
        tags=["repair", "escalation", "closed_loop"],
    ),
    MethodologyRule(
        rule_id="METH-10",
        title="Monotonic Pareto Best-Candidate Retention & Anti-Regression",
        phase="repair",
        trigger_condition="Multi-attempt self-iteration loop per shot.",
        prescription=(
            "Rank candidates lexicographically by (passed, -critical, -major, score, -minor); "
            "always branch repairs from the Pareto-best candidate and strictly escalate repair "
            "level when an attempt regresses."
        ),
        priority=1,
        tags=["repair", "pareto", "anti_regression"],
    ),
)


class MethodologyStore:
    """In-memory queryable repository of empirical consistency rules."""

    def __init__(
        self,
        rules: list[MethodologyRule],
        *,
        source_path: Path | None = None,
        loaded_from_file: bool = False,
    ) -> None:
        self._rules = sorted(rules, key=lambda r: (r.priority, r.rule_id))
        self._by_id = {r.rule_id: r for r in self._rules}
        self.source_path = source_path
        self.loaded_from_file = loaded_from_file

    @classmethod
    def load(cls, rules_path: Path | str | None = None) -> MethodologyStore:
        path = (
            Path(rules_path)
            if rules_path is not None
            else (get_project_root() / "docs" / "methodology_rules.json")
        )
        builtin_map = {r.rule_id: r for r in BUILTIN_METHODOLOGY_RULES}

        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                items = raw.get("rules", []) if isinstance(raw, dict) else raw
                if isinstance(items, list) and items:
                    parsed: dict[str, MethodologyRule] = dict(builtin_map)
                    for entry in items:
                        if not isinstance(entry, dict):
                            continue
                        # Normalize slightly different Phase 2 synthesis key variants gracefully
                        normalized = _normalize_external_rule(entry)
                        if normalized is not None:
                            parsed[normalized.rule_id] = normalized
                    return cls(
                        list(parsed.values()),
                        source_path=path,
                        loaded_from_file=True,
                    )
            except (OSError, ValueError, KeyError):
                # Fall back cleanly to built-in rules if external JSON is malformed
                pass

        return cls(
            list(BUILTIN_METHODOLOGY_RULES),
            source_path=path,
            loaded_from_file=False,
        )

    def all_rules(self) -> list[MethodologyRule]:
        return list(self._rules)

    def get_rule(self, rule_id: str) -> MethodologyRule | None:
        return self._by_id.get(rule_id)

    def get_rules_for_phase(self, phase: MethodologyPhase | str) -> list[MethodologyRule]:
        target = str(phase).lower()
        return [r for r in self._rules if r.phase == target]

    def recommend_strategy(
        self,
        risk_tier: RiskTier | str,
        shot_type: str,
        has_micro_text: bool = False,
        *,
        provider_override: ProviderName | str | None = None,
        fast_mode: bool = False,
        base_stack: BaseStackSpec | None = None,
    ) -> StrategyRecommendation:
        """Select optimal consistency-first strategy, provider/model, and motion budget."""
        tier = RiskTier(risk_tier)
        shot_kind = (shot_type or "").lower()
        applied: list[str] = ["METH-02", "METH-03", "METH-04", "METH-05"]
        spec = base_stack or BaseStackSpec.load()
        autodl_wf = spec.workflow(fast_mode)

        is_packshot_like = any(
            kw in shot_kind
            for kw in (
                "packshot",
                "hero",
                "logo",
                "closeup",
                "close_up",
                "close-up",
                "tabletop",
                "studio",
                "macro",
                "label",
                "特写",
                "静物",
                "定格",
            )
        )
        is_orbit_or_hand = any(
            kw in shot_kind
            for kw in (
                "orbit",
                "pan",
                "hand",
                "hold",
                "unbox",
                "pour",
                "环绕",
                "手持",
                "开箱",
                "倒出",
            )
        )

        if tier == RiskTier.L1_LOW:
            applied.append("METH-07")
            if has_micro_text and is_packshot_like:
                strategy = ShotStrategy.STATIC_PACKSHOT_MOTION
                provider = ProviderName.LOCAL_COMPOSITE
                model = "ffmpeg-packshot-kenburns-v1"
                camera_motion = CameraMotion.MICRO_PUSH
                motion_amplitude = 0.15
                require_start = True
                require_end = False
                coverage = 45.0
                rationale = (
                    "L1 rigid packshot with micro-text: deterministic 2.5D motion over "
                    "a verified 2K keyframe eliminates typography drift completely (METH-07)."
                )
            else:
                strategy = ShotStrategy.FIRST_LAST_FRAME_LOCK
                provider = ProviderName.AUTODL
                model = autodl_wf
                camera_motion = CameraMotion.MICRO_PUSH if is_packshot_like else CameraMotion.STATIC
                motion_amplitude = 0.22
                require_start = True
                require_end = True
                coverage = 40.0
                rationale = (
                    "L1 hero/studio reveal: 2K Cangyuan keyframe anchors + AutoDL ComfyUI "
                    f"({autodl_wf}) with low motion budget <=0.25 (METH-03, METH-06)."
                )
        elif tier == RiskTier.L2_MEDIUM:
            applied.append("METH-06")
            if has_micro_text or not is_orbit_or_hand:
                strategy = ShotStrategy.FIRST_LAST_FRAME_LOCK
                provider = ProviderName.AUTODL
                model = autodl_wf
                camera_motion = (
                    CameraMotion.CONTROLLED_ORBIT if "orbit" in shot_kind or "环绕" in shot_kind else CameraMotion.SLOW_PAN
                )
                motion_amplitude = 0.42
                require_start = True
                require_end = True
                coverage = 35.0
                rationale = (
                    "L2 controlled action/reveal: verified Cangyuan 2K anchors + AutoDL "
                    f"({autodl_wf}) bounds intermediate motion while preserving logo/silhouette (METH-03, METH-06)."
                )
            else:
                strategy = ShotStrategy.MULTI_REF_R2V
                provider = ProviderName.AUTODL
                model = autodl_wf
                camera_motion = (
                    CameraMotion.CONTROLLED_ORBIT if "orbit" in shot_kind or "环绕" in shot_kind else CameraMotion.SLOW_PAN
                )
                motion_amplitude = 0.48
                require_start = True
                require_end = False
                coverage = 32.0
                rationale = (
                    f"L2 multi-angle hand/orbit interaction: AutoDL ({autodl_wf}) multi-ref "
                    "binds front, side, and logo references cleanly within moderate motion <=0.50 (METH-03, METH-04)."
                )
        else:  # L3_HIGH
            applied.extend(["METH-06", "METH-09"])
            strategy = ShotStrategy.MULTI_REF_R2V
            provider = ProviderName.AUTODL
            model = autodl_wf
            camera_motion = (
                CameraMotion.CONTROLLED_ORBIT
                if any(k in shot_kind for k in ("rotate", "spin", "360", "180", "旋转", "翻转"))
                else CameraMotion.HANDHELD_MILD
            )
            motion_amplitude = 0.65
            require_start = True
            require_end = False
            coverage = 30.0
            rationale = (
                f"L3 high-motion/multi-angle demo: AutoDL ({autodl_wf}) multi-ref R2V binding "
                "all canonical angles (up to 9 refs) with Cangyuan 2K anchor and L5 hybrid/split fallback."
            )

        if require_start:
            if "METH-06" not in applied:
                applied.append("METH-06")

        kf_provider = ProviderName.CANGYUAN
        kf_model = spec.cangyuan_image_default_model

        if provider_override is not None:
            override = ProviderName(provider_override)
            if override == ProviderName.MOCK:
                provider = ProviderName.MOCK
                model = "mock-video-v1"
                kf_provider = ProviderName.MOCK
                kf_model = "mock-keyframe-v1"
            elif override == ProviderName.LOCAL_COMPOSITE:
                provider = ProviderName.LOCAL_COMPOSITE
                model = "ffmpeg-packshot-kenburns-v1"
                strategy = (
                    ShotStrategy.STATIC_PACKSHOT_MOTION
                    if tier == RiskTier.L1_LOW
                    else ShotStrategy.HYBRID_COMPOSITE
                )
                kf_provider = ProviderName.MOCK
                kf_model = "mock-keyframe-v1"
            elif override == ProviderName.AUTODL:
                provider = ProviderName.AUTODL
                model = autodl_wf
                kf_provider = ProviderName.CANGYUAN
                kf_model = spec.cangyuan_image_default_model
            elif override == ProviderName.CANGYUAN:
                provider = ProviderName.AUTODL
                model = autodl_wf
                kf_provider = ProviderName.CANGYUAN
                kf_model = spec.cangyuan_image_default_model
            elif override == ProviderName.BLTCY:
                provider = ProviderName.BLTCY
                model = "veo3.1-components"
                kf_provider = ProviderName.YUNWU
                kf_model = "gemini-3.1-flash-image-preview"
            elif override == ProviderName.MINIMAX_CLI:
                provider = ProviderName.MINIMAX_CLI
                model = "MiniMax-Hailuo-2.3"
                kf_provider = ProviderName.YUNWU
                kf_model = "gemini-3.1-flash-image-preview"
            elif override == ProviderName.TOKENSFACTORY:
                provider = ProviderName.TOKENSFACTORY
                kf_provider = ProviderName.YUNWU
                kf_model = "gemini-3.1-flash-image-preview"
                if strategy == ShotStrategy.STATIC_PACKSHOT_MOTION:
                    strategy = ShotStrategy.FIRST_LAST_FRAME_LOCK
                    model = "minimax-H3-first-last"
                    require_end = True
                elif tier == RiskTier.L3_HIGH:
                    model = "seedance2.5"
                elif strategy == ShotStrategy.MULTI_REF_R2V:
                    model = "minimax-H3-cinema"
                else:
                    model = "minimax-H3-first-last"

        # Neither approved AutoDL workflow has a dedicated end-frame input.
        if provider == ProviderName.AUTODL and require_end:
            strategy = ShotStrategy.MULTI_REF_R2V
            require_end = False
            rationale = "AutoDL multi-reference with a verified opening anchor and reduced motion."

        # Deduplicate applied_rule_ids preserving order, retaining only existing rules
        unique_applied = [
            rid for rid in dict.fromkeys(applied) if rid in self._by_id
        ]

        return StrategyRecommendation(
            shot_strategy=strategy,
            provider=provider,
            model=model,
            camera_motion=camera_motion,
            motion_amplitude=motion_amplitude,
            require_start_keyframe=require_start,
            require_end_frame=require_end,
            keyframe_provider=kf_provider,
            keyframe_model=kf_model,
            recommended_coverage_pct=coverage,
            applied_rule_ids=unique_applied,
            rationale=rationale,
        )


def _normalize_external_rule(entry: dict) -> MethodologyRule | None:
    rule_id = str(entry.get("rule_id") or entry.get("id") or "").strip()
    phase = str(entry.get("phase") or "planner").strip().lower()
    if phase not in {"bible", "planner", "keyframe", "video", "inspector", "repair"}:
        phase = "planner"
    title = str(entry.get("title") or entry.get("name") or rule_id).strip()
    trigger = str(
        entry.get("trigger_condition") or entry.get("when") or "Applies during pipeline execution."
    ).strip()
    prescription = str(
        entry.get("prescription") or entry.get("rule") or entry.get("summary") or ""
    ).strip()
    if len(rule_id) < 2 or len(prescription) < 3:
        return None
    evidence = entry.get("evidence_post_ids") or entry.get("evidence") or []
    if not isinstance(evidence, list):
        evidence = [str(evidence)]
    return MethodologyRule(
        rule_id=rule_id[:40],
        title=title[:160] if len(title) >= 2 else rule_id,
        phase=phase,  # type: ignore[arg-type]
        trigger_condition=trigger[:400] if len(trigger) >= 3 else "Always active.",
        prescription=prescription[:600],
        evidence_post_ids=[str(e) for e in evidence],
        priority=int(entry.get("priority", 1)) if str(entry.get("priority", "1")).isdigit() else 1,
        tags=[str(t) for t in entry.get("tags", [])] if isinstance(entry.get("tags"), list) else [],
    )


def load_methodology(rules_path: Path | str | None = None) -> MethodologyStore:
    """Load `MethodologyStore` from `docs/methodology_rules.json` with built-in fallback."""
    return MethodologyStore.load(rules_path=rules_path)


def get_rules_for_phase(
    phase: MethodologyPhase | str,
    rules_path: Path | str | None = None,
) -> list[MethodologyRule]:
    """Convenience helper to query methodology rules for a pipeline phase."""
    return load_methodology(rules_path=rules_path).get_rules_for_phase(phase)


def recommend_strategy(
    risk_tier: RiskTier | str,
    shot_type: str,
    has_micro_text: bool = False,
    *,
    provider_override: ProviderName | str | None = None,
    fast_mode: bool = False,
    rules_path: Path | str | None = None,
) -> StrategyRecommendation:
    """Convenience helper recommending consistency-optimal strategy for a shot."""
    return load_methodology(rules_path=rules_path).recommend_strategy(
        risk_tier=risk_tier,
        shot_type=shot_type,
        has_micro_text=has_micro_text,
        provider_override=provider_override,
        fast_mode=fast_mode,
    )


__all__ = [
    "MethodologyPhase",
    "MethodologyRule",
    "StrategyRecommendation",
    "BUILTIN_METHODOLOGY_RULES",
    "MethodologyStore",
    "load_methodology",
    "get_rules_for_phase",
    "recommend_strategy",
]
