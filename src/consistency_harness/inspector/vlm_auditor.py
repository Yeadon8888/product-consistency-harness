"""Layer C: Zero-Context Buyer-Eyes Side-by-Side VLM Rubric Auditor.

Zero imports from `consistency_harness.providers`! Accepts any duck-typed
VLM provider implementing `.audit_visual(request)` OR any callable
`fn(request) -> raw_result`, plus a deterministic fallback when `vlm_provider=None`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

from consistency_harness.inspector.frame_sampler import SampledFrame
from consistency_harness.models import (
    ArtifactType,
    Defect,
    DefectCategory,
    DefectSource,
    ProductBible,
    RepairLevel,
    Severity,
    ShotSpec,
    VlmAuditSummary,
    VlmProviderName,
)

RUBRIC_VERSION = "1.0"

_DIMENSION_KEYS: tuple[str, ...] = (
    "brand_logo_text",
    "geometry_silhouette",
    "color_material",
    "detail_zone_ownership",
    "temporal_stability",
)

_DIMENSION_ALIASES: dict[str, str] = {
    "brand_logo_text": "brand_logo_text",
    "logo_text": "brand_logo_text",
    "logo": "brand_logo_text",
    "text": "brand_logo_text",
    "geometry_silhouette": "geometry_silhouette",
    "geometry": "geometry_silhouette",
    "silhouette": "geometry_silhouette",
    "color_material": "color_material",
    "color": "color_material",
    "material": "color_material",
    "detail_zone_ownership": "detail_zone_ownership",
    "detail_zone": "detail_zone_ownership",
    "zone_ownership": "detail_zone_ownership",
    "details": "detail_zone_ownership",
    "temporal_stability": "temporal_stability",
    "temporal": "temporal_stability",
    "stability": "temporal_stability",
}

_DEFAULT_REPAIR_BY_CATEGORY: dict[DefectCategory, RepairLevel] = {
    DefectCategory.HALLUCINATED_OVERLAY_TEXT: RepairLevel.L1_PROMPT_PATCH,
    DefectCategory.FORBIDDEN_TEXT: RepairLevel.L1_PROMPT_PATCH,
    DefectCategory.COLOR_SHIFT: RepairLevel.L1_PROMPT_PATCH,
    DefectCategory.MATERIAL_DRIFT: RepairLevel.L1_PROMPT_PATCH,
    DefectCategory.FRONT_BACK_INVERSION: RepairLevel.L1_PROMPT_PATCH,
    DefectCategory.ZONE_VIOLATION: RepairLevel.L1_PROMPT_PATCH,
    DefectCategory.LOGO_GARBLE: RepairLevel.L2_KEYFRAME_REANCHOR,
    DefectCategory.BRAND_TEXT_CORRUPTION: RepairLevel.L2_KEYFRAME_REANCHOR,
    DefectCategory.STRUCTURAL_HALLUCINATION: RepairLevel.L2_KEYFRAME_REANCHOR,
    DefectCategory.MISSING_COMPONENT: RepairLevel.L2_KEYFRAME_REANCHOR,
    DefectCategory.TRIM_HARDWARE_MISMATCH: RepairLevel.L2_KEYFRAME_REANCHOR,
    DefectCategory.SCALE_INCONSISTENCY: RepairLevel.L2_KEYFRAME_REANCHOR,
    DefectCategory.SHAPE_MUTATION: RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
    DefectCategory.ASPECT_DISTORTION: RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
    DefectCategory.TEMPORAL_FLICKER: RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
    DefectCategory.TECHNICAL_SPEC_VIOLATION: RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
}

_CRITICAL_HARD_FAIL_CATEGORIES: frozenset[DefectCategory] = frozenset(
    {
        DefectCategory.LOGO_GARBLE,
        DefectCategory.BRAND_TEXT_CORRUPTION,
        DefectCategory.FORBIDDEN_TEXT,
        DefectCategory.HALLUCINATED_OVERLAY_TEXT,
        DefectCategory.SHAPE_MUTATION,
        DefectCategory.ASPECT_DISTORTION,
        DefectCategory.COLOR_SHIFT,
        DefectCategory.STRUCTURAL_HALLUCINATION,
        DefectCategory.FRONT_BACK_INVERSION,
        DefectCategory.ZONE_VIOLATION,
        DefectCategory.TECHNICAL_SPEC_VIOLATION,
    }
)

_SEVERITY_RANK: dict[Severity, int] = {
    Severity.MINOR: 1,
    Severity.MAJOR: 2,
    Severity.CRITICAL: 3,
}


@dataclass
class VLMAuditRequestPayload:
    """Lightweight duck-typed request passed to any VLM provider or callable."""

    system_prompt: str
    user_prompt: str
    prompt: str
    reference_image_paths: list[str]
    sample_frame_paths: list[str]
    contact_sheet_path: str | None
    video_path: str | None
    artifact_type: ArtifactType
    artifact_path: str
    bible: ProductBible
    shot: ShotSpec | None = None
    shot_id: str | None = None
    candidate_id: str | None = None
    video_url: str | None = None
    max_tokens: int = 2048
    rubric_version: str = RUBRIC_VERSION
    idempotency_key: str | None = None
    deterministic_summary: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    model: str | None = None

    def resolved_shot_id(self) -> str | None:
        if self.shot_id:
            return self.shot_id
        if self.shot is not None:
            return self.shot.shot_id
        return None

    # Ergonomic aliases for cross-builder duck-typed compatibility
    @property
    def reference_images(self) -> list[str]:
        return self.reference_image_paths

    @property
    def frame_paths(self) -> list[str]:
        return self.sample_frame_paths

    @property
    def candidate_image_paths(self) -> list[str]:
        return self.sample_frame_paths

    @property
    def image_paths(self) -> list[str]:
        return [*self.reference_image_paths, *self.sample_frame_paths]

    @property
    def product_bible(self) -> ProductBible:
        return self.bible

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "prompt": self.prompt,
            "reference_image_paths": list(self.reference_image_paths),
            "sample_frame_paths": list(self.sample_frame_paths),
            "contact_sheet_path": self.contact_sheet_path,
            "video_path": self.video_path,
            "artifact_type": self.artifact_type.value,
            "artifact_path": self.artifact_path,
            "rubric_version": self.rubric_version,
            "deterministic_summary": dict(self.deterministic_summary),
            "model": self.model,
        }


@runtime_checkable
class VLMProviderProtocol(Protocol):
    """Duck-typed protocol compatible with any VLM provider adapter."""

    def audit_visual(self, request: Any) -> Any: ...


VLMProviderLike = VLMProviderProtocol | Callable[[VLMAuditRequestPayload], Any] | None


@dataclass
class VLMAuditParsedResult:
    """Typed output produced after invoking (or skipping) the VLM auditor."""

    summary: VlmAuditSummary
    dimension_scores: dict[str, float] = field(default_factory=dict)
    defects: list[Defect] = field(default_factory=list)
    cost_cny: float = 0.0
    raw_text: str | None = None


def collect_reference_images(bible: ProductBible) -> list[str]:
    """Collect canonical reference sheet + hero front + logo close-up + key angles on disk."""
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(asset_id: str | None) -> None:
        if not asset_id:
            return
        asset = bible.get_asset(asset_id)
        if asset is None:
            return
        p = Path(asset.file_path)
        if p.is_file() and str(p) not in seen:
            seen.add(str(p))
            ordered.append(str(p))

    _add(bible.canonical_pack.multi_view_sheet_asset_id)
    _add(bible.canonical_pack.hero_front_asset_id)
    _add(bible.canonical_pack.logo_closeup_asset_id)
    for asset in bible.assets:
        if asset.file_path not in seen and Path(asset.file_path).is_file():
            seen.add(asset.file_path)
            ordered.append(asset.file_path)
    return ordered


def build_vlm_rubric_prompt(
    bible: ProductBible,
    shot: ShotSpec | None = None,
    *,
    artifact_type: ArtifactType = ArtifactType.VIDEO_SHOT,
    sampled_frames: Sequence[SampledFrame] = (),
    reference_image_paths: Sequence[str] = (),
    contact_sheet_path: str | None = None,
    deterministic_summary: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Build the Zero-Context Buyer-Eyes Side-by-Side VLM Audit Rubric `(system_prompt, user_prompt)`."""
    inv = bible.invariants

    system_prompt = (
        "You are a ruthless, zero-context e-commerce QA auditor with buyer eyes. "
        "Your ONLY job is to compare the Canonical Product Reference images side-by-side "
        "against the generated candidate frame(s) and catch EVERY visual inconsistency, "
        "no matter how subtle. Never forgive garbled letters, altered proportions, shifted "
        "brand colors, wrong material finish, hallucinated parts, missing components, "
        "front/back zone bleed, or unwanted captions/watermarks. "
        "Respond STRICTLY with a single valid JSON object matching the requested schema."
    )

    lines: list[str] = [
        f"=== ZERO-CONTEXT BUYER-EYES PRODUCT CONSISTENCY AUDIT (Rubric v{RUBRIC_VERSION}) ===",
        f"Product: {bible.brand_name} {bible.product_name} (category: {bible.category}, id: {bible.product_id})",
        f"Artifact Type: {artifact_type.value}",
    ]
    if shot is not None:
        lines.append(
            f"Shot Context: {shot.shot_id} '{shot.scene_title}' | risk={shot.risk_tier.value} | "
            f"strategy={shot.shot_strategy.value} | motion={shot.camera_motion.value} | "
            f"required_views={[v.value for v in shot.required_views]}"
        )

    lines.append("\n1. MUST-PRESERVE PACKAGING / BRAND TEXT (EXACT SPELLING, ZERO GARBLE):")
    if inv.must_preserve_text:
        for t in inv.must_preserve_text:
            lines.append(
                f"  - [{t.text_id}] exact='{t.exact_text}' | zone={t.zone.value} | "
                f"case_sensitive={t.case_sensitive} | min_sim={t.min_ocr_similarity:.2f} | hard_fail={t.is_hard_fail}"
            )
    else:
        lines.append("  - (none declared)")

    lines.append("\n2. FORBIDDEN TEXT / WATERMARKS (ZERO TOLERANCE):")
    lines.append("  - " + (", ".join(inv.forbidden_text) if inv.forbidden_text else "(none)"))

    lines.append("\n3. COLOR PALETTE & MATERIAL FINISH LOCK (CIELAB D65):")
    for c in inv.color_palette:
        pantone_str = f" | pantone={c.pantone}" if c.pantone else ""
        lines.append(
            f"  - [{c.color_id}] {c.part_name}: hex={c.hex} | Lab={c.lab} | finish={c.finish.value}"
            f"{pantone_str} | max_dE00={c.max_delta_e_00:.1f} | hard_fail={c.is_hard_fail}"
        )

    geom = inv.geometry
    lines.append("\n4. GEOMETRY & SILHOUETTE RIGIDITY:")
    lines.append(
        f"  - rigidity={geom.rigidity.value} | aspect_tolerance_pct={geom.aspect_tolerance_pct:.1f}% | "
        f"silhouette_iou_min={geom.silhouette_iou_min:.2f} | "
        f"canonical_aspect_ratios={geom.canonical_aspect_ratios.model_dump(mode='json')}"
    )

    lines.append("\n5. MANDATORY STRUCTURAL FEATURES (EXACT COUNT & PLACEMENT):")
    if inv.structural_features:
        for feat in inv.structural_features:
            vis = [v.value for v in feat.required_visibility_views]
            lines.append(
                f"  - [{feat.feature_id}] {feat.count}x {feat.name} @ {feat.zone}: "
                f"{feat.description} (views={vis}, hard_fail={feat.is_hard_fail})"
            )
    else:
        lines.append("  - (none declared)")

    zo = inv.zone_ownership
    lines.append("\n6. FRONT / BACK / SIDE ZONE OWNERSHIP (ZERO CROSS-VIEW BLEED):")
    lines.append(f"  - front_only: {zo.front_only}")
    lines.append(f"  - back_only: {zo.back_only}")
    lines.append(f"  - side_only: {zo.side_only}")
    if zo.top_only:
        lines.append(f"  - top_only: {zo.top_only}")
    if zo.bottom_only:
        lines.append(f"  - bottom_only: {zo.bottom_only}")
    if zo.prohibited_bleed_rules:
        lines.append(f"  - prohibited_bleed_rules: {zo.prohibited_bleed_rules}")

    lines.append("\n7. PROHIBITED DRIFTS:")
    for drift in inv.prohibited_drifts:
        lines.append(f"  - {drift}")

    lines.append("\n8. ATTACHED VISUAL INPUTS:")
    if identity := bible.metadata.get("identity_reference"):
        lines.append(f"  - Approved identity and fit reference in all shots: {identity}")
    if not bible.metadata.get("visible_brand", True):
        lines.append("  - Brand is catalog metadata. Reject invented visible marks.")
    lines.append("  - Inspect functional openings, trim, and the view after any turn through the last frame.")
    lines.append(f"  - Canonical reference images ({len(reference_image_paths)}): "
                 + ", ".join(Path(p).name for p in reference_image_paths))
    if contact_sheet_path:
        lines.append(f"  - Contact sheet overview: {Path(contact_sheet_path).name}")
    if sampled_frames:
        frame_list = ", ".join(
            f"frame[{f.frame_index}]@t={f.timestamp_sec:.2f}s({f.file_path.name})"
            for f in sampled_frames
        )
        lines.append(f"  - Sampled candidate frames ({len(sampled_frames)}): {frame_list}")

    if deterministic_summary:
        lines.append("\n9. DETERMINISTIC PRE-CHECK TELEMETRY (DO NOT IGNORE OR EXCUSE FAILURES):")
        lines.append(json.dumps(deterministic_summary, ensure_ascii=False, indent=2))

    lines.append(
        "\n10. REQUIRED JSON OUTPUT SCHEMA (return ONLY raw JSON, no extra commentary):\n"
        "{\n"
        '  "summary": "Concise factual buyer-eyes audit verdict",\n'
        '  "dimension_scores": {\n'
        '    "brand_logo_text": 0-100,\n'
        '    "geometry_silhouette": 0-100,\n'
        '    "color_material": 0-100,\n'
        '    "detail_zone_ownership": 0-100,\n'
        '    "temporal_stability": 0-100\n'
        "  },\n"
        '  "defects": [\n'
        "    {\n"
        '      "category": "LOGO_GARBLE|BRAND_TEXT_CORRUPTION|FORBIDDEN_TEXT|HALLUCINATED_OVERLAY_TEXT|SHAPE_MUTATION|ASPECT_DISTORTION|COLOR_SHIFT|MATERIAL_DRIFT|STRUCTURAL_HALLUCINATION|MISSING_COMPONENT|TRIM_HARDWARE_MISMATCH|FRONT_BACK_INVERSION|ZONE_VIOLATION|TEMPORAL_FLICKER|SCALE_INCONSISTENCY|TECHNICAL_SPEC_VIOLATION",\n'
        '      "severity": "critical|major|minor",\n'
        '      "hard_fail": true,\n'
        '      "timestamp_sec": 0.0,\n'
        '      "frame_index": 0,\n'
        '      "bbox_norm": [x, y, width, height],\n'
        '      "expected": "What canonical reference requires",\n'
        '      "observed": "Exact defect observed in candidate frame",\n'
        '      "root_cause_hypothesis": "Likely generation/conditioning root cause",\n'
        '      "recommended_repair_level": "L1_PROMPT_PATCH|L2_KEYFRAME_REANCHOR|L3_TEMPORAL_ANCHOR_TIGHTEN|L4_PROVIDER_STRATEGY_SWITCH|L5_HYBRID_COMPOSITE_OR_SPLIT",\n'
        '      "confidence": 0.95\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    return (system_prompt, "\n".join(lines))


# ---------------------------------------------------------------------------
# Robust JSON Extraction & Typed Defect/Score Parsing
# ---------------------------------------------------------------------------

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object cleanly from raw text, fenced markdown, or surrounding prose."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty VLM response text.")

    # 1. Direct JSON parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass

    # 2. Fenced code block parse
    for match in _FENCED_JSON_RE.finditer(text):
        candidate = match.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue

    # 3. Balanced top-level `{ ... }` scan (string-escape aware)
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = text[start : i + 1]
                        try:
                            obj = json.loads(snippet)
                            if isinstance(obj, dict):
                                return obj
                        except ValueError:
                            break
        start = text.find("{", start + 1)

    raise ValueError("Could not extract a valid JSON object from VLM response.")


def _coerce_provider_name(raw_name: Any, fallback: VlmProviderName) -> VlmProviderName:
    if isinstance(raw_name, VlmProviderName):
        return raw_name
    if isinstance(raw_name, str):
        val = raw_name.strip().lower().replace("-", "_")
        if val in ("agent_native", "agent_native_gemini", "host_agent", "host_gemini"):
            return VlmProviderName.AGENT_NATIVE
        if val in ("cangyuan", "cangyuan_gemini", "cangyuan_vlm"):
            return VlmProviderName.CANGYUAN
        for member in VlmProviderName:
            if member.value == val:
                return member
    return fallback


def _coerce_category(raw_cat: Any) -> DefectCategory:
    if isinstance(raw_cat, DefectCategory):
        return raw_cat
    cleaned = re.sub(r"[\s\-]+", "_", str(raw_cat or "").strip().upper())
    for member in DefectCategory:
        if member.value == cleaned:
            return member
    # Friendly heuristic mapping for minor VLM naming drift
    if "LOGO" in cleaned:
        return DefectCategory.LOGO_GARBLE
    if "TEXT" in cleaned and "FORBID" in cleaned:
        return DefectCategory.FORBIDDEN_TEXT
    if "OVERLAY" in cleaned or "CAPTION" in cleaned or "SUBTITLE" in cleaned:
        return DefectCategory.HALLUCINATED_OVERLAY_TEXT
    if "TEXT" in cleaned or "TYPO" in cleaned:
        return DefectCategory.BRAND_TEXT_CORRUPTION
    if "ASPECT" in cleaned or "STRETCH" in cleaned:
        return DefectCategory.ASPECT_DISTORTION
    if "SHAPE" in cleaned or "SILHOUETTE" in cleaned or "MORPH" in cleaned:
        return DefectCategory.SHAPE_MUTATION
    if "COLOR" in cleaned or "HUE" in cleaned or "TINT" in cleaned:
        return DefectCategory.COLOR_SHIFT
    if "MATERIAL" in cleaned or "FINISH" in cleaned or "TEXTURE" in cleaned:
        return DefectCategory.MATERIAL_DRIFT
    if "BACK" in cleaned or "INVER" in cleaned or "FLIP" in cleaned:
        return DefectCategory.FRONT_BACK_INVERSION
    if "ZONE" in cleaned or "BLEED" in cleaned:
        return DefectCategory.ZONE_VIOLATION
    if "MISSING" in cleaned:
        return DefectCategory.MISSING_COMPONENT
    if "TRIM" in cleaned or "HARDWARE" in cleaned or "CAP" in cleaned:
        return DefectCategory.TRIM_HARDWARE_MISMATCH
    if "FLICKER" in cleaned or "FLASH" in cleaned or "TEMPORAL" in cleaned:
        return DefectCategory.TEMPORAL_FLICKER
    if "SCALE" in cleaned or "SIZE" in cleaned:
        return DefectCategory.SCALE_INCONSISTENCY
    return DefectCategory.STRUCTURAL_HALLUCINATION


def _coerce_severity(raw_sev: Any) -> Severity:
    if isinstance(raw_sev, Severity):
        return raw_sev
    val = str(raw_sev or "major").strip().lower()
    if val in ("critical", "crit", "blocker", "severe", "high"):
        return Severity.CRITICAL
    if val in ("minor", "low", "nit", "info"):
        return Severity.MINOR
    return Severity.MAJOR


def _coerce_repair_level(raw_level: Any, category: DefectCategory) -> RepairLevel:
    if isinstance(raw_level, RepairLevel):
        return raw_level
    cleaned = re.sub(r"[\s\-]+", "_", str(raw_level or "").strip().upper())
    for member in RepairLevel:
        if member.value == cleaned or member.value.startswith(cleaned + "_"):
            return member
    return _DEFAULT_REPAIR_BY_CATEGORY.get(category, RepairLevel.L2_KEYFRAME_REANCHOR)


def _normalize_bbox_xywh(raw_bbox: Any) -> tuple[float, float, float, float] | None:
    if raw_bbox is None:
        return None
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        try:
            a, b, c, d = (float(v) for v in raw_bbox)
        except (TypeError, ValueError):
            return None
        # Convert obvious [x1, y1, x2, y2] where x+w > 1 or y+h > 1 into [x, y, w, h]
        if (a + c > 1.001 or b + d > 1.001) and c > a and d > b and c <= 1.001 and d <= 1.001:
            c = c - a
            d = d - b
        x = max(0.0, min(1.0, a))
        y = max(0.0, min(1.0, b))
        w = max(0.0, min(1.0, c))
        h = max(0.0, min(1.0, d))
        return (round(x, 4), round(y, 4), round(w, 4), round(h, 4))
    return None


def _parse_dimension_scores(raw_scores: Any) -> dict[str, float]:
    if not isinstance(raw_scores, dict):
        return {}
    parsed: dict[str, float] = {}
    for key, val in raw_scores.items():
        norm_key = _DIMENSION_ALIASES.get(str(key).strip().lower())
        if norm_key is None:
            continue
        if isinstance(val, dict) and "score" in val:
            val = val["score"]
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        parsed[norm_key] = round(max(0.0, min(100.0, num)), 3)
    return parsed


def _parse_single_defect(
    raw_item: Any,
    idx: int,
    sampled_frames: Sequence[SampledFrame],
    bible: ProductBible | None,
) -> Defect | None:
    if isinstance(raw_item, Defect):
        return raw_item
    if not isinstance(raw_item, dict):
        return None

    category = _coerce_category(raw_item.get("category"))
    severity = _coerce_severity(raw_item.get("severity"))
    raw_hf = raw_item.get("hard_fail")
    if isinstance(raw_hf, bool):
        hard_fail = raw_hf or (severity == Severity.CRITICAL and category in _CRITICAL_HARD_FAIL_CATEGORIES)
    else:
        hard_fail = severity == Severity.CRITICAL and category in _CRITICAL_HARD_FAIL_CATEGORIES

    frame_index = 0
    try:
        frame_index = max(0, int(raw_item.get("frame_index", 0)))
    except (TypeError, ValueError):
        frame_index = 0

    matched_frame = (
        sampled_frames[frame_index]
        if (0 <= frame_index < len(sampled_frames))
        else (sampled_frames[0] if sampled_frames else None)
    )
    try:
        timestamp_sec = max(
            0.0,
            float(
                raw_item.get(
                    "timestamp_sec",
                    matched_frame.timestamp_sec if matched_frame is not None else 0.0,
                )
            ),
        )
    except (TypeError, ValueError):
        timestamp_sec = matched_frame.timestamp_sec if matched_frame is not None else 0.0

    evidence_path = raw_item.get("evidence_frame_path")
    if not evidence_path and matched_frame is not None:
        evidence_path = str(matched_frame.file_path)

    ref_asset_id = raw_item.get("reference_asset_id")
    if ref_asset_id is not None:
        if not re.match(r"^asset_[a-z0-9_-]{1,48}$", str(ref_asset_id)):
            ref_asset_id = None
    elif bible is not None:
        ref_asset_id = bible.canonical_pack.hero_front_asset_id

    expected = str(raw_item.get("expected") or f"Canonical product fidelity for {category.value}").strip()
    observed = str(raw_item.get("observed") or f"VLM flagged {category.value}").strip()
    root_cause = str(
        raw_item.get("root_cause_hypothesis")
        or f"Visual inconsistency in {category.value} observed by side-by-side VLM audit."
    ).strip()

    try:
        confidence = max(0.0, min(1.0, float(raw_item.get("confidence", 0.85))))
    except (TypeError, ValueError):
        confidence = 0.85

    return Defect(
        defect_id=f"def_vlm_{idx:03d}",
        category=category,
        severity=severity,
        hard_fail=hard_fail,
        source=DefectSource.VLM,
        timestamp_sec=round(timestamp_sec, 3),
        frame_index=frame_index,
        bbox_norm=_normalize_bbox_xywh(raw_item.get("bbox_norm")),
        evidence_frame_path=str(evidence_path) if evidence_path else None,
        reference_asset_id=str(ref_asset_id) if ref_asset_id else None,
        expected=expected or "Canonical reference match",
        observed=observed or f"Observed {category.value}",
        root_cause_hypothesis=root_cause or "Generation consistency drift",
        recommended_repair_level=_coerce_repair_level(
            raw_item.get("recommended_repair_level"), category
        ),
        confidence=round(confidence, 4),
    )


def parse_vlm_response(
    raw_response: Any,
    *,
    sampled_frames: Sequence[SampledFrame] = (),
    bible: ProductBible | None = None,
    default_provider: VlmProviderName = VlmProviderName.MOCK,
    default_model: str = "vlm-auditor",
    raw_response_path: str | None = None,
) -> VLMAuditParsedResult:
    """Normalize any VLM return value (string, JSON dict, or provider result object)."""
    provider_name = default_provider
    model_name = default_model
    rubric_ver = RUBRIC_VERSION
    cost_cny = 0.0
    raw_text: str | None = None
    payload: dict[str, Any] = {}
    pre_parsed_defects: list[Any] | None = None
    pre_parsed_scores: Any = None
    pre_summary: str | None = None

    if isinstance(raw_response, str):
        raw_text = raw_response
        payload = extract_json_object(raw_response)
    elif isinstance(raw_response, dict):
        payload = dict(raw_response)
        raw_text = json.dumps(payload, ensure_ascii=False, indent=2)
    else:
        # Duck-typed provider result object (e.g. Builder B's VLMAuditResult)
        provider_name = _coerce_provider_name(
            getattr(raw_response, "provider", None), default_provider
        )
        model_name = str(getattr(raw_response, "model", None) or default_model)
        rubric_ver = str(getattr(raw_response, "rubric_version", None) or RUBRIC_VERSION)
        try:
            cost_cny = max(0.0, float(getattr(raw_response, "cost_cny", 0.0) or 0.0))
        except (TypeError, ValueError):
            cost_cny = 0.0

        pre_summary = getattr(raw_response, "summary", None)
        pre_parsed_defects = getattr(raw_response, "defects", None)
        pre_parsed_scores = getattr(raw_response, "dimension_scores", None)

        for attr in ("parsed_json", "raw_json", "data"):
            val = getattr(raw_response, attr, None)
            if isinstance(val, dict):
                payload = dict(val)
                break

        for attr in ("raw_text", "raw_response", "content", "text"):
            val = getattr(raw_response, attr, None)
            if isinstance(val, str) and val.strip():
                raw_text = val
                if not payload:
                    try:
                        payload = extract_json_object(val)
                    except ValueError:
                        pass
                break

    # Extract fields from payload if not already provided on object
    provider_name = _coerce_provider_name(
        payload.get("provider") or payload.get("vlm_provider"),
        provider_name,
    )
    if payload.get("model"):
        model_name = str(payload["model"])
    if payload.get("rubric_version"):
        rubric_ver = str(payload["rubric_version"])
    if "cost_cny" in payload and cost_cny == 0.0:
        try:
            cost_cny = max(0.0, float(payload["cost_cny"]))
        except (TypeError, ValueError):
            pass

    scores_source = (
        pre_parsed_scores
        if pre_parsed_scores is not None
        else (payload.get("dimension_scores") or payload.get("dimension_overrides"))
    )
    dim_scores = _parse_dimension_scores(scores_source)

    defects_source = pre_parsed_defects if pre_parsed_defects is not None else payload.get("defects", [])
    defects: list[Defect] = []
    if isinstance(defects_source, list):
        for idx, item in enumerate(defects_source, start=1):
            parsed_def = _parse_single_defect(item, idx, sampled_frames, bible)
            if parsed_def is not None:
                defects.append(parsed_def)

    summary_text = str(
        pre_summary
        or payload.get("summary")
        or (
            "Zero product consistency defects identified by VLM audit."
            if not defects
            else f"VLM audit detected {len(defects)} consistency defect(s)."
        )
    ).strip()

    frames_inspected = len(sampled_frames)
    if payload.get("frames_inspected") is not None:
        try:
            frames_inspected = max(0, int(payload["frames_inspected"]))
        except (TypeError, ValueError):
            pass

    summary = VlmAuditSummary(
        provider=provider_name,
        model=model_name,
        rubric_version=rubric_ver,
        frames_inspected=frames_inspected,
        summary=summary_text,
        raw_response_path=raw_response_path,
    )
    return VLMAuditParsedResult(
        summary=summary,
        dimension_scores=dim_scores,
        defects=defects,
        cost_cny=round(cost_cny, 6),
        raw_text=raw_text,
    )


def run_vlm_audit(
    bible: ProductBible,
    sampled_frames: Sequence[SampledFrame],
    *,
    shot: ShotSpec | None = None,
    shot_id: str | None = None,
    candidate_id: str | None = None,
    artifact_type: ArtifactType = ArtifactType.VIDEO_SHOT,
    artifact_path: Path | str = "",
    contact_sheet_path: Path | str | None = None,
    deterministic_summary: dict[str, Any] | None = None,
    vlm_provider: VLMProviderLike = None,
    raw_output_dir: Path | str | None = None,
) -> VLMAuditParsedResult:
    """Invoke optional duck-typed VLM provider, or return a deterministic skipped summary."""
    if vlm_provider is None:
        return VLMAuditParsedResult(
            summary=VlmAuditSummary(
                provider=VlmProviderName.SKIPPED,
                model="deterministic-only",
                rubric_version=RUBRIC_VERSION,
                frames_inspected=0,
                summary="VLM audit skipped (no vlm_provider supplied); deterministic CV/OCR gates active.",
                raw_response_path=None,
            ),
            dimension_scores={},
            defects=[],
            cost_cny=0.0,
        )

    ref_images = collect_reference_images(bible)
    cs_str = str(Path(contact_sheet_path).resolve()) if contact_sheet_path else None
    sys_prompt, user_prompt = build_vlm_rubric_prompt(
        bible,
        shot,
        artifact_type=artifact_type,
        sampled_frames=sampled_frames,
        reference_image_paths=ref_images,
        contact_sheet_path=cs_str,
        deterministic_summary=deterministic_summary,
    )

    request = VLMAuditRequestPayload(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        prompt=f"{sys_prompt}\n\n{user_prompt}",
        reference_image_paths=ref_images,
        sample_frame_paths=[str(f.file_path) for f in sampled_frames],
        contact_sheet_path=cs_str,
        video_path=str(artifact_path) if artifact_type != ArtifactType.KEYFRAME and artifact_path else None,
        artifact_type=artifact_type,
        artifact_path=str(artifact_path),
        bible=bible,
        shot=shot,
        shot_id=shot_id or (shot.shot_id if shot is not None else None),
        candidate_id=candidate_id,
        rubric_version=RUBRIC_VERSION,
        deterministic_summary=dict(deterministic_summary or {}),
    )

    default_provider = _coerce_provider_name(
        getattr(vlm_provider, "provider_name", None) or getattr(vlm_provider, "name", None),
        VlmProviderName.MOCK,
    )
    default_model = str(
        getattr(vlm_provider, "default_model", None)
        or getattr(vlm_provider, "model", None)
        or "vlm-auditor"
    )

    if hasattr(vlm_provider, "audit_visual") and callable(vlm_provider.audit_visual):
        raw_result = vlm_provider.audit_visual(request)
    elif callable(vlm_provider):
        raw_result = vlm_provider(request)
    else:
        raise TypeError(
            "vlm_provider must implement `.audit_visual(request)` or be callable."
        )

    parsed = parse_vlm_response(
        raw_result,
        sampled_frames=sampled_frames,
        bible=bible,
        default_provider=default_provider,
        default_model=default_model,
    )

    if raw_output_dir is not None and parsed.raw_text:
        out_dir = Path(raw_output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_path = out_dir / "vlm_raw_response.json"
        raw_path.write_text(parsed.raw_text, encoding="utf-8")
        parsed.summary = parsed.summary.model_copy(update={"raw_response_path": str(raw_path)})

    return parsed


def reconcile_deterministic_and_vlm(
    deterministic_scores: dict[str, float],
    deterministic_defects: Sequence[Defect],
    vlm_result: VLMAuditParsedResult | None,
) -> tuple[dict[str, float], list[Defect]]:
    """Combine deterministic and VLM results while guaranteeing deterministic failures are NEVER overwritten."""
    merged_scores: dict[str, float] = {}
    vlm_scores = vlm_result.dimension_scores if vlm_result is not None else {}

    for dim in _DIMENSION_KEYS:
        det_val = float(deterministic_scores.get(dim, 100.0))
        if dim in vlm_scores:
            # Deterministic-First Cross-Check: an optimistic VLM can NEVER raise a failing deterministic score
            merged_scores[dim] = round(min(det_val, float(vlm_scores[dim])), 3)
        else:
            merged_scores[dim] = round(det_val, 3)

    merged_defects: list[Defect] = [d.model_copy(deep=True) for d in deterministic_defects]
    if vlm_result is None or not vlm_result.defects:
        return merged_scores, merged_defects

    for vlm_def in vlm_result.defects:
        # Check if VLM corroborates an existing deterministic defect on same category & frame
        corroborated_idx: int | None = None
        for i, det_def in enumerate(merged_defects):
            if det_def.category == vlm_def.category and det_def.frame_index == vlm_def.frame_index:
                corroborated_idx = i
                break

        if corroborated_idx is not None:
            existing = merged_defects[corroborated_idx]
            stricter_sev = (
                vlm_def.severity
                if _SEVERITY_RANK[vlm_def.severity] > _SEVERITY_RANK[existing.severity]
                else existing.severity
            )
            merged_defects[corroborated_idx] = existing.model_copy(
                update={
                    "source": DefectSource.HYBRID,
                    "severity": stricter_sev,
                    "hard_fail": bool(existing.hard_fail or vlm_def.hard_fail),
                    "confidence": round(max(existing.confidence, vlm_def.confidence), 4),
                }
            )
        else:
            merged_defects.append(vlm_def.model_copy(deep=True))

    return merged_scores, merged_defects


def write_agent_vlm_prompt_bundle(
    out_dir: Path | str,
    *,
    bible: ProductBible,
    shot: ShotSpec | None = None,
    artifact_type: ArtifactType = ArtifactType.VIDEO_SHOT,
    artifact_path: Path | str = "",
    sampled_frames: Sequence[SampledFrame] = (),
    contact_sheet_path: Path | str | None = None,
    deterministic_report_path: Path | str | None = None,
    deterministic_summary: dict[str, Any] | None = None,
) -> Path:
    """Write `agent_vlm_prompt.md` for host agent-native Gemini / zero-history subagent review."""
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    ref_images = collect_reference_images(bible)
    cs_str = str(Path(contact_sheet_path).resolve()) if contact_sheet_path else None
    det_rep_str = (
        str(Path(deterministic_report_path).resolve())
        if deterministic_report_path
        else str(target_dir / "deterministic_report.json")
    )
    sys_prompt, user_prompt = build_vlm_rubric_prompt(
        bible,
        shot,
        artifact_type=artifact_type,
        sampled_frames=sampled_frames,
        reference_image_paths=ref_images,
        contact_sheet_path=cs_str,
        deterministic_summary=deterministic_summary,
    )

    verdict_path = target_dir / "buyer_verdict.json"
    merged_path = target_dir / "audit_report.json"

    md_lines = [
        "# Agent-Native Multimodal Product Consistency Review Prompt",
        "",
        "> **Status**: `NEEDS_AGENT_VLM_REVIEW`",
        "> **Mode**: Host Agent Native Gemini Vision (`read_file` on local MP4 / PNG / contact_sheet.jpg — ¥0) -> fallback Cangyuan Gemini VLM (`config/base_stack.yaml`).",
        "> **Strict Law**: Deterministic hard-fail vetoes (`critical -> <= 85.0`) are NON-OVERRIDABLE. Video Understanding is strictly separated from ASR and Word-Level Alignment.",
        "",
        "## 1. Files to Inspect Side-by-Side (Pixel-Only Evidence)",
        f"- **Candidate Artifact**: `{Path(artifact_path).resolve()}`",
        f"- **Deterministic Metrology Report (¥0)**: `{det_rep_str}`",
    ]
    if cs_str:
        md_lines.append(f"- **Contact Sheet**: `{cs_str}`")
    for idx, ref in enumerate(ref_images, start=1):
        md_lines.append(f"- **Canonical Reference #{idx}**: `{Path(ref).resolve()}`")

    md_lines.extend(
        [
            "",
            "## 2. Finalize Verdict Command",
            "Check the first, turning, return and final frames against their matching views. "
            "Compare functional openings, panel ownership, hardware colors and on-body identity. "
            "In addition to the rubric, copy audit_id from the deterministic report and include",
            f"`frames_inspected` = {len(sampled_frames)} and "
            f"`reviewed_frame_indices` = {[f.frame_index for f in sampled_frames]} "
            "only after inspecting every listed image. If any are unavailable leave review pending.",
            "Write strict JSON matching the rubric below to "
            f"`{verdict_path}`, then run:",
            "```bash",
            ".venv/bin/consistency-harness apply-verdict \\",
            f"  --report {det_rep_str} \\",
            f"  --verdict {verdict_path} \\",
            f"  --out {merged_path}",
            "```",
            "",
            "## 3. System Prompt (Cold-Audit Buyer Eyes)",
            "```text",
            sys_prompt,
            "```",
            "",
            "## 4. Structured Audit Rubric & Telemetry",
            "```text",
            user_prompt,
            "```",
            "",
        ]
    )

    prompt_file = target_dir / "agent_vlm_prompt.md"
    prompt_file.write_text("\n".join(md_lines), encoding="utf-8")
    return prompt_file


__all__ = [
    "RUBRIC_VERSION",
    "VLMAuditRequestPayload",
    "VLMProviderProtocol",
    "VLMProviderLike",
    "VLMAuditParsedResult",
    "collect_reference_images",
    "build_vlm_rubric_prompt",
    "write_agent_vlm_prompt_bundle",
    "extract_json_object",
    "parse_vlm_response",
    "run_vlm_audit",
    "reconcile_deterministic_and_vlm",
]
