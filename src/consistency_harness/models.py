"""Strict Pydantic v2 data models matching schemas/*.schema.json 1:1.

Every top-level document model (`ProductBible`, `ShotPlan`, `AuditReport`,
`IterationState`) is designed so `.model_dump(mode="json")` validates cleanly
against the Draft 2020-12 JSON Schemas in `schemas/*.schema.json` with
`FormatChecker` enabled.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# Timestamp & Shared Pattern Helpers
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

SCHEMA_VERSION_PATTERN = r"^[0-9]+\.[0-9]+\.[0-9]+$"
PRODUCT_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{1,63}$"
ASSET_ID_PATTERN = r"^asset_[a-z0-9_-]{1,48}$"
TEXT_ID_PATTERN = r"^txt_[a-z0-9_-]{1,48}$"
COLOR_ID_PATTERN = r"^clr_[a-z0-9_-]{1,48}$"
FEATURE_ID_PATTERN = r"^feat_[a-z0-9_-]{1,48}$"
PLAN_ID_PATTERN = r"^plan_[a-zA-Z0-9_-]{3,63}$"
SHOT_ID_PATTERN = r"^shot_[0-9]{2,3}(_[a-z0-9]+)?$"
CANDIDATE_ID_PATTERN = r"^shot_[0-9]{2,3}(_[a-z0-9]+)?_v[0-9]{1,2}$"
AUDIT_CANDIDATE_ID_PATTERN = (
    r"^(shot_[0-9]{2,3}(_[a-z0-9]+)?_v[0-9]{1,2}"
    r"|kf_shot_[0-9]{2,3}(_[a-z0-9]+)?_(start|end)_a[0-9]{1,2}"
    r"|assembled_final)$"
)
AUDIT_ID_PATTERN = r"^audit_[a-zA-Z0-9_-]{3,63}$"
RUN_ID_PATTERN = r"^run_[a-zA-Z0-9_-]{3,63}$"
DEFECT_ID_PATTERN = r"^def_[a-z0-9_-]{1,48}$"
REPAIR_ID_PATTERN = r"^rep_[a-z0-9_-]{1,48}$"
RECEIPT_ID_PATTERN = r"^rcpt_[a-zA-Z0-9_-]{3,63}$"
SHA256_PATTERN = r"^[a-f0-9]{64}$"
HEX_COLOR_PATTERN = r"^#[0-9A-Fa-f]{6}$"


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp (RFC 3339 compatible)."""
    return datetime.now(timezone.utc)


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


UtcDateTime = Annotated[datetime, AfterValidator(_ensure_utc)]


class StrictModel(BaseModel):
    """Base model enforcing JSON Schema `additionalProperties: false`."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ---------------------------------------------------------------------------
# Shared Enums (Identical across all 4 JSON Schemas)
# ---------------------------------------------------------------------------


class ViewRole(StrEnum):
    FRONT = "front"
    BACK = "back"
    SIDE_LEFT = "side_left"
    SIDE_RIGHT = "side_right"
    THREE_QUARTER = "three_quarter"
    TOP = "top"
    BOTTOM = "bottom"
    DETAIL = "detail"
    LOGO_CLOSEUP = "logo_closeup"
    PACKAGING = "packaging"
    IN_USE = "in_use"
    CANONICAL_SHEET = "canonical_sheet"
    ALPHA_CUTOUT = "alpha_cutout"


class TextZone(StrEnum):
    FRONT_TOP = "front_top"
    FRONT_CENTER = "front_center"
    FRONT_BOTTOM = "front_bottom"
    BACK = "back"
    SIDE = "side"
    CAP = "cap"
    PACKAGING = "packaging"
    LABEL_ANY = "label_any"


class MaterialFinish(StrEnum):
    MATTE = "matte"
    GLOSSY = "glossy"
    SATIN = "satin"
    METALLIC = "metallic"
    TRANSPARENT = "transparent"
    TRANSLUCENT = "translucent"
    FABRIC = "fabric"
    SHEER = "sheer"
    TEXTURED = "textured"


class Rigidity(StrEnum):
    RIGID = "rigid"
    SEMI_RIGID = "semi_rigid"
    FLEXIBLE = "flexible"
    LIQUID_CONTAINER = "liquid_container"


class TargetPlatform(StrEnum):
    DOUYIN = "douyin"
    XIAOHONGSHU = "xiaohongshu"
    TIKTOK = "tiktok"
    YOUTUBE_SHORTS = "youtube_shorts"
    INSTAGRAM_REELS = "instagram_reels"
    ECOMMERCE_DETAIL = "ecommerce_detail"
    GENERIC = "generic"


class AspectRatio(StrEnum):
    R_9_16 = "9:16"
    R_16_9 = "16:9"
    R_1_1 = "1:1"
    R_4_5 = "4:5"
    R_3_4 = "3:4"


class Resolution(StrEnum):
    P480 = "480p"
    P720 = "720p"
    P768 = "768p"
    P960 = "960p"
    P1080 = "1080p"
    P4K = "4k"


class AudioStrategy(StrEnum):
    NATIVE = "native"
    EXTERNAL_TTS = "external_tts"
    BGM_ONLY = "bgm_only"
    SILENT = "silent"


class SubtitleStrategy(StrEnum):
    POST_RENDER_LOCAL = "post_render_local"
    NONE = "none"


class RiskTier(StrEnum):
    L1_LOW = "L1_LOW"
    L2_MEDIUM = "L2_MEDIUM"
    L3_HIGH = "L3_HIGH"


class ShotStrategy(StrEnum):
    STATIC_PACKSHOT_MOTION = "static_packshot_motion"
    FIRST_LAST_FRAME_LOCK = "first_last_frame_lock"
    KEYFRAME_I2V = "keyframe_i2v"
    MULTI_REF_R2V = "multi_ref_r2v"
    MOTION_TRANSFER = "motion_transfer"
    HYBRID_COMPOSITE = "hybrid_composite"


class ProviderName(StrEnum):
    MOCK = "mock"
    CANGYUAN = "cangyuan"
    AUTODL = "autodl"
    HYPIT = "hypit"
    TOKENSFACTORY = "tokensfactory"
    YUNWU = "yunwu"
    BLTCY = "bltcy"
    MINIMAX_CLI = "minimax_cli"
    LOCAL_COMPOSITE = "local_composite"


class CameraMotion(StrEnum):
    STATIC = "static"
    MICRO_PUSH = "micro_push"
    SLOW_PAN = "slow_pan"
    SLOW_TILT = "slow_tilt"
    CONTROLLED_ORBIT = "controlled_orbit"
    HANDHELD_MILD = "handheld_mild"
    DYNAMIC_TRACKING = "dynamic_tracking"


class RepairLevel(StrEnum):
    L1_PROMPT_PATCH = "L1_PROMPT_PATCH"
    L2_KEYFRAME_REANCHOR = "L2_KEYFRAME_REANCHOR"
    L3_TEMPORAL_ANCHOR_TIGHTEN = "L3_TEMPORAL_ANCHOR_TIGHTEN"
    L4_PROVIDER_STRATEGY_SWITCH = "L4_PROVIDER_STRATEGY_SWITCH"
    L5_HYBRID_COMPOSITE_OR_SPLIT = "L5_HYBRID_COMPOSITE_OR_SPLIT"


class RefPurpose(StrEnum):
    PRIMARY_PRODUCT = "primary_product"
    MULTI_ANGLE_LOCK = "multi_angle_lock"
    LOGO_LOCK = "logo_lock"
    FIRST_FRAME = "first_frame"
    LAST_FRAME = "last_frame"
    SCENE_STYLE = "scene_style"
    ALPHA_OVERLAY = "alpha_overlay"


class ArtifactType(StrEnum):
    KEYFRAME = "keyframe"
    VIDEO_SHOT = "video_shot"
    ASSEMBLED_VIDEO = "assembled_video"


class AuditDecision(StrEnum):
    PASS = "PASS"
    FAIL_SCORE = "FAIL_SCORE"
    FAIL_HARD_GATE = "FAIL_HARD_GATE"
    NEEDS_AGENT_VLM_REVIEW = "NEEDS_AGENT_VLM_REVIEW"
    ERROR = "ERROR"


class OcrEngine(StrEnum):
    MACOS_VISION = "macos_vision"
    TESSERACT = "tesseract"
    MOCK_OCR = "mock_ocr"
    NONE = "none"


class VlmProviderName(StrEnum):
    MOCK = "mock"
    AGENT_NATIVE = "agent_native"
    CANGYUAN = "cangyuan"
    TOKENSFACTORY = "tokensfactory"
    YUNWU = "yunwu"
    MINIMAX_CLI = "minimax_cli"
    SKIPPED = "skipped"


class DefectCategory(StrEnum):
    LOGO_GARBLE = "LOGO_GARBLE"
    BRAND_TEXT_CORRUPTION = "BRAND_TEXT_CORRUPTION"
    FORBIDDEN_TEXT = "FORBIDDEN_TEXT"
    HALLUCINATED_OVERLAY_TEXT = "HALLUCINATED_OVERLAY_TEXT"
    SHAPE_MUTATION = "SHAPE_MUTATION"
    ASPECT_DISTORTION = "ASPECT_DISTORTION"
    COLOR_SHIFT = "COLOR_SHIFT"
    MATERIAL_DRIFT = "MATERIAL_DRIFT"
    STRUCTURAL_HALLUCINATION = "STRUCTURAL_HALLUCINATION"
    MISSING_COMPONENT = "MISSING_COMPONENT"
    TRIM_HARDWARE_MISMATCH = "TRIM_HARDWARE_MISMATCH"
    FRONT_BACK_INVERSION = "FRONT_BACK_INVERSION"
    ZONE_VIOLATION = "ZONE_VIOLATION"
    TEMPORAL_FLICKER = "TEMPORAL_FLICKER"
    SCALE_INCONSISTENCY = "SCALE_INCONSISTENCY"
    TECHNICAL_SPEC_VIOLATION = "TECHNICAL_SPEC_VIOLATION"


class Severity(StrEnum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


class DefectSource(StrEnum):
    DETERMINISTIC_OCR = "deterministic_ocr"
    DETERMINISTIC_CV = "deterministic_cv"
    DETERMINISTIC_SPEC = "deterministic_spec"
    VLM = "vlm"
    HYBRID = "hybrid"


class RunStatus(StrEnum):
    AWAITING_REVIEW = "AWAITING_REVIEW"
    INITIALIZED = "INITIALIZED"
    RUNNING = "RUNNING"
    PASSED = "PASSED"
    ESCALATED_PARTIAL = "ESCALATED_PARTIAL"
    FAILED = "FAILED"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    CANCELLED = "CANCELLED"


class ShotStatus(StrEnum):
    AWAITING_REVIEW = "AWAITING_REVIEW"
    PENDING = "PENDING"
    KEYFRAME_GATE = "KEYFRAME_GATE"
    GENERATING = "GENERATING"
    AUDITING = "AUDITING"
    REPAIRING = "REPAIRING"
    PASSED = "PASSED"
    ESCALATED = "ESCALATED"
    FAILED = "FAILED"


class ReceiptStage(StrEnum):
    BIBLE = "bible"
    KEYFRAME = "keyframe"
    VIDEO = "video"
    VLM_AUDIT = "vlm_audit"
    AUDIO = "audio"


class ReceiptState(StrEnum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    COMPLETED = "completed"
    FAILED = "failed"
    SUBMISSION_UNKNOWN = "submission_unknown"


class KeyframeRole(StrEnum):
    START = "start"
    END = "end"


# ---------------------------------------------------------------------------
# 1. ProductBible Models (schemas/product_bible.schema.json)
# ---------------------------------------------------------------------------


class ProductAsset(StrictModel):
    asset_id: str = Field(pattern=ASSET_ID_PATTERN)
    role: ViewRole
    file_path: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_PATTERN)
    width: int = Field(ge=16)
    height: int = Field(ge=16)
    aspect_ratio: float = Field(gt=0)
    has_alpha: bool
    is_canonical_generated: bool
    notes: str = ""


class CanonicalPack(StrictModel):
    hero_front_asset_id: str = Field(pattern=ASSET_ID_PATTERN)
    multi_view_sheet_asset_id: str | None = Field(default=None, pattern=ASSET_ID_PATTERN)
    alpha_cutout_asset_id: str | None = Field(default=None, pattern=ASSET_ID_PATTERN)
    logo_closeup_asset_id: str | None = Field(default=None, pattern=ASSET_ID_PATTERN)
    manifest_sha256: str = Field(pattern=SHA256_PATTERN)


class TextInvariant(StrictModel):
    text_id: str = Field(pattern=TEXT_ID_PATTERN)
    exact_text: str = Field(min_length=1, max_length=200)
    zone: TextZone
    case_sensitive: bool = True
    font_style: str = ""
    color_hex: str | None = Field(default=None, pattern=HEX_COLOR_PATTERN)
    min_ocr_similarity: float = Field(default=0.95, ge=0.5, le=1.0)
    is_hard_fail: bool = True


class ColorInvariant(StrictModel):
    color_id: str = Field(pattern=COLOR_ID_PATTERN)
    part_name: str = Field(min_length=1, max_length=80)
    hex: str = Field(pattern=HEX_COLOR_PATTERN)
    lab: tuple[float, float, float]
    pantone: str | None = None
    finish: MaterialFinish
    max_delta_e_00: float = Field(default=6.0, gt=0.0, le=30.0)
    is_hard_fail: bool = True


class CanonicalAspectRatios(StrictModel):
    front: float | None = Field(default=None, gt=0.0)
    back: float | None = Field(default=None, gt=0.0)
    side: float | None = Field(default=None, gt=0.0)
    top: float | None = Field(default=None, gt=0.0)


class PhysicalDimensionsMm(StrictModel):
    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)
    depth: float = Field(gt=0.0)


class GeometryInvariant(StrictModel):
    rigidity: Rigidity
    canonical_aspect_ratios: CanonicalAspectRatios = Field(default_factory=CanonicalAspectRatios)
    aspect_tolerance_pct: float = Field(default=8.0, gt=0.0, le=40.0)
    silhouette_iou_min: float = Field(default=0.90, ge=0.5, le=1.0)
    physical_dimensions_mm: PhysicalDimensionsMm | None = None


class StructuralFeature(StrictModel):
    feature_id: str = Field(pattern=FEATURE_ID_PATTERN)
    name: str = Field(min_length=1, max_length=100)
    zone: str = Field(min_length=1, max_length=60)
    count: int = Field(ge=1)
    description: str = Field(min_length=3, max_length=300)
    required_visibility_views: list[ViewRole] = Field(default_factory=list)
    is_hard_fail: bool = True


class ZoneOwnership(StrictModel):
    front_only: list[str] = Field(default_factory=list)
    back_only: list[str] = Field(default_factory=list)
    side_only: list[str] = Field(default_factory=list)
    top_only: list[str] = Field(default_factory=list)
    bottom_only: list[str] = Field(default_factory=list)
    prohibited_bleed_rules: list[str] = Field(default_factory=list)


class ProductInvariants(StrictModel):
    must_preserve_text: list[TextInvariant] = Field(default_factory=list)
    forbidden_text: list[str] = Field(default_factory=list)
    color_palette: list[ColorInvariant] = Field(min_length=1)
    geometry: GeometryInvariant
    structural_features: list[StructuralFeature] = Field(default_factory=list)
    zone_ownership: ZoneOwnership = Field(default_factory=ZoneOwnership)
    prohibited_drifts: list[str] = Field(default_factory=list)

    @field_validator("forbidden_text")
    @classmethod
    def _validate_forbidden_text(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        deduped: list[str] = []
        for item in value:
            if not (1 <= len(item) <= 120):
                raise ValueError(f"forbidden_text item length must be 1..120: {item!r}")
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped

    @field_validator("prohibited_drifts")
    @classmethod
    def _validate_prohibited_drifts(cls, value: list[str]) -> list[str]:
        for item in value:
            if not (3 <= len(item) <= 240):
                raise ValueError(f"prohibited_drifts item length must be 3..240: {item!r}")
        return value


class UserRequirements(StrictModel):
    target_platform: TargetPlatform = TargetPlatform.GENERIC
    target_aspect_ratio: AspectRatio = AspectRatio.R_9_16
    target_consistency_score: float = Field(default=99.0, ge=80.0, le=100.0)
    creative_constraints: list[str] = Field(default_factory=list)
    compliance_rules: list[str] = Field(default_factory=list)


class GateG1Status(StrictModel):
    passed: bool
    checked_at: UtcDateTime = Field(default_factory=utc_now)
    blocking_issues: list[str] = Field(default_factory=list)


class ProductBible(StrictModel):
    schema_version: str = Field(default=SCHEMA_VERSION, pattern=SCHEMA_VERSION_PATTERN)
    product_id: str = Field(pattern=PRODUCT_ID_PATTERN)
    product_name: str = Field(min_length=1, max_length=200)
    brand_name: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=80)
    created_at: UtcDateTime = Field(default_factory=utc_now)
    updated_at: UtcDateTime = Field(default_factory=utc_now)
    assets: list[ProductAsset] = Field(min_length=1)
    canonical_pack: CanonicalPack
    invariants: ProductInvariants
    user_requirements: UserRequirements = Field(default_factory=UserRequirements)
    gate_g1_status: GateG1Status
    metadata: dict[str, Any] = Field(default_factory=dict)

    def get_asset(self, asset_id: str) -> ProductAsset | None:
        for asset in self.assets:
            if asset.asset_id == asset_id:
                return asset
        return None

    def assets_by_role(self, role: ViewRole | str) -> list[ProductAsset]:
        target = ViewRole(role)
        return [asset for asset in self.assets if asset.role == target]

    @property
    def hero_front_asset(self) -> ProductAsset | None:
        return self.get_asset(self.canonical_pack.hero_front_asset_id)


# ---------------------------------------------------------------------------
# 2. ShotPlan Models (schemas/shot_plan.schema.json)
# ---------------------------------------------------------------------------


class GlobalShotSpec(StrictModel):
    aspect_ratio: AspectRatio = AspectRatio.R_9_16
    resolution: Resolution = Resolution.P768
    fps: int = Field(default=24, ge=12, le=60)
    target_total_duration_sec: float = Field(gt=0.0, le=180.0)
    target_consistency_score: float = Field(default=99.0, ge=80.0, le=100.0)
    style_guide: str = ""
    negative_constraints: list[str] = Field(default_factory=list)
    audio_strategy: AudioStrategy = AudioStrategy.EXTERNAL_TTS
    subtitle_strategy: SubtitleStrategy = SubtitleStrategy.POST_RENDER_LOCAL


class MethodologyRef(StrictModel):
    rule_id: str = Field(min_length=2, max_length=40)
    summary: str = Field(min_length=3, max_length=300)
    applied_to_shots: list[str] = Field(default_factory=list)

    @field_validator("applied_to_shots")
    @classmethod
    def _validate_shot_ids(cls, value: list[str]) -> list[str]:
        import re

        pat = re.compile(SHOT_ID_PATTERN)
        for sid in value:
            if not pat.match(sid):
                raise ValueError(f"Invalid shot_id in applied_to_shots: {sid!r}")
        return value


class CostEstimate(StrictModel):
    keyframe_cny: float = Field(ge=0.0)
    video_cny: float = Field(ge=0.0)
    vlm_audit_cny: float = Field(ge=0.0)
    total_cny: float = Field(ge=0.0)
    budget_cap_cny: float = Field(ge=0.0)
    within_budget: bool


class RefBinding(StrictModel):
    slot_index: int = Field(ge=1, le=30)
    asset_id: str = Field(pattern=ASSET_ID_PATTERN)
    role_in_prompt: str = Field(min_length=2, max_length=120)
    purpose: RefPurpose


class KeyframeSpec(StrictModel):
    required: bool
    generate_end_frame: bool
    start_keyframe_prompt: str | None = None
    end_keyframe_prompt: str | None = None
    keyframe_provider: ProviderName
    keyframe_model: str = Field(min_length=1, max_length=80)
    min_keyframe_score: float = Field(default=99.0, ge=80.0, le=100.0)


class VideoPrompt(StrictModel):
    positive_prompt: str = Field(min_length=1)
    invariant_lock_suffix: str = ""
    negative_prompt: str = ""

    def full_positive_prompt(self) -> str:
        if not self.invariant_lock_suffix:
            return self.positive_prompt
        return f"{self.positive_prompt}\n{self.invariant_lock_suffix}"


class AuditOverrides(StrictModel):
    min_score: float = Field(default=99.0, ge=80.0, le=100.0)
    active_text_ids: list[str] = Field(default_factory=list)
    active_color_ids: list[str] = Field(default_factory=list)
    active_feature_ids: list[str] = Field(default_factory=list)
    sample_fps: float = Field(default=2.0, gt=0.0, le=30.0)

    @field_validator("active_text_ids")
    @classmethod
    def _validate_text_ids(cls, value: list[str]) -> list[str]:
        import re

        pat = re.compile(TEXT_ID_PATTERN)
        for item in value:
            if not pat.match(item):
                raise ValueError(f"Invalid text_id: {item!r}")
        return value

    @field_validator("active_color_ids")
    @classmethod
    def _validate_color_ids(cls, value: list[str]) -> list[str]:
        import re

        pat = re.compile(COLOR_ID_PATTERN)
        for item in value:
            if not pat.match(item):
                raise ValueError(f"Invalid color_id: {item!r}")
        return value

    @field_validator("active_feature_ids")
    @classmethod
    def _validate_feature_ids(cls, value: list[str]) -> list[str]:
        import re

        pat = re.compile(FEATURE_ID_PATTERN)
        for item in value:
            if not pat.match(item):
                raise ValueError(f"Invalid feature_id: {item!r}")
        return value


class ShotSpec(StrictModel):
    shot_id: str = Field(pattern=SHOT_ID_PATTERN)
    sequence_index: int = Field(ge=1)
    scene_title: str = Field(min_length=1, max_length=120)
    script_segment: str = Field(min_length=1)
    voiceover_text: str | None = None
    post_subtitle_text: str | None = None
    duration_sec: float = Field(ge=1.0, le=30.0)
    risk_tier: RiskTier
    shot_strategy: ShotStrategy
    provider: ProviderName
    model: str = Field(min_length=1, max_length=80)
    camera_motion: CameraMotion
    motion_amplitude: float = Field(ge=0.0, le=1.0)
    product_screen_coverage_pct: float = Field(ge=5.0, le=100.0)
    required_views: list[ViewRole] = Field(min_length=1)
    ref_bindings: list[RefBinding] = Field(min_length=1)
    keyframe_spec: KeyframeSpec
    video_prompt: VideoPrompt
    audit_overrides: AuditOverrides
    fallback_escalation_order: list[RepairLevel] = Field(min_length=1)


class ShotPlan(StrictModel):
    schema_version: str = Field(default=SCHEMA_VERSION, pattern=SCHEMA_VERSION_PATTERN)
    plan_id: str = Field(pattern=PLAN_ID_PATTERN)
    product_id: str = Field(pattern=PRODUCT_ID_PATTERN)
    bible_manifest_sha256: str = Field(pattern=SHA256_PATTERN)
    created_at: UtcDateTime = Field(default_factory=utc_now)
    source_script: str = ""
    global_spec: GlobalShotSpec
    methodology_refs: list[MethodologyRef] = Field(default_factory=list)
    shots: list[ShotSpec] = Field(min_length=1)
    cost_estimate: CostEstimate
    metadata: dict[str, Any] = Field(default_factory=dict)

    def get_shot(self, shot_id: str) -> ShotSpec | None:
        for shot in self.shots:
            if shot.shot_id == shot_id:
                return shot
        return None


# ---------------------------------------------------------------------------
# 3. AuditReport Models (schemas/audit_report.schema.json)
# ---------------------------------------------------------------------------


class DimensionScore(StrictModel):
    score: float = Field(ge=0.0, le=100.0)
    weight: float = Field(ge=0.0, le=1.0)
    weighted_contribution: float = Field(ge=0.0, le=100.0)
    notes: str = ""


class DimensionScores(StrictModel):
    brand_logo_text: DimensionScore
    geometry_silhouette: DimensionScore
    color_material: DimensionScore
    detail_zone_ownership: DimensionScore
    temporal_stability: DimensionScore


class TechSpecMetrics(StrictModel):
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    duration_sec: float = Field(ge=0.0)
    fps: float = Field(ge=0.0)
    codec: str = ""
    has_audio: bool = False
    spec_passed: bool = True
    issues: list[str] = Field(default_factory=list)


class OcrExpectedMatch(StrictModel):
    text_id: str = Field(pattern=TEXT_ID_PATTERN)
    expected_text: str
    best_observed_text: str
    similarity: float = Field(ge=0.0, le=1.0)
    matched: bool
    worst_frame_index: int | None = Field(default=None, ge=0)


class OcrHit(StrictModel):
    text: str
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)


class OcrMetrics(StrictModel):
    engine: OcrEngine = OcrEngine.NONE
    frames_scanned: int = Field(default=0, ge=0)
    expected_matches: list[OcrExpectedMatch] = Field(default_factory=list)
    forbidden_hits: list[OcrHit] = Field(default_factory=list)
    hallucinated_overlay_hits: list[OcrHit] = Field(default_factory=list)
    ocr_score: float = Field(default=100.0, ge=0.0, le=100.0)


class PartDeltaE(StrictModel):
    color_id: str = Field(pattern=COLOR_ID_PATTERN)
    part_name: str
    expected_hex: str = Field(pattern=HEX_COLOR_PATTERN)
    observed_hex: str = Field(pattern=HEX_COLOR_PATTERN)
    delta_e_00: float = Field(ge=0.0)
    max_allowed: float = Field(gt=0.0)
    passed: bool


class ColorMetrics(StrictModel):
    per_part_delta_e: list[PartDeltaE] = Field(default_factory=list)
    max_delta_e_00: float = Field(default=0.0, ge=0.0)
    mean_delta_e_00: float = Field(default=0.0, ge=0.0)
    color_passed: bool = True


class GeometryMetrics(StrictModel):
    measured_aspect_ratios: list[float] = Field(default_factory=list)
    max_aspect_error_pct: float = Field(default=0.0, ge=0.0)
    silhouette_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    geometry_passed: bool = True

    @field_validator("measured_aspect_ratios")
    @classmethod
    def _validate_positive_ratios(cls, value: list[float]) -> list[float]:
        for item in value:
            if item <= 0.0:
                raise ValueError(f"measured_aspect_ratios must be > 0, got {item}")
        return value


class TemporalMetrics(StrictModel):
    frames_analyzed: int = Field(default=0, ge=0)
    min_adjacent_ssim: float | None = Field(default=None, ge=-1.0, le=1.0)
    mean_adjacent_ssim: float | None = Field(default=None, ge=-1.0, le=1.0)
    flicker_spikes_sec: list[float] = Field(default_factory=list)
    temporal_passed: bool = True

    @field_validator("flicker_spikes_sec")
    @classmethod
    def _validate_nonneg_spikes(cls, value: list[float]) -> list[float]:
        for item in value:
            if item < 0.0:
                raise ValueError(f"flicker_spikes_sec must be >= 0, got {item}")
        return value


class DeterministicMetrics(StrictModel):
    tech_spec: TechSpecMetrics
    ocr_results: OcrMetrics
    color_metrics: ColorMetrics
    geometry_metrics: GeometryMetrics
    temporal_metrics: TemporalMetrics


class VlmAuditSummary(StrictModel):
    provider: VlmProviderName
    model: str
    rubric_version: str
    frames_inspected: int = Field(ge=0)
    summary: str
    raw_response_path: str | None = None


class SampledFrameRecord(StrictModel):
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    file_path: str = Field(min_length=1)
    contact_sheet_cell: int | None = Field(default=None, ge=0)
    ocr_texts: list[str] = Field(default_factory=list)
    delta_e_00: float | None = Field(default=None, ge=0.0)
    ssim_from_prev: float | None = Field(default=None, ge=-1.0, le=1.0)
    defect_ids: list[str] = Field(default_factory=list)

    @field_validator("defect_ids")
    @classmethod
    def _validate_defect_ids(cls, value: list[str]) -> list[str]:
        import re

        pat = re.compile(DEFECT_ID_PATTERN)
        for did in value:
            if not pat.match(did):
                raise ValueError(f"Invalid defect_id: {did!r}")
        return value


class Defect(StrictModel):
    defect_id: str = Field(pattern=DEFECT_ID_PATTERN)
    category: DefectCategory
    severity: Severity
    hard_fail: bool
    source: DefectSource
    timestamp_sec: float = Field(ge=0.0)
    frame_index: int = Field(ge=0)
    bbox_norm: tuple[float, float, float, float] | None = None
    evidence_frame_path: str | None = None
    reference_asset_id: str | None = Field(default=None, pattern=ASSET_ID_PATTERN)
    expected: str = Field(min_length=1)
    observed: str = Field(min_length=1)
    root_cause_hypothesis: str = Field(min_length=1)
    recommended_repair_level: RepairLevel
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("bbox_norm")
    @classmethod
    def _validate_bbox(
        cls, value: tuple[float, float, float, float] | None
    ) -> tuple[float, float, float, float] | None:
        if value is not None:
            for coord in value:
                if not (0.0 <= coord <= 1.0):
                    raise ValueError(f"bbox_norm coordinates must be in [0, 1], got {value}")
        return value


class DefectCounts(StrictModel):
    critical: int = Field(default=0, ge=0)
    major: int = Field(default=0, ge=0)
    minor: int = Field(default=0, ge=0)
    total: int = Field(default=0, ge=0)

    @classmethod
    def from_defects(cls, defects: list[Defect]) -> DefectCounts:
        critical = sum(1 for d in defects if d.severity == Severity.CRITICAL)
        major = sum(1 for d in defects if d.severity == Severity.MAJOR)
        minor = sum(1 for d in defects if d.severity == Severity.MINOR)
        return cls(
            critical=critical,
            major=major,
            minor=minor,
            total=len(defects),
        )


class AuditReport(StrictModel):
    schema_version: str = Field(default=SCHEMA_VERSION, pattern=SCHEMA_VERSION_PATTERN)
    audit_id: str = Field(pattern=AUDIT_ID_PATTERN)
    run_id: str = Field(pattern=RUN_ID_PATTERN)
    product_id: str = Field(pattern=PRODUCT_ID_PATTERN)
    shot_id: str | None = Field(default=None, pattern=SHOT_ID_PATTERN)
    candidate_id: str = Field(pattern=AUDIT_CANDIDATE_ID_PATTERN)
    artifact_type: ArtifactType
    artifact_path: str = Field(min_length=1)
    contact_sheet_path: str | None = None
    audited_at: UtcDateTime = Field(default_factory=utc_now)
    target_score: float = Field(default=99.0, ge=80.0, le=100.0)
    passed: bool
    decision: AuditDecision
    composite_score: float = Field(ge=0.0, le=100.0)
    raw_weighted_score: float = Field(ge=0.0, le=100.0)
    hard_fail_triggered: bool
    hard_fail_reasons: list[str] = Field(default_factory=list)
    dimension_scores: DimensionScores
    deterministic_metrics: DeterministicMetrics
    vlm_audit: VlmAuditSummary | None = None
    sampled_frames: list[SampledFrameRecord] = Field(default_factory=list)
    defects: list[Defect] = Field(default_factory=list)
    defect_counts: DefectCounts
    audit_cost_cny: float = Field(default=0.0, ge=0.0)
    duration_ms: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_shot_id_vs_artifact_type(self) -> AuditReport:
        if self.artifact_type != ArtifactType.ASSEMBLED_VIDEO and self.shot_id is None:
            raise ValueError("shot_id may only be null when artifact_type is assembled_video")
        return self


# ---------------------------------------------------------------------------
# 4. IterationState Models (schemas/iteration_state.schema.json)
# ---------------------------------------------------------------------------


class IterationConfig(StrictModel):
    target_score: float = Field(default=99.0, ge=80.0, le=100.0)
    max_iterations_per_shot: int = Field(default=5, ge=1, le=20)
    max_keyframe_attempts: int = Field(default=3, ge=1, le=10)
    max_total_spend_cny: float = Field(default=30.0, ge=0.0)
    allow_live_apis: bool = False
    allow_hybrid_composite_fallback: bool = True
    dry_run: bool = False


class BudgetState(StrictModel):
    spent_cny: float = Field(default=0.0, ge=0.0)
    keyframe_cny: float = Field(default=0.0, ge=0.0)
    video_cny: float = Field(default=0.0, ge=0.0)
    audit_cny: float = Field(default=0.0, ge=0.0)
    remaining_cny: float = Field(default=30.0, ge=0.0)


class ProviderReceipt(StrictModel):
    receipt_id: str = Field(pattern=RECEIPT_ID_PATTERN)
    idempotency_key: str = Field(min_length=8, max_length=128)
    provider: ProviderName
    model: str = Field(min_length=1)
    stage: ReceiptStage
    shot_id: str | None = Field(default=None, pattern=SHOT_ID_PATTERN)
    candidate_id: str | None = None
    external_task_id: str | None = None
    state: ReceiptState
    cost_cny: float = Field(default=0.0, ge=0.0)
    created_at: UtcDateTime = Field(default_factory=utc_now)
    updated_at: UtcDateTime = Field(default_factory=utc_now)


class KeyframeAttempt(StrictModel):
    attempt: int = Field(ge=1)
    role: KeyframeRole
    image_path: str = Field(min_length=1)
    audit_report_path: str | None = None
    score: float = Field(ge=0.0, le=100.0)
    passed: bool
    provider: ProviderName
    model: str
    cost_cny: float = Field(default=0.0, ge=0.0)


class RepairRecord(StrictModel):
    repair_id: str = Field(pattern=REPAIR_ID_PATTERN)
    from_candidate_id: str = Field(pattern=CANDIDATE_ID_PATTERN)
    to_candidate_id: str = Field(pattern=CANDIDATE_ID_PATTERN)
    trigger_defect_ids: list[str] = Field(min_length=1)
    repair_level: RepairLevel
    action_type: str = Field(min_length=2, max_length=80)
    rationale: str = Field(min_length=3)
    patch_diff: dict[str, Any] = Field(default_factory=dict)
    applied_at: UtcDateTime = Field(default_factory=utc_now)

    @field_validator("trigger_defect_ids")
    @classmethod
    def _validate_trigger_defects(cls, value: list[str]) -> list[str]:
        import re

        pat = re.compile(DEFECT_ID_PATTERN)
        for did in value:
            if not pat.match(did):
                raise ValueError(f"Invalid trigger_defect_id: {did!r}")
        return value


# Ergonomic alias matching architecture & builder briefs
RepairAction = RepairRecord


class CandidateRecord(StrictModel):
    candidate_id: str = Field(pattern=CANDIDATE_ID_PATTERN)
    attempt_index: int = Field(ge=1)
    parent_candidate_id: str | None = Field(default=None, pattern=CANDIDATE_ID_PATTERN)
    strategy: ShotStrategy
    provider: ProviderName
    model: str
    start_keyframe_path: str | None = None
    end_keyframe_path: str | None = None
    video_path: str | None = None
    prompt_snapshot: str = ""
    repair_applied: RepairRecord | None = None
    audit_id: str | None = Field(default=None, pattern=AUDIT_ID_PATTERN)
    audit_report_path: str | None = None
    composite_score: float = Field(ge=0.0, le=100.0)
    critical_count: int = Field(default=0, ge=0)
    major_count: int = Field(default=0, ge=0)
    minor_count: int = Field(default=0, ge=0)
    passed: bool = False
    is_regression: bool = False
    selected_as_best: bool = False
    cost_cny: float = Field(default=0.0, ge=0.0)
    created_at: UtcDateTime = Field(default_factory=utc_now)

    def rank_key(self) -> tuple[int, int, int, float, int]:
        """Lexicographic Pareto rank key per architecture.md section 6.2."""
        return (
            1 if self.passed else 0,
            -self.critical_count,
            -self.major_count,
            round(self.composite_score, 3),
            -self.minor_count,
        )


class EscalationReport(StrictModel):
    reason: str = Field(min_length=3)
    best_candidate_id: str | None = Field(default=None, pattern=CANDIDATE_ID_PATTERN)
    remaining_defect_ids: list[str] = Field(default_factory=list)
    worst_evidence_frames: list[str] = Field(default_factory=list)
    recommended_human_actions: list[str] = Field(min_length=1)

    @field_validator("remaining_defect_ids")
    @classmethod
    def _validate_remaining_defects(cls, value: list[str]) -> list[str]:
        import re

        pat = re.compile(DEFECT_ID_PATTERN)
        for did in value:
            if not pat.match(did):
                raise ValueError(f"Invalid remaining_defect_id: {did!r}")
        return value


class ShotIterationState(StrictModel):
    shot_id: str = Field(pattern=SHOT_ID_PATTERN)
    status: ShotStatus = ShotStatus.PENDING
    current_attempt: int = Field(default=0, ge=0)
    max_attempts: int = Field(default=5, ge=1)
    best_candidate_id: str | None = Field(default=None, pattern=CANDIDATE_ID_PATTERN)
    best_score: float = Field(default=0.0, ge=0.0, le=100.0)
    best_critical_count: int = Field(default=0, ge=0)
    best_major_count: int = Field(default=0, ge=0)
    keyframe_gate_history: list[KeyframeAttempt] = Field(default_factory=list)
    candidates: list[CandidateRecord] = Field(default_factory=list)
    repair_history: list[RepairRecord] = Field(default_factory=list)
    escalation_report: EscalationReport | None = None

    def get_candidate(self, candidate_id: str) -> CandidateRecord | None:
        for cand in self.candidates:
            if cand.candidate_id == candidate_id:
                return cand
        return None


# Ergonomic alias matching architecture & builder briefs
ShotRunState = ShotIterationState


class AssemblyState(StrictModel):
    assembled_video_path: str | None = None
    final_audit_report_path: str | None = None
    html_report_path: str | None = None
    final_score: float | None = Field(default=None, ge=0.0, le=100.0)
    passed: bool = False
    assembled_at: UtcDateTime | None = None


class IterationState(StrictModel):
    schema_version: str = Field(default=SCHEMA_VERSION, pattern=SCHEMA_VERSION_PATTERN)
    run_id: str = Field(pattern=RUN_ID_PATTERN)
    product_id: str = Field(pattern=PRODUCT_ID_PATTERN)
    plan_id: str = Field(pattern=PLAN_ID_PATTERN)
    status: RunStatus = RunStatus.INITIALIZED
    started_at: UtcDateTime = Field(default_factory=utc_now)
    updated_at: UtcDateTime = Field(default_factory=utc_now)
    finished_at: UtcDateTime | None = None
    config: IterationConfig = Field(default_factory=IterationConfig)
    budget: BudgetState = Field(default_factory=BudgetState)
    receipts: list[ProviderReceipt] = Field(default_factory=list)
    shots: list[ShotIterationState] = Field(min_length=1)
    assembly: AssemblyState | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def get_shot_state(self, shot_id: str) -> ShotIterationState | None:
        for shot_state in self.shots:
            if shot_state.shot_id == shot_id:
                return shot_state
        return None


__all__ = [
    "SCHEMA_VERSION",
    "utc_now",
    "StrictModel",
    # Enums
    "ViewRole",
    "TextZone",
    "MaterialFinish",
    "Rigidity",
    "TargetPlatform",
    "AspectRatio",
    "Resolution",
    "AudioStrategy",
    "SubtitleStrategy",
    "RiskTier",
    "ShotStrategy",
    "ProviderName",
    "CameraMotion",
    "RepairLevel",
    "RefPurpose",
    "ArtifactType",
    "AuditDecision",
    "OcrEngine",
    "VlmProviderName",
    "DefectCategory",
    "Severity",
    "DefectSource",
    "RunStatus",
    "ShotStatus",
    "ReceiptStage",
    "ReceiptState",
    "KeyframeRole",
    # ProductBible
    "ProductAsset",
    "CanonicalPack",
    "TextInvariant",
    "ColorInvariant",
    "CanonicalAspectRatios",
    "PhysicalDimensionsMm",
    "GeometryInvariant",
    "StructuralFeature",
    "ZoneOwnership",
    "ProductInvariants",
    "UserRequirements",
    "GateG1Status",
    "ProductBible",
    # ShotPlan
    "GlobalShotSpec",
    "MethodologyRef",
    "CostEstimate",
    "RefBinding",
    "KeyframeSpec",
    "VideoPrompt",
    "AuditOverrides",
    "ShotSpec",
    "ShotPlan",
    # AuditReport
    "DimensionScore",
    "DimensionScores",
    "TechSpecMetrics",
    "OcrExpectedMatch",
    "OcrHit",
    "OcrMetrics",
    "PartDeltaE",
    "ColorMetrics",
    "GeometryMetrics",
    "TemporalMetrics",
    "DeterministicMetrics",
    "VlmAuditSummary",
    "SampledFrameRecord",
    "Defect",
    "DefectCounts",
    "AuditReport",
    # IterationState
    "IterationConfig",
    "BudgetState",
    "ProviderReceipt",
    "KeyframeAttempt",
    "RepairRecord",
    "RepairAction",
    "CandidateRecord",
    "EscalationReport",
    "ShotIterationState",
    "ShotRunState",
    "AssemblyState",
    "IterationState",
]
