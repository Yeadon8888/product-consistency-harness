"""Stage 5: Multi-Layer Product Consistency Inspector (`inspector`).

Exports:
- Layer A (`frame_sampler`): `probe_video`, `probe_image`, `sample_video_frames`, `build_contact_sheet`
- Layer B (`cv_checks`, `ocr_checks`): `ciede2000`, `check_color_fidelity`,
  `check_geometry_and_silhouette`, `compute_ssim`, `check_temporal_stability`,
  `run_ocr`, `run_ocr_batch`, `levenshtein_similarity`, `check_ocr_consistency`
- Layer C (`vlm_auditor`): `VLMProviderProtocol`, `VLMAuditRequestPayload`,
  `build_vlm_rubric_prompt`, `parse_vlm_response`, `run_vlm_audit`
- Layer D (`scorer`): `ConsistencyInspector`, `compute_consistency_score`
"""

from consistency_harness.inspector.cv_checks import (
    ColorCheckResult,
    DominantColorCluster,
    GeometryCheckResult,
    TemporalCheckResult,
    check_color_fidelity,
    check_geometry_and_silhouette,
    check_temporal_stability,
    ciede2000,
    compute_mask_iou,
    compute_mask_solidity,
    compute_ssim,
    extract_dominant_foreground_clusters,
    get_product_bbox_norm,
    isolate_product_mask,
)
from consistency_harness.inspector.frame_sampler import (
    SampledFrame,
    VideoProbeResult,
    build_contact_sheet,
    probe_image,
    probe_video,
    sample_video_frames,
)
from consistency_harness.inspector.ocr_checks import (
    OcrCheckResult,
    OcrDetection,
    check_ocr_consistency,
    levenshtein_distance,
    levenshtein_similarity,
    run_ocr,
    run_ocr_batch,
)
from consistency_harness.inspector.scorer import (
    DIMENSION_WEIGHTS,
    HARD_FAIL_SCORE_CAP,
    MAJOR_DEFECT_SCORE_CAP,
    ConsistencyInspector,
    ScoreComputation,
    apply_vlm_verdict,
    compute_consistency_score,
)
from consistency_harness.inspector.vlm_auditor import (
    RUBRIC_VERSION,
    VLMAuditParsedResult,
    VLMAuditRequestPayload,
    VLMProviderLike,
    VLMProviderProtocol,
    build_vlm_rubric_prompt,
    collect_reference_images,
    extract_json_object,
    parse_vlm_response,
    reconcile_deterministic_and_vlm,
    run_vlm_audit,
    write_agent_vlm_prompt_bundle,
)

__all__ = [
    # frame_sampler
    "VideoProbeResult",
    "SampledFrame",
    "probe_image",
    "probe_video",
    "sample_video_frames",
    "build_contact_sheet",
    # cv_checks
    "ciede2000",
    "isolate_product_mask",
    "get_product_bbox_norm",
    "DominantColorCluster",
    "extract_dominant_foreground_clusters",
    "ColorCheckResult",
    "check_color_fidelity",
    "compute_mask_iou",
    "compute_mask_solidity",
    "GeometryCheckResult",
    "check_geometry_and_silhouette",
    "compute_ssim",
    "TemporalCheckResult",
    "check_temporal_stability",
    # ocr_checks
    "OcrDetection",
    "levenshtein_distance",
    "levenshtein_similarity",
    "run_ocr",
    "run_ocr_batch",
    "OcrCheckResult",
    "check_ocr_consistency",
    # vlm_auditor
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
    # scorer
    "DIMENSION_WEIGHTS",
    "HARD_FAIL_SCORE_CAP",
    "MAJOR_DEFECT_SCORE_CAP",
    "ScoreComputation",
    "compute_consistency_score",
    "ConsistencyInspector",
    "apply_vlm_verdict",
]
