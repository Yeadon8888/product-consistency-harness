"""Layer D: 99% Weighted Consistency Scorer, Hard-Fail Veto Engine & `ConsistencyInspector`.

Implements the exact architecture.md scoring contract:
  raw = 0.25*logo_text + 0.25*geometry + 0.20*color_material + 0.15*detail_zone + 0.15*temporal
Hard-Fail Veto Caps:
  - Any critical (or hard_fail) defect -> hard_fail_triggered=True, composite = min(raw, 85.0)
  - Else any major defect -> composite = min(raw, 96.5)
  - passed = (not hard_fail_triggered and critical == 0 and major == 0 and composite >= target_score)

Every returned `AuditReport` is strictly validated against `schemas/audit_report.schema.json`.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from consistency_harness.bible.reference_pack import compute_file_sha256
from consistency_harness.inspector.cv_checks import (
    check_color_fidelity,
    check_geometry_and_silhouette,
    check_temporal_stability,
)
from consistency_harness.inspector.frame_sampler import (
    SampledFrame,
    build_contact_sheet,
    probe_image,
    probe_video,
    sample_video_frames,
)
from consistency_harness.inspector.ocr_checks import check_ocr_consistency
from consistency_harness.inspector.vlm_auditor import (
    RUBRIC_VERSION,
    VLMProviderLike,
    parse_vlm_response,
    reconcile_deterministic_and_vlm,
    run_vlm_audit,
    write_agent_vlm_prompt_bundle,
)
from consistency_harness.models import (
    ArtifactType,
    AuditDecision,
    AuditReport,
    ColorMetrics,
    Defect,
    DefectCategory,
    DefectCounts,
    DefectSource,
    DeterministicMetrics,
    DimensionScore,
    DimensionScores,
    GeometryMetrics,
    OcrEngine,
    OcrMetrics,
    ProductBible,
    RepairLevel,
    SampledFrameRecord,
    Severity,
    ShotSpec,
    TechSpecMetrics,
    TemporalMetrics,
    VlmAuditSummary,
    VlmProviderName,
    utc_now,
)
from consistency_harness.schema_utils import dump_validated_json, validate_json_file, validate_model

DIMENSION_WEIGHTS: dict[str, float] = {
    "brand_logo_text": 0.25,
    "geometry_silhouette": 0.25,
    "color_material": 0.20,
    "detail_zone_ownership": 0.15,
    "temporal_stability": 0.15,
}

HARD_FAIL_SCORE_CAP = 85.0
MAJOR_DEFECT_SCORE_CAP = 96.5


@dataclass(frozen=True)
class ScoreComputation:
    dimension_scores: DimensionScores
    raw_weighted_score: float
    composite_score: float
    hard_fail_triggered: bool
    hard_fail_reasons: list[str]
    defect_counts: DefectCounts
    passed: bool
    decision: AuditDecision


def compute_consistency_score(
    dimension_values: dict[str, float],
    defects: Sequence[Defect],
    *,
    dimension_notes: dict[str, str] | None = None,
    target_score: float = 99.0,
    has_frames: bool = True,
    spec_passed: bool = True,
) -> ScoreComputation:
    """Compute exact 99% weighted composite score, apply hard-fail/major veto caps, and decide PASS/FAIL."""
    notes_map = dimension_notes or {}

    def _dim(key: str) -> DimensionScore:
        w = DIMENSION_WEIGHTS[key]
        s = round(max(0.0, min(100.0, float(dimension_values.get(key, 100.0)))), 3)
        return DimensionScore(
            score=s,
            weight=w,
            weighted_contribution=round(s * w, 4),
            notes=notes_map.get(key, ""),
        )

    dim_scores = DimensionScores(
        brand_logo_text=_dim("brand_logo_text"),
        geometry_silhouette=_dim("geometry_silhouette"),
        color_material=_dim("color_material"),
        detail_zone_ownership=_dim("detail_zone_ownership"),
        temporal_stability=_dim("temporal_stability"),
    )

    raw_weighted = round(
        dim_scores.brand_logo_text.score * 0.25
        + dim_scores.geometry_silhouette.score * 0.25
        + dim_scores.color_material.score * 0.20
        + dim_scores.detail_zone_ownership.score * 0.15
        + dim_scores.temporal_stability.score * 0.15,
        3,
    )
    raw_weighted = max(0.0, min(100.0, raw_weighted))

    defect_list = list(defects)
    counts = DefectCounts.from_defects(defect_list)

    hard_fail_defects = [
        d for d in defect_list if d.severity == Severity.CRITICAL or d.hard_fail
    ]
    hard_fail_triggered = len(hard_fail_defects) > 0
    hard_fail_reasons = [
        f"[{d.category.value}] {d.observed} (expected: {d.expected})"
        for d in hard_fail_defects
    ]

    composite = raw_weighted
    if hard_fail_triggered or counts.critical > 0:
        composite = min(composite, HARD_FAIL_SCORE_CAP)
    elif counts.major > 0:
        composite = min(composite, MAJOR_DEFECT_SCORE_CAP)
    composite = round(max(0.0, min(100.0, composite)), 3)

    passed = (
        has_frames and spec_passed
        and set(DIMENSION_WEIGHTS).issubset(dimension_values)
        and not hard_fail_triggered
        and counts.critical == 0
        and counts.major == 0
        and composite >= max(99.0, target_score)
    )

    if passed:
        decision = AuditDecision.PASS
    elif not has_frames or not set(DIMENSION_WEIGHTS).issubset(dimension_values):
        decision = AuditDecision.ERROR
    elif hard_fail_triggered or counts.critical > 0:
        decision = AuditDecision.FAIL_HARD_GATE
    else:
        decision = AuditDecision.FAIL_SCORE

    return ScoreComputation(
        dimension_scores=dim_scores,
        raw_weighted_score=raw_weighted,
        composite_score=composite,
        hard_fail_triggered=hard_fail_triggered,
        hard_fail_reasons=hard_fail_reasons,
        defect_counts=counts,
        passed=passed,
        decision=decision,
    )


def _normalize_run_id(run_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (run_id or "").strip())
    if not cleaned.startswith("run_"):
        cleaned = f"run_{cleaned}"
    if len(cleaned) < 7:
        cleaned = f"{cleaned}_001"
    return cleaned[:67]


def _make_audit_id(candidate_id: str, artifact_path: Path) -> str:
    digest = hashlib.sha256(
        f"{candidate_id}:{artifact_path}:{time.time_ns()}".encode("utf-8")
    ).hexdigest()[:8]
    safe_cand = re.sub(r"[^a-zA-Z0-9_-]+", "_", candidate_id)[:46]
    return f"audit_{safe_cand}_{digest}"[:68]


def _assign_defect_ids(defects: Sequence[Defect]) -> list[Defect]:
    assigned: list[Defect] = []
    for idx, defect in enumerate(defects, start=1):
        assigned.append(defect.model_copy(update={"defect_id": f"def_{idx:03d}"}))
    return assigned


class ConsistencyInspector:
    """Multi-layer 99% Product Consistency Inspector (Frames -> CV -> OCR -> VLM -> Score)."""

    def __init__(
        self,
        *,
        target_score: float = 99.0,
        prefer_ocr_engine: str | None = None,
        max_frames: int = 24,
        scene_threshold: float = 0.20,
        save_report_json: bool = True,
    ) -> None:
        self.target_score = float(target_score)
        self.prefer_ocr_engine = prefer_ocr_engine
        self.max_frames = int(max_frames)
        self.scene_threshold = float(scene_threshold)
        self.save_report_json = bool(save_report_json)

    def inspect_keyframe(
        self,
        bible: ProductBible,
        shot: ShotSpec | None,
        image_path: Path | str,
        out_dir: Path | str,
        vlm_provider: VLMProviderLike = None,
        *,
        run_id: str = "run_inspect_001",
        candidate_id: str | None = None,
        keyframe_role: str = "start",
        attempt: int = 1,
        target_score: float | None = None,
        agent_native_vlm: bool = False,
        require_2k: bool = False,
    ) -> AuditReport:
        """Audit a single candidate keyframe image against `ProductBible` invariants."""
        t0 = time.perf_counter()
        img_path = Path(image_path).resolve()
        work_dir = Path(out_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

        resolved_shot_id = shot.shot_id if shot is not None else "shot_01"
        role_clean = "end" if str(keyframe_role).lower() == "end" else "start"
        eff_attempt = max(1, min(99, int(attempt)))
        resolved_cand_id = candidate_id or f"kf_{resolved_shot_id}_{role_clean}_a{eff_attempt}"
        eff_target = self._resolve_target_score(bible, shot, target_score, is_keyframe=True)

        tech_spec = probe_image(img_path)
        if require_2k and max(tech_spec.width, tech_spec.height) < 2048:
            tech_spec.spec_passed = False
            tech_spec.issues.append("Keyframe long edge below 2048 pixels.")
        frames: list[SampledFrame] = []
        if tech_spec.spec_passed:
            frames.append(
                SampledFrame(
                    frame_index=0,
                    timestamp_sec=0.0,
                    file_path=img_path,
                    reason="keyframe",
                    width=tech_spec.width,
                    height=tech_spec.height,
                )
            )

        return self._run_audit_pipeline(
            bible=bible,
            shot=shot,
            artifact_type=ArtifactType.KEYFRAME,
            artifact_path=img_path,
            out_dir=work_dir,
            tech_spec=tech_spec,
            frames=frames,
            vlm_provider=vlm_provider,
            run_id=run_id,
            shot_id=resolved_shot_id,
            candidate_id=resolved_cand_id,
            target_score=eff_target,
            start_time=t0,
            agent_native_vlm=agent_native_vlm,
        )

    def inspect_video(
        self,
        bible: ProductBible,
        shot: ShotSpec | None,
        video_path: Path | str,
        out_dir: Path | str,
        vlm_provider: VLMProviderLike = None,
        *,
        run_id: str = "run_inspect_001",
        candidate_id: str | None = None,
        attempt: int = 1,
        target_score: float | None = None,
        sample_fps: float | None = None,
        artifact_type: ArtifactType = ArtifactType.VIDEO_SHOT,
        agent_native_vlm: bool = False,
    ) -> AuditReport:
        """Audit a generated shot clip (or assembled video) through all 4 inspection layers."""
        t0 = time.perf_counter()
        vid_path = Path(video_path).resolve()
        work_dir = Path(out_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

        if artifact_type == ArtifactType.ASSEMBLED_VIDEO:
            resolved_shot_id: str | None = None
            resolved_cand_id = candidate_id or "assembled_final"
        else:
            resolved_shot_id = shot.shot_id if shot is not None else "shot_01"
            eff_attempt = max(1, min(99, int(attempt)))
            resolved_cand_id = candidate_id or f"{resolved_shot_id}_v{eff_attempt}"

        eff_target = self._resolve_target_score(bible, shot, target_score, is_keyframe=False)
        eff_fps = float(
            sample_fps
            if sample_fps is not None
            else (shot.audit_overrides.sample_fps if shot is not None else 2.0)
        )

        probe = probe_video(vid_path)
        tech_spec = probe.to_tech_spec_metrics()
        frames: list[SampledFrame] = []
        if probe.valid_stream:
            frames_dir = work_dir / "frames"
            frames = sample_video_frames(
                vid_path,
                frames_dir,
                sample_fps=eff_fps,
                scene_threshold=self.scene_threshold,
                max_frames=self.max_frames,
            )

        return self._run_audit_pipeline(
            bible=bible,
            shot=shot,
            artifact_type=artifact_type,
            artifact_path=vid_path,
            out_dir=work_dir,
            tech_spec=tech_spec,
            frames=frames,
            vlm_provider=vlm_provider,
            run_id=run_id,
            shot_id=resolved_shot_id,
            candidate_id=resolved_cand_id,
            target_score=eff_target,
            start_time=t0,
            agent_native_vlm=agent_native_vlm,
        )

    def inspect_assembled_video(
        self,
        bible: ProductBible,
        video_path: Path | str,
        out_dir: Path | str,
        vlm_provider: VLMProviderLike = None,
        *,
        run_id: str = "run_inspect_001",
        target_score: float | None = None,
        sample_fps: float = 1.5,
        agent_native_vlm: bool = False,
    ) -> AuditReport:
        """Convenience entrypoint for Stage 7 whole-video assembled audit."""
        return self.inspect_video(
            bible=bible,
            shot=None,
            video_path=video_path,
            out_dir=out_dir,
            vlm_provider=vlm_provider,
            run_id=run_id,
            candidate_id="assembled_final",
            target_score=target_score,
            sample_fps=sample_fps,
            artifact_type=ArtifactType.ASSEMBLED_VIDEO,
            agent_native_vlm=agent_native_vlm,
        )

    def _resolve_target_score(
        self,
        bible: ProductBible,
        shot: ShotSpec | None,
        explicit_target: float | None,
        *,
        is_keyframe: bool,
    ) -> float:
        if explicit_target is not None:
            return float(explicit_target)
        if shot is not None:
            return float(
                shot.keyframe_spec.min_keyframe_score
                if is_keyframe
                else shot.audit_overrides.min_score
            )
        return float(bible.user_requirements.target_consistency_score or self.target_score)

    def _run_audit_pipeline(
        self,
        *,
        bible: ProductBible,
        shot: ShotSpec | None,
        artifact_type: ArtifactType,
        artifact_path: Path,
        out_dir: Path,
        tech_spec: TechSpecMetrics,
        frames: list[SampledFrame],
        vlm_provider: VLMProviderLike,
        run_id: str,
        shot_id: str | None,
        candidate_id: str,
        target_score: float,
        start_time: float,
        agent_native_vlm: bool = False,
    ) -> AuditReport:
        # 1. Build contact sheet (header bars above tiles, never obscuring pixels)
        contact_sheet_path: Path | None = None
        if frames:
            contact_sheet_path = build_contact_sheet(
                frames,
                out_dir / "contact_sheet.jpg",
                cols=1 if len(frames) == 1 else min(4, len(frames)),
                title=f"AUDIT CONTACT SHEET | {candidate_id}",
            )

        det_defects: list[Defect] = []

        # Technical spec violation gate
        if not tech_spec.spec_passed:
            det_defects.append(
                Defect(
                    defect_id="def_spec_placeholder",
                    category=DefectCategory.TECHNICAL_SPEC_VIOLATION,
                    severity=Severity.CRITICAL,
                    hard_fail=True,
                    source=DefectSource.DETERMINISTIC_SPEC,
                    timestamp_sec=0.0,
                    frame_index=0,
                    bbox_norm=None,
                    evidence_frame_path=str(frames[0].file_path) if frames else None,
                    reference_asset_id=None,
                    expected="Valid, readable media stream meeting minimum resolution and duration spec",
                    observed="; ".join(tech_spec.issues) or "Technical specification check failed",
                    root_cause_hypothesis="Corrupted, empty, or malformed output artifact from generator.",
                    recommended_repair_level=RepairLevel.L4_PROVIDER_STRATEGY_SWITCH,
                    confidence=1.0,
                )
            )

        # 2. Layer B deterministic CV & OCR checks (¥0)
        if frames:
            geom_res = check_geometry_and_silhouette(frames, bible, shot)
            color_res = check_color_fidelity(frames, bible, shot)
            ocr_res = check_ocr_consistency(
                frames,
                bible,
                shot,
                prefer_engine=self.prefer_ocr_engine,
                per_frame_product_bboxes=geom_res.per_frame_bboxes,
            )
            temp_res = check_temporal_stability(
                frames,
                shot,
                per_frame_product_bboxes=geom_res.per_frame_bboxes,
            )

            det_defects.extend(ocr_res.defects)
            det_defects.extend(color_res.defects)
            det_defects.extend(geom_res.defects)
            det_defects.extend(temp_res.defects)

            ocr_metrics = ocr_res.metrics
            color_metrics = color_res.metrics
            geom_metrics = geom_res.metrics
            temp_metrics = temp_res.metrics

            # Derive deterministic detail_zone_ownership baseline
            detail_score = 100.0
            if ocr_metrics.hallucinated_overlay_hits:
                detail_score = min(detail_score, 40.0)
            if geom_res.solidity_delta > 0.12:
                detail_score = min(detail_score, max(60.0, 100.0 - geom_res.solidity_delta * 150.0))
            if any(m.similarity < 0.35 for m in ocr_metrics.expected_matches):
                detail_score = min(detail_score, 85.0)
            if not tech_spec.spec_passed:
                detail_score = min(detail_score, 50.0)

            det_scores: dict[str, float] = {
                "brand_logo_text": ocr_metrics.ocr_score,
                "geometry_silhouette": geom_res.geometry_score,
                "color_material": color_res.color_score,
                "detail_zone_ownership": round(detail_score, 3),
                "temporal_stability": temp_res.temporal_score,
            }
            per_frame_ocr_texts = ocr_res.per_frame_texts
            per_frame_de = color_res.per_frame_max_delta_e
            per_frame_ssim = temp_res.per_frame_ssim_prev
        else:
            ocr_metrics = OcrMetrics(engine=OcrEngine.NONE, frames_scanned=0, ocr_score=0.0)
            color_metrics = ColorMetrics(
                per_part_delta_e=[], max_delta_e_00=0.0, mean_delta_e_00=0.0, color_passed=False
            )
            geom_metrics = GeometryMetrics(
                measured_aspect_ratios=[],
                max_aspect_error_pct=0.0,
                silhouette_iou=None,
                geometry_passed=False,
            )
            temp_metrics = TemporalMetrics(
                frames_analyzed=0,
                min_adjacent_ssim=None,
                mean_adjacent_ssim=None,
                flicker_spikes_sec=[],
                temporal_passed=False,
            )
            det_scores = {
                "brand_logo_text": 0.0,
                "geometry_silhouette": 0.0,
                "color_material": 0.0,
                "detail_zone_ownership": 0.0,
                "temporal_stability": 0.0,
            }
            per_frame_ocr_texts = []
            per_frame_de = []
            per_frame_ssim = []

        # 3. Layer C optional VLM side-by-side audit (skip automatically on unreadable stream)
        det_summary = {
            "tech_spec_passed": tech_spec.spec_passed,
            "ocr_engine": ocr_metrics.engine.value,
            "ocr_score": ocr_metrics.ocr_score,
            "expected_text_matches": [m.model_dump(mode="json") for m in ocr_metrics.expected_matches],
            "forbidden_hits": [h.model_dump(mode="json") for h in ocr_metrics.forbidden_hits],
            "hallucinated_overlay_hits": [
                h.model_dump(mode="json") for h in ocr_metrics.hallucinated_overlay_hits
            ],
            "max_delta_e_00": color_metrics.max_delta_e_00,
            "max_aspect_error_pct": geom_metrics.max_aspect_error_pct,
            "silhouette_iou": geom_metrics.silhouette_iou,
            "min_adjacent_ssim": temp_metrics.min_adjacent_ssim,
            "flicker_spikes_sec": list(temp_metrics.flicker_spikes_sec),
            "deterministic_defect_categories": [d.category.value for d in det_defects],
        }

        is_agent_native = bool(frames) and bool(
            agent_native_vlm
            or getattr(vlm_provider, "provider_name", None) == VlmProviderName.AGENT_NATIVE
        )

        agent_prompt_path: Path | None = None
        det_report_path: Path | None = None
        if is_agent_native:
            det_report_path = out_dir / "deterministic_report.json"
            agent_prompt_path = write_agent_vlm_prompt_bundle(
                out_dir,
                bible=bible,
                shot=shot,
                artifact_type=artifact_type,
                artifact_path=artifact_path,
                sampled_frames=frames,
                contact_sheet_path=contact_sheet_path,
                deterministic_report_path=det_report_path,
                deterministic_summary=det_summary,
            )
            vlm_parsed = None
            vlm_summary = VlmAuditSummary(
                provider=VlmProviderName.AGENT_NATIVE,
                model="host-agent-native-gemini",
                rubric_version=RUBRIC_VERSION,
                frames_inspected=0,
                summary=(
                    "NEEDS_AGENT_VLM_REVIEW: deterministic Layer A+B metrology complete. "
                    "Inspect canonical_sheet.png + candidate video/contact_sheet.jpg natively "
                    "and run `consistency-harness apply-verdict`."
                ),
                raw_response_path=str(agent_prompt_path),
            )
            vlm_cost_cny = 0.0
            vlm_dim_scores: dict[str, float] = {}
        else:
            vlm_parsed = run_vlm_audit(
                bible=bible,
                sampled_frames=frames,
                shot=shot,
                shot_id=shot_id,
                candidate_id=candidate_id,
                artifact_type=artifact_type,
                artifact_path=artifact_path,
                contact_sheet_path=contact_sheet_path,
                deterministic_summary=det_summary,
                vlm_provider=vlm_provider if frames else None,
                raw_output_dir=out_dir,
            )
            vlm_summary = vlm_parsed.summary
            vlm_cost_cny = vlm_parsed.cost_cny
            vlm_dim_scores = vlm_parsed.dimension_scores

        # 4. Deterministic-First Reconciliation (deterministic failures NEVER overwritten by VLM)
        merged_scores, merged_defects = reconcile_deterministic_and_vlm(
            det_scores, det_defects, vlm_parsed
        )
        final_defects = _assign_defect_ids(merged_defects)

        # 5. Layer D 99% Weighted Scoring + Hard-Fail Veto Cap
        dim_notes = {
            "brand_logo_text": (
                f"OCR ({ocr_metrics.engine.value}): score={ocr_metrics.ocr_score:.1f}, "
                f"forbidden={len(ocr_metrics.forbidden_hits)}, overlays={len(ocr_metrics.hallucinated_overlay_hits)}"
            ),
            "geometry_silhouette": (
                f"Max aspect err={geom_metrics.max_aspect_error_pct:.2f}%, "
                f"silhouette IoU={geom_metrics.silhouette_iou if geom_metrics.silhouette_iou is not None else 'n/a'}"
            ),
            "color_material": (
                f"CIEDE2000 max={color_metrics.max_delta_e_00:.2f}, mean={color_metrics.mean_delta_e_00:.2f}"
            ),
            "detail_zone_ownership": (
                f"Zone/overlay integrity + VLM audit ({vlm_summary.provider.value})"
            ),
            "temporal_stability": (
                "Single keyframe (no temporal drift)"
                if artifact_type == ArtifactType.KEYFRAME
                else f"Mean SSIM={temp_metrics.mean_adjacent_ssim}, "
                f"min SSIM={temp_metrics.min_adjacent_ssim}, spikes={len(temp_metrics.flicker_spikes_sec)}"
            ),
        }

        score_comp = compute_consistency_score(
            merged_scores,
            final_defects,
            dimension_notes=dim_notes,
            target_score=target_score,
            has_frames=bool(frames),
            spec_passed=tech_spec.spec_passed,
        )

        effective_passed = False if is_agent_native else score_comp.passed
        effective_decision = (
            AuditDecision.NEEDS_AGENT_VLM_REVIEW if is_agent_native else score_comp.decision
        )

        # 6. Link defect_ids onto SampledFrameRecord entries
        defects_by_frame: dict[int, list[str]] = {}
        for d in final_defects:
            defects_by_frame.setdefault(d.frame_index, []).append(d.defect_id)

        sampled_records: list[SampledFrameRecord] = []
        for idx, frame in enumerate(frames):
            sampled_records.append(
                SampledFrameRecord(
                    frame_index=frame.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                    file_path=str(frame.file_path),
                    contact_sheet_cell=frame.contact_sheet_cell,
                    ocr_texts=per_frame_ocr_texts[idx] if idx < len(per_frame_ocr_texts) else [],
                    delta_e_00=per_frame_de[idx] if idx < len(per_frame_de) else None,
                    ssim_from_prev=per_frame_ssim[idx] if idx < len(per_frame_ssim) else None,
                    defect_ids=defects_by_frame.get(frame.frame_index, []),
                )
            )

        elapsed_ms = max(0, int(round((time.perf_counter() - start_time) * 1000.0)))
        audit_id = _make_audit_id(candidate_id, artifact_path)

        extra_meta: dict[str, Any] = {
            "artifact_sha256": compute_file_sha256(artifact_path) if artifact_path.is_file() else None,
            "manifest_sha256": bible.canonical_pack.manifest_sha256,
            "master_lock_sha256": bible.metadata.get("master_lock_sha256"),
            "uncertain_mask_frames": [
                f.frame_index for f, (_, _, w, h) in zip(frames, geom_res.per_frame_bboxes)
                if w >= 0.94 and h >= 0.94
            ] if frames else [],
            "deterministic_scores": det_scores,
            "vlm_dimension_scores": vlm_dim_scores,
            "frame_count": len(frames),
            "review_status": "NEEDS_AGENT_VLM_REVIEW" if is_agent_native else "FINALIZED",
        }
        if agent_prompt_path is not None:
            extra_meta["agent_vlm_prompt_path"] = str(agent_prompt_path)
        if det_report_path is not None:
            extra_meta["deterministic_report_path"] = str(det_report_path)

        report = AuditReport(
            audit_id=audit_id,
            run_id=_normalize_run_id(run_id),
            product_id=bible.product_id,
            shot_id=shot_id,
            candidate_id=candidate_id,
            artifact_type=artifact_type,
            artifact_path=str(artifact_path),
            contact_sheet_path=str(contact_sheet_path) if contact_sheet_path else None,
            audited_at=utc_now(),
            target_score=target_score,
            passed=effective_passed,
            decision=effective_decision,
            composite_score=score_comp.composite_score,
            raw_weighted_score=score_comp.raw_weighted_score,
            hard_fail_triggered=score_comp.hard_fail_triggered,
            hard_fail_reasons=score_comp.hard_fail_reasons,
            dimension_scores=score_comp.dimension_scores,
            deterministic_metrics=DeterministicMetrics(
                tech_spec=tech_spec,
                ocr_results=ocr_metrics,
                color_metrics=color_metrics,
                geometry_metrics=geom_metrics,
                temporal_metrics=temp_metrics,
            ),
            vlm_audit=vlm_summary,
            sampled_frames=sampled_records,
            defects=final_defects,
            defect_counts=score_comp.defect_counts,
            audit_cost_cny=vlm_cost_cny,
            duration_ms=elapsed_ms,
            metadata=extra_meta,
        )

        # Always validate against schemas/audit_report.schema.json before returning!
        validate_model(report, schema_name="audit_report")

        if is_agent_native and det_report_path is not None:
            dump_validated_json(report, det_report_path, schema_name="audit_report")

        if self.save_report_json:
            dump_validated_json(report, out_dir / "audit_report.json", schema_name="audit_report")

        return report


def apply_vlm_verdict(
    report: AuditReport | Path | str,
    verdict: dict[str, Any] | str | Path,
    *,
    out_path: Path | str | None = None,
    bible: ProductBible | None = None,
) -> AuditReport:
    """Merge an agent-native or external VLM verdict into a deterministic `AuditReport`.

    Strictly enforces non-overridable deterministic hard-fail vetoes:
    - Any deterministic defect or failing deterministic dimension score is preserved.
    - Optimistic VLM scores can NEVER raise a lower deterministic score or clear a hard fail.
    - Any critical defect (deterministic OR VLM) caps `composite_score <= 85.0` and triggers
      `hard_fail_triggered = True` (`FAIL_HARD_GATE`).
    """
    if isinstance(report, AuditReport):
        base_report = report
    else:
        raw_rep = validate_json_file("audit_report", Path(report))
        base_report = AuditReport.model_validate(raw_rep)

    verdict_path_str: str | None = None
    if isinstance(verdict, Path):
        verdict_path_str = str(verdict.resolve())
        raw_verdict: Any = verdict.read_text(encoding="utf-8")
    elif isinstance(verdict, str) and len(verdict) < 240 and Path(verdict).is_file():
        verdict_path_str = str(Path(verdict).resolve())
        raw_verdict = Path(verdict).read_text(encoding="utf-8")
    else:
        raw_verdict = verdict

    if base_report.decision != AuditDecision.NEEDS_AGENT_VLM_REVIEW:
        raise ValueError("Verdicts require the original pending deterministic report.")
    payload = json.loads(raw_verdict) if isinstance(raw_verdict, str) else raw_verdict
    if not isinstance(payload, dict) or payload.get("audit_id") != base_report.audit_id:
        raise ValueError("Verdict must identify the exact audit_id.")
    digest = base_report.metadata.get("artifact_sha256")
    if not digest or compute_file_sha256(base_report.artifact_path) != digest:
        raise ValueError("Candidate changed after sampling. Inspect the current bytes again.")
    if bible and bible.canonical_pack.manifest_sha256 != base_report.metadata.get("manifest_sha256"):
        raise ValueError("Verdict and product references do not match.")
    expected = [fr.frame_index for fr in base_report.sampled_frames]
    reviewed = payload.get("reviewed_frame_indices")
    if (not expected or type(payload.get("frames_inspected")) is not int
            or payload["frames_inspected"] != len(expected) or reviewed != expected
            or any(type(i) is not int for i in reviewed)):
        raise ValueError("Review every sampled frame in order, including the first and last.")
    scores = payload.get("dimension_scores") or payload.get("dimension_overrides")
    defects = payload.get("defects")
    if (not isinstance(payload.get("summary"), str) or not payload["summary"].strip()
            or not isinstance(defects, list) or not isinstance(scores, dict) or not scores
            or not set(scores).issubset(DIMENSION_WEIGHTS)
            or (not defects and set(scores) != set(DIMENSION_WEIGHTS))
            or any(type(v) not in (int, float) or not 0 <= v <= 100 for v in scores.values())):
        raise ValueError("Provide summary, valid scores for all clean dimensions and a defects array.")
    if any(not isinstance(d, dict) or d.get("category") not in {c.value for c in DefectCategory}
           or d.get("severity") not in {s.value for s in Severity} for d in defects):
        raise ValueError("Malformed defect. Supply a known category and severity.")

    sampled_frames = [
        SampledFrame(
            frame_index=rec.frame_index,
            timestamp_sec=rec.timestamp_sec,
            file_path=Path(rec.file_path),
            reason="sampled",
            width=base_report.deterministic_metrics.tech_spec.width,
            height=base_report.deterministic_metrics.tech_spec.height,
            contact_sheet_cell=rec.contact_sheet_cell,
        )
        for rec in base_report.sampled_frames
    ]

    vlm_parsed = parse_vlm_response(
        raw_verdict,
        sampled_frames=sampled_frames,
        bible=bible,
        default_provider=VlmProviderName.AGENT_NATIVE,
        default_model="host-agent-native-gemini",
        raw_response_path=verdict_path_str,
    )

    if len(vlm_parsed.defects) != len(defects):
        raise ValueError("Unrecognized defect evidence.")
    # Preserve deterministic scores & deterministic defects strictly
    stored_det_scores = base_report.metadata.get("deterministic_scores")
    if isinstance(stored_det_scores, dict) and stored_det_scores:
        det_scores = {str(k): float(v) for k, v in stored_det_scores.items()}
    else:
        ds = base_report.dimension_scores
        det_scores = {
            "brand_logo_text": ds.brand_logo_text.score,
            "geometry_silhouette": ds.geometry_silhouette.score,
            "color_material": ds.color_material.score,
            "detail_zone_ownership": ds.detail_zone_ownership.score,
            "temporal_stability": ds.temporal_stability.score,
        }

    det_defects = [
        d for d in base_report.defects if d.source != DefectSource.VLM
    ]

    merged_scores, merged_defects = reconcile_deterministic_and_vlm(
        det_scores,
        det_defects,
        vlm_parsed,
    )
    final_defects = _assign_defect_ids(merged_defects)

    dim_notes = {
        "brand_logo_text": base_report.dimension_scores.brand_logo_text.notes,
        "geometry_silhouette": base_report.dimension_scores.geometry_silhouette.notes,
        "color_material": base_report.dimension_scores.color_material.notes,
        "detail_zone_ownership": (
            f"Zone/overlay integrity + VLM audit ({vlm_parsed.summary.provider.value})"
        ),
        "temporal_stability": base_report.dimension_scores.temporal_stability.notes,
    }

    score_comp = compute_consistency_score(
        merged_scores,
        final_defects,
        dimension_notes=dim_notes,
        target_score=base_report.target_score,
        has_frames=bool(base_report.sampled_frames),
        spec_passed=base_report.deterministic_metrics.tech_spec.spec_passed,
    )

    defects_by_frame: dict[int, list[str]] = {}
    for d in final_defects:
        defects_by_frame.setdefault(d.frame_index, []).append(d.defect_id)

    updated_frames = [
        fr.model_copy(update={"defect_ids": defects_by_frame.get(fr.frame_index, [])})
        for fr in base_report.sampled_frames
    ]

    updated_meta = dict(base_report.metadata)
    updated_meta["deterministic_scores"] = det_scores
    updated_meta["vlm_dimension_scores"] = vlm_parsed.dimension_scores
    updated_meta["review_status"] = "FINALIZED"
    updated_meta["reviewed_frame_indices"] = reviewed
    updated_meta["review_evidence"] = {
        "audit_id": base_report.audit_id, "summary": payload["summary"],
        "reviewed_frame_indices": reviewed, "frames_inspected": len(reviewed),
        "dimension_scores": scores, "defects": defects,
    }
    updated_meta["verdict_applied_at"] = utc_now().isoformat()
    if verdict_path_str:
        updated_meta["verdict_source_path"] = verdict_path_str

    merged_report = base_report.model_copy(
        update={
            "audited_at": utc_now(),
            "passed": score_comp.passed,
            "decision": score_comp.decision,
            "composite_score": score_comp.composite_score,
            "raw_weighted_score": score_comp.raw_weighted_score,
            "hard_fail_triggered": score_comp.hard_fail_triggered,
            "hard_fail_reasons": score_comp.hard_fail_reasons,
            "dimension_scores": score_comp.dimension_scores,
            "vlm_audit": vlm_parsed.summary,
            "sampled_frames": updated_frames,
            "defects": final_defects,
            "defect_counts": score_comp.defect_counts,
            "audit_cost_cny": round(float(base_report.audit_cost_cny) + float(vlm_parsed.cost_cny), 6),
            "metadata": updated_meta,
        }
    )

    validate_model(merged_report, schema_name="audit_report")
    if out_path is not None:
        dump_validated_json(merged_report, out_path, schema_name="audit_report")
    return merged_report


__all__ = [
    "DIMENSION_WEIGHTS",
    "HARD_FAIL_SCORE_CAP",
    "MAJOR_DEFECT_SCORE_CAP",
    "ScoreComputation",
    "compute_consistency_score",
    "ConsistencyInspector",
    "apply_vlm_verdict",
]
