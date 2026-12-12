"""Layer B (OCR): Deterministic macOS Vision OCR (primary) + Tesseract fallback (¥0).

Verifies:
- Active `must_preserve_text[]` exact & fuzzy normalized Levenshtein similarity ->
  `LOGO_GARBLE` / `BRAND_TEXT_CORRUPTION` (`critical`, hard-fail)
- `forbidden_text[]` watermark/competitor scanning -> `FORBIDDEN_TEXT` (`critical`, hard-fail)
- Unexpected overlay / AI-generated captions in top/bottom bands or outside product ROI ->
  `HALLUCINATED_OVERLAY_TEXT` (`critical`, hard-fail)
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from PIL import Image

from consistency_harness.inspector.frame_sampler import SampledFrame
from consistency_harness.models import (
    Defect,
    DefectCategory,
    DefectSource,
    OcrEngine,
    OcrExpectedMatch,
    OcrHit,
    OcrMetrics,
    ProductBible,
    RepairLevel,
    Severity,
    ShotSpec,
    TextInvariant,
    TextZone,
    ViewRole,
)

# Batch Swift Vision OCR script returning top-left normalized [x1, y1, x2, y2] boxes
_SWIFT_VISION_BATCH_SCRIPT = r"""
import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: vision_ocr_batch.swift <img1> [img2 ...]\n", stderr)
    exit(2)
}

var output: [String: [[String: Any]]] = [:]

for imagePath in CommandLine.arguments.dropFirst() {
    var items: [[String: Any]] = []
    guard let nsImage = NSImage(contentsOfFile: imagePath),
          let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        output[imagePath] = items
        continue
    }

    let request = VNRecognizeTextRequest { req, err in
        if let err = err {
            fputs("Vision error on \(imagePath): \(err)\n", stderr)
            return
        }
        guard let observations = req.results as? [VNRecognizedTextObservation] else { return }
        for obs in observations {
            if let candidate = obs.topCandidates(1).first {
                let box = obs.boundingBox
                let x1 = max(0.0, min(1.0, Double(box.origin.x)))
                let y1 = max(0.0, min(1.0, Double(1.0 - box.origin.y - box.size.height)))
                let x2 = max(x1, min(1.0, Double(box.origin.x + box.size.width)))
                let y2 = max(y1, min(1.0, Double(1.0 - box.origin.y)))
                items.append([
                    "text": candidate.string,
                    "confidence": Double(candidate.confidence),
                    "bbox_xyxy": [x1, y1, x2, y2]
                ])
            }
        }
    }
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    request.recognitionLanguages = ["en-US", "zh-Hans", "zh-Hant"]

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
    } catch {
        fputs("OCR exception on \(imagePath): \(error)\n", stderr)
    }
    output[imagePath] = items
}

do {
    let data = try JSONSerialization.data(withJSONObject: output, options: [])
    if let jsonStr = String(data: data, encoding: .utf8) {
        print(jsonStr)
    }
} catch {
    fputs("JSON serialization error: \(error)\n", stderr)
    exit(1)
}
"""


@dataclass(frozen=True)
class OcrDetection:
    """Single OCR text detection with normalized `[x1, y1, x2, y2]` bounding box."""

    text: str
    confidence: float
    bbox_norm: tuple[float, float, float, float] | None = None  # [x1, y1, x2, y2]

    def to_xywh(self) -> tuple[float, float, float, float] | None:
        """Convert `[x1, y1, x2, y2]` to `[x, y, width, height]` for AuditReport Defect.bbox_norm."""
        if self.bbox_norm is None:
            return None
        x1, y1, x2, y2 = self.bbox_norm
        x1c = max(0.0, min(1.0, float(x1)))
        y1c = max(0.0, min(1.0, float(y1)))
        w = max(0.0, min(1.0 - x1c, float(x2) - x1c))
        h = max(0.0, min(1.0 - y1c, float(y2) - y1c))
        return (round(x1c, 4), round(y1c, 4), round(w, 4), round(h, 4))


# ---------------------------------------------------------------------------
# String Similarity & Levenshtein Utilities
# ---------------------------------------------------------------------------


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.strip().split())


def levenshtein_distance(a: str, b: str) -> int:
    """Exact Wagner-Fischer Levenshtein edit distance."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la

    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def levenshtein_similarity(
    expected: str,
    observed: str,
    *,
    case_sensitive: bool = True,
) -> float:
    """Normalized Levenshtein similarity in `[0.0, 1.0]`."""
    a = _normalize_whitespace(expected)
    b = _normalize_whitespace(observed)
    if not case_sensitive:
        a = a.lower()
        b = b.lower()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    dist = levenshtein_distance(a, b)
    return max(0.0, 1.0 - (dist / max(len(a), len(b))))


# ---------------------------------------------------------------------------
# macOS Vision OCR (Primary) + Tesseract (Fallback)
# ---------------------------------------------------------------------------


def _ensure_swift_batch_script() -> Path:
    script_path = Path(tempfile.gettempdir()) / "consistency_harness_vision_ocr_batch_v2.swift"
    if not script_path.is_file() or script_path.read_text(encoding="utf-8") != _SWIFT_VISION_BATCH_SCRIPT:
        script_path.write_text(_SWIFT_VISION_BATCH_SCRIPT, encoding="utf-8")
    return script_path


def _parse_xyxy(raw_bbox: object) -> tuple[float, float, float, float] | None:
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        return None
    try:
        x1 = max(0.0, min(1.0, float(raw_bbox[0])))
        y1 = max(0.0, min(1.0, float(raw_bbox[1])))
        x2 = max(x1, min(1.0, float(raw_bbox[2])))
        y2 = max(y1, min(1.0, float(raw_bbox[3])))
        return (round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4))
    except (TypeError, ValueError):
        return None


def _run_macos_vision_batch(
    paths: list[Path],
    *,
    timeout_sec: float = 45.0,
) -> dict[str, list[OcrDetection]] | None:
    swift_bin = shutil.which("swift")
    if not swift_bin or not paths:
        return None

    script = _ensure_swift_batch_script()
    cmd = [swift_bin, str(script), *(str(p) for p in paths)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    try:
        raw_map = json.loads(proc.stdout.strip())
    except ValueError:
        return None
    if not isinstance(raw_map, dict):
        return None

    parsed: dict[str, list[OcrDetection]] = {}
    for p in paths:
        key = str(p)
        raw_items = raw_map.get(key) or []
        dets: list[OcrDetection] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            text = _normalize_whitespace(str(item.get("text", "")))
            if not text:
                continue
            try:
                conf = max(0.0, min(1.0, float(item.get("confidence", 0.0))))
            except (TypeError, ValueError):
                conf = 0.0
            bbox = _parse_xyxy(item.get("bbox_xyxy"))
            dets.append(OcrDetection(text=text, confidence=round(conf, 4), bbox_norm=bbox))
        parsed[key] = dets
    return parsed


def _run_tesseract_single(
    path: Path,
    *,
    timeout_sec: float = 20.0,
) -> list[OcrDetection] | None:
    tess_bin = shutil.which("tesseract")
    if not tess_bin or not path.is_file():
        return None

    with Image.open(path) as img:
        img_w, img_h = img.size

    try:
        proc = subprocess.run(
            [tess_bin, str(path), "stdout", "--psm", "6", "tsv"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0:
        return None

    # Group TSV word entries by (block, paragraph, line) into line detections
    lines_map: dict[tuple[str, str, str], list[tuple[str, float, int, int, int, int]]] = {}
    for row_idx, line in enumerate(proc.stdout.splitlines()):
        if row_idx == 0:
            continue
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text:
            continue
        try:
            conf_raw = float(cols[10])
            if conf_raw < 0:
                continue
            left = int(cols[6])
            top = int(cols[7])
            width = int(cols[8])
            height = int(cols[9])
        except ValueError:
            continue
        key = (cols[2], cols[3], cols[4])
        lines_map.setdefault(key, []).append((text, conf_raw / 100.0, left, top, left + width, top + height))

    detections: list[OcrDetection] = []
    for entries in lines_map.values():
        joined = _normalize_whitespace(" ".join(e[0] for e in entries))
        if not joined:
            continue
        avg_conf = sum(e[1] for e in entries) / len(entries)
        x1 = max(0.0, min(1.0, min(e[2] for e in entries) / max(img_w, 1)))
        y1 = max(0.0, min(1.0, min(e[3] for e in entries) / max(img_h, 1)))
        x2 = max(x1, min(1.0, max(e[4] for e in entries) / max(img_w, 1)))
        y2 = max(y1, min(1.0, max(e[5] for e in entries) / max(img_h, 1)))
        detections.append(
            OcrDetection(
                text=joined,
                confidence=round(max(0.0, min(1.0, avg_conf)), 4),
                bbox_norm=(round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)),
            )
        )
    return detections


def run_ocr_batch(
    image_paths: Sequence[Path | str],
    *,
    prefer_engine: str | None = None,
    timeout_sec: float = 45.0,
) -> tuple[OcrEngine, dict[str, list[OcrDetection]]]:
    """Run deterministic local OCR across a batch of image paths."""
    resolved = [Path(p).resolve() for p in image_paths if Path(p).is_file()]
    if not resolved or prefer_engine == "none":
        return (OcrEngine.NONE, {str(Path(p).resolve()): [] for p in image_paths})

    if prefer_engine == "tesseract":
        engines = ["tesseract", "macos_vision"]
    else:
        engines = ["macos_vision", "tesseract"]

    for eng in engines:
        if eng == "macos_vision":
            vision_res = _run_macos_vision_batch(resolved, timeout_sec=timeout_sec)
            if vision_res is not None:
                return (OcrEngine.MACOS_VISION, vision_res)
        elif eng == "tesseract" and shutil.which("tesseract"):
            tess_map: dict[str, list[OcrDetection]] = {}
            ok_any = False
            for p in resolved:
                dets = _run_tesseract_single(p, timeout_sec=min(timeout_sec, 20.0))
                if dets is not None:
                    ok_any = True
                    tess_map[str(p)] = dets
                else:
                    tess_map[str(p)] = []
            if ok_any:
                return (OcrEngine.TESSERACT, tess_map)

    return (OcrEngine.NONE, {str(p): [] for p in resolved})


def run_ocr(
    image_path: Path | str,
    *,
    prefer_engine: str | None = None,
    timeout_sec: float = 20.0,
) -> tuple[OcrEngine, list[OcrDetection]]:
    """Run deterministic local OCR on a single image."""
    p = Path(image_path).resolve()
    engine, mapping = run_ocr_batch([p], prefer_engine=prefer_engine, timeout_sec=timeout_sec)
    return (engine, mapping.get(str(p), []))


# ---------------------------------------------------------------------------
# OCR Verification Gates: Expected Text, Forbidden Text, Hallucinated Overlays
# ---------------------------------------------------------------------------


def _best_match_for_expected(
    expected_inv: TextInvariant,
    detections: Sequence[OcrDetection],
) -> tuple[float, str, OcrDetection | None]:
    """Find best exact/fuzzy match for an expected text invariant across frame detections."""
    if not detections:
        return (0.0, "", None)

    expected = _normalize_whitespace(expected_inv.exact_text)
    exp_words = expected.split()
    n_words = max(1, len(exp_words))

    best_sim = -1.0
    best_obs = ""
    best_det: OcrDetection | None = None

    for det in detections:
        # 1. Full detection line match
        sim = levenshtein_similarity(expected, det.text, case_sensitive=expected_inv.case_sensitive)
        if sim > best_sim:
            best_sim = sim
            best_obs = det.text
            best_det = det

        # 2. Sliding n-gram window inside a multi-word detection line
        det_words = det.text.split()
        if len(det_words) > n_words:
            for start in range(len(det_words) - n_words + 1):
                chunk = " ".join(det_words[start : start + n_words])
                sub_sim = levenshtein_similarity(
                    expected, chunk, case_sensitive=expected_inv.case_sensitive
                )
                if sub_sim > best_sim:
                    best_sim = sub_sim
                    best_obs = chunk
                    best_det = det

    # 3. Adjacent merged lines (handles multi-word expected strings split across two lines)
    if n_words >= 2 and len(detections) >= 2:
        for i in range(len(detections) - 1):
            merged = f"{detections[i].text} {detections[i + 1].text}"
            m_sim = levenshtein_similarity(
                expected, merged, case_sensitive=expected_inv.case_sensitive
            )
            if m_sim > best_sim:
                best_sim = m_sim
                best_obs = merged
                best_det = detections[i]

    return (max(0.0, best_sim), best_obs, best_det)


def _match_forbidden_term(text: str, forbidden_terms: Sequence[str]) -> str | None:
    """Return the matched forbidden term if `text` contains/closely matches one, else None."""
    norm_text = _normalize_whitespace(text)
    if not norm_text:
        return None
    lower_text = norm_text.lower()
    tokens = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", norm_text)

    for term in forbidden_terms:
        clean_term = _normalize_whitespace(term)
        if not clean_term:
            continue
        lower_term = clean_term.lower()
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", clean_term))

        if has_cjk:
            if lower_term in lower_text:
                return clean_term
        else:
            # Word-boundary regex prevents false hits like "Veo" inside "Loveable"
            pattern = r"(?<![A-Za-z0-9])" + re.escape(lower_term) + r"(?![A-Za-z0-9])"
            if re.search(pattern, lower_text):
                return clean_term

            # Fuzzy token check for longer single-word watermarks (e.g. "WATERM4RK")
            if " " not in lower_term and len(lower_term) >= 5:
                for tok in tokens:
                    if levenshtein_similarity(lower_term, tok.lower(), case_sensitive=False) >= 0.88:
                        return clean_term
    return None


def _bbox_overlap_ratio(
    box_xyxy: tuple[float, float, float, float],
    product_xywh: tuple[float, float, float, float],
) -> float:
    """Fraction of `box_xyxy` area overlapping `product_xywh`."""
    x1, y1, x2, y2 = box_xyxy
    px, py, pw, ph = product_xywh
    px2, py2 = px + pw, py + ph
    box_area = max((x2 - x1) * (y2 - y1), 1e-9)
    ix1, iy1 = max(x1, px), max(y1, py)
    ix2, iy2 = min(x2, px2), min(y2, py2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / box_area


def _is_expected_product_text(text: str, all_bible_texts: Sequence[TextInvariant]) -> bool:
    """Return True if `text` corresponds to any known Bible text invariant (or close garble of it)."""
    norm = _normalize_whitespace(text)
    if not norm:
        return True
    norm_lower = norm.lower()
    for inv in all_bible_texts:
        exp = _normalize_whitespace(inv.exact_text)
        exp_lower = exp.lower()
        if not exp_lower:
            continue
        if norm_lower in exp_lower or exp_lower in norm_lower:
            return True
        if levenshtein_similarity(exp_lower, norm_lower, case_sensitive=False) >= 0.65:
            return True
        # Also check individual words in multi-word expected text
        for word in exp_lower.split():
            if len(word) >= 3 and levenshtein_similarity(word, norm_lower, case_sensitive=False) >= 0.72:
                return True
    return False


def _select_active_text_invariants(
    bible: ProductBible,
    shot: ShotSpec | None,
) -> list[TextInvariant]:
    all_texts = list(bible.invariants.must_preserve_text)
    if not all_texts:
        return []
    if shot is not None and shot.audit_overrides.active_text_ids:
        active_set = set(shot.audit_overrides.active_text_ids)
        selected = [t for t in all_texts if t.text_id in active_set]
        if selected:
            return selected

    if shot and not set(shot.required_views).intersection(
        {ViewRole.FRONT, ViewRole.LOGO_CLOSEUP, ViewRole.THREE_QUARTER}
    ):
        # Explicit back/side views can legitimately have no visible front text.
        return []
    front_zones = {
        TextZone.FRONT_TOP,
        TextZone.FRONT_CENTER,
        TextZone.FRONT_BOTTOM,
        TextZone.LABEL_ANY,
    }
    front_texts = [t for t in all_texts if t.zone in front_zones]
    return front_texts or [all_texts[0]]


@dataclass
class OcrCheckResult:
    metrics: OcrMetrics
    defects: list[Defect] = field(default_factory=list)
    per_frame_texts: list[list[str]] = field(default_factory=list)
    per_frame_detections: list[list[OcrDetection]] = field(default_factory=list)


def check_ocr_consistency(
    frames: Sequence[SampledFrame],
    bible: ProductBible,
    shot: ShotSpec | None = None,
    *,
    prefer_engine: str | None = None,
    per_frame_product_bboxes: Sequence[tuple[float, float, float, float]] | None = None,
) -> OcrCheckResult:
    """Run Layer B deterministic OCR verification across all sampled frames."""
    if not frames:
        return OcrCheckResult(
            metrics=OcrMetrics(
                engine=OcrEngine.NONE,
                frames_scanned=0,
                expected_matches=[],
                forbidden_hits=[],
                hallucinated_overlay_hits=[],
                ocr_score=100.0,
            ),
            defects=[],
            per_frame_texts=[],
            per_frame_detections=[],
        )

    paths = [f.file_path for f in frames]
    engine, det_map = run_ocr_batch(paths, prefer_engine=prefer_engine)

    per_frame_dets: list[list[OcrDetection]] = []
    per_frame_texts: list[list[str]] = []
    for f in frames:
        dets = det_map.get(str(f.file_path.resolve()), [])
        per_frame_dets.append(dets)
        per_frame_texts.append([d.text for d in dets])

    active_texts = _select_active_text_invariants(bible, shot)
    all_bible_texts = list(bible.invariants.must_preserve_text)
    forbidden_terms = list(bible.invariants.forbidden_text)
    hero_ref_id = bible.canonical_pack.logo_closeup_asset_id or bible.canonical_pack.hero_front_asset_id

    defects: list[Defect] = []
    expected_matches: list[OcrExpectedMatch] = []
    forbidden_hits: list[OcrHit] = []
    overlay_hits: list[OcrHit] = []

    # 1. Verify active must_preserve_text[] invariants
    for idx_inv, txt_inv in enumerate(active_texts):
        frame_sims: list[tuple[float, str, OcrDetection | None, SampledFrame]] = []
        for frame, dets in zip(frames, per_frame_dets):
            sim, obs, det = _best_match_for_expected(txt_inv, dets)
            frame_sims.append((sim, obs, det, frame))

        worst_sim, worst_obs, worst_det, worst_frame = min(frame_sims, key=lambda x: x[0])
        best_sim, best_obs, _, _ = max(frame_sims, key=lambda x: x[0])

        matched = worst_sim >= txt_inv.min_ocr_similarity
        # Report the worst similarity so a mid-clip garble cannot hide behind clean frames
        reported_sim = round(worst_sim, 4)
        reported_obs = best_obs if matched else (worst_obs or best_obs or "<missing>")

        expected_matches.append(
            OcrExpectedMatch(
                text_id=txt_inv.text_id,
                expected_text=txt_inv.exact_text,
                best_observed_text=reported_obs,
                similarity=reported_sim,
                matched=matched,
                worst_frame_index=worst_frame.frame_index,
            )
        )

        if not matched:
            is_brand_primary = (
                txt_inv.exact_text.strip().lower() == bible.brand_name.strip().lower()
                or idx_inv == 0
            )
            category = (
                DefectCategory.LOGO_GARBLE
                if is_brand_primary
                else DefectCategory.BRAND_TEXT_CORRUPTION
            )
            bbox_xywh = worst_det.to_xywh() if worst_det is not None else None
            obs_desc = (
                f"OCR observed '{worst_obs}' (similarity={worst_sim:.3f} < {txt_inv.min_ocr_similarity:.2f})"
                if worst_obs
                else f"Expected text '{txt_inv.exact_text}' missing or illegible on frame {worst_frame.frame_index}"
            )
            defects.append(
                Defect(
                    defect_id="def_ocr_expected_placeholder",
                    category=category,
                    severity=Severity.CRITICAL,
                    hard_fail=bool(txt_inv.is_hard_fail),
                    source=DefectSource.DETERMINISTIC_OCR,
                    timestamp_sec=worst_frame.timestamp_sec,
                    frame_index=worst_frame.frame_index,
                    bbox_norm=bbox_xywh,
                    evidence_frame_path=str(worst_frame.file_path),
                    reference_asset_id=hero_ref_id,
                    expected=f"Exact packaging text '{txt_inv.exact_text}' (similarity >= {txt_inv.min_ocr_similarity:.2f})",
                    observed=obs_desc,
                    root_cause_hypothesis=(
                        "Diffusion typography corruption, low logo resolution, or motion blur "
                        f"garbled '{txt_inv.exact_text}'."
                    ),
                    recommended_repair_level=RepairLevel.L2_KEYFRAME_REANCHOR,
                    confidence=0.98 if worst_obs else 0.92,
                )
            )

    # 2. Scan forbidden_text[] and hallucinated overlay captions per frame
    flagged_forbidden_terms: set[str] = set()
    flagged_overlay_texts: set[str] = set()

    for f_idx, (frame, dets) in enumerate(zip(frames, per_frame_dets)):
        prod_bbox = (
            per_frame_product_bboxes[f_idx]
            if (per_frame_product_bboxes is not None and f_idx < len(per_frame_product_bboxes))
            else None
        )
        for det in dets:
            matched_forb = _match_forbidden_term(det.text, forbidden_terms)
            if matched_forb is not None:
                forbidden_hits.append(
                    OcrHit(
                        text=det.text,
                        frame_index=frame.frame_index,
                        timestamp_sec=frame.timestamp_sec,
                    )
                )
                term_key = matched_forb.lower()
                if term_key not in flagged_forbidden_terms:
                    flagged_forbidden_terms.add(term_key)
                    defects.append(
                        Defect(
                            defect_id="def_ocr_forbidden_placeholder",
                            category=DefectCategory.FORBIDDEN_TEXT,
                            severity=Severity.CRITICAL,
                            hard_fail=True,
                            source=DefectSource.DETERMINISTIC_OCR,
                            timestamp_sec=frame.timestamp_sec,
                            frame_index=frame.frame_index,
                            bbox_norm=det.to_xywh(),
                            evidence_frame_path=str(frame.file_path),
                            reference_asset_id=None,
                            expected=f"Zero occurrences of forbidden text '{matched_forb}'",
                            observed=f"Detected forbidden text/watermark '{det.text}'",
                            root_cause_hypothesis=(
                                f"Provider watermark or forbidden text '{matched_forb}' leaked into frame."
                            ),
                            recommended_repair_level=RepairLevel.L1_PROMPT_PATCH,
                            confidence=max(0.85, det.confidence),
                        )
                    )
                continue

            # 3. Unexpected overlay / AI-generated captions in top/bottom bands or outside product ROI
            valid_chars = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]", det.text)
            if len(valid_chars) < 3 or det.confidence < 0.50:
                continue
            if _is_expected_product_text(det.text, all_bible_texts):
                continue

            in_caption_band = False
            outside_product = False
            if det.bbox_norm is not None:
                x1, y1, x2, y2 = det.bbox_norm
                y_center = 0.5 * (y1 + y2)
                in_caption_band = (
                    y_center < 0.16 or y_center > 0.84 or y2 < 0.18 or y1 > 0.82
                )
                if prod_bbox is not None:
                    outside_product = _bbox_overlap_ratio(det.bbox_norm, prod_bbox) < 0.25

            if in_caption_band or outside_product:
                overlay_hits.append(
                    OcrHit(
                        text=det.text,
                        frame_index=frame.frame_index,
                        timestamp_sec=frame.timestamp_sec,
                    )
                )
                ov_key = det.text.lower()
                if ov_key not in flagged_overlay_texts:
                    flagged_overlay_texts.add(ov_key)
                    location_note = "top/bottom overlay band" if in_caption_band else "outside product ROI"
                    defects.append(
                        Defect(
                            defect_id="def_ocr_overlay_placeholder",
                            category=DefectCategory.HALLUCINATED_OVERLAY_TEXT,
                            severity=Severity.CRITICAL,
                            hard_fail=True,
                            source=DefectSource.DETERMINISTIC_OCR,
                            timestamp_sec=frame.timestamp_sec,
                            frame_index=frame.frame_index,
                            bbox_norm=det.to_xywh(),
                            evidence_frame_path=str(frame.file_path),
                            reference_asset_id=None,
                            expected="No AI-generated captions, subtitles, or unexpected overlay text",
                            observed=f"Unexpected overlay text '{det.text}' detected in {location_note}",
                            root_cause_hypothesis=(
                                "AI generator hallucinated subtitle/caption overlay text absent from "
                                "product_bible.must_preserve_text."
                            ),
                            recommended_repair_level=RepairLevel.L1_PROMPT_PATCH,
                            confidence=max(0.82, det.confidence),
                        )
                    )

    # Compute 0..100 deterministic OCR score
    if expected_matches:
        min_sim = min(m.similarity for m in expected_matches)
        avg_sim = sum(m.similarity for m in expected_matches) / len(expected_matches)
        all_matched = all(m.matched for m in expected_matches)
        if all_matched:
            ocr_score = 99.0 + 1.0 * min(1.0, max(0.0, (avg_sim - 0.95) / 0.05))
        else:
            ocr_score = min(75.0, (0.6 * min_sim + 0.4 * avg_sim) * 85.0)
    else:
        ocr_score = 100.0

    if forbidden_hits:
        ocr_score = min(ocr_score, 35.0)
    if overlay_hits:
        ocr_score = min(ocr_score, 40.0)

    metrics = OcrMetrics(
        engine=engine,
        frames_scanned=len(frames),
        expected_matches=expected_matches,
        forbidden_hits=forbidden_hits,
        hallucinated_overlay_hits=overlay_hits,
        ocr_score=round(max(0.0, min(100.0, ocr_score)), 3),
    )

    return OcrCheckResult(
        metrics=metrics,
        defects=defects,
        per_frame_texts=per_frame_texts,
        per_frame_detections=per_frame_dets,
    )


__all__ = [
    "OcrDetection",
    "levenshtein_distance",
    "levenshtein_similarity",
    "run_ocr",
    "run_ocr_batch",
    "OcrCheckResult",
    "check_ocr_consistency",
]
