"""Stage 1: Deterministic Product Bible extraction (¥0) + Gate G1 enforcement.

Extracts:
- View classification & SHA-256 asset digests
- Foreground CIELAB (D65) color palette in pure numpy/PIL
- Foreground silhouette bounding-box aspect ratios per view
- Local OCR (`macos_vision` via `/usr/bin/swift` primary, `tesseract` fallback)
- Canonical multi-view sheet (`canonical_sheet.png`) + alpha cutout (`alpha_cutout.png`)
- Gate `G1_BIBLE_LOCK` validation & JSON Schema check
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from consistency_harness.bible.reference_pack import (
    build_alpha_cutout,
    build_canonical_sheet,
    classify_view_role,
    compute_foreground_bbox,
    compute_manifest_sha256,
    discover_image_files,
    extract_foreground_mask,
    inspect_image_asset,
    make_asset_id,
)
from consistency_harness.models import (
    AspectRatio,
    CanonicalAspectRatios,
    CanonicalPack,
    ColorInvariant,
    GateG1Status,
    GeometryInvariant,
    MaterialFinish,
    OcrEngine,
    PhysicalDimensionsMm,
    ProductAsset,
    ProductBible,
    ProductInvariants,
    Rigidity,
    StructuralFeature,
    TargetPlatform,
    TextInvariant,
    TextZone,
    UserRequirements,
    ViewRole,
    ZoneOwnership,
    utc_now,
)
from consistency_harness.schema_utils import dump_validated_json, validate_model

DEFAULT_FORBIDDEN_TEXT: tuple[str, ...] = (
    "Veo",
    "Sora",
    "AI Generated",
    "Runway",
    "Kling",
    "WATERMARK",
)

DEFAULT_PROHIBITED_DRIFTS: tuple[str, ...] = (
    "Brand logo typography must never garble, misspell, mirror, or morph.",
    "Product silhouette aspect ratio must remain rigid without stretching or squashing.",
    "Primary body and trim colors must stay within CIELAB Delta-E tolerance.",
    "Back-only elements must never bleed onto the front view, nor front elements onto the back.",
    "No AI-generated subtitles, captions, badges, or watermarks in video frames.",
)

_SWIFT_VISION_OCR_SCRIPT = r"""
import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: ocr.swift <image_path>\n", stderr)
    exit(2)
}

let imagePath = CommandLine.arguments[1]
guard let nsImage = NSImage(contentsOfFile: imagePath),
      let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("Failed to load image: \(imagePath)\n", stderr)
    exit(1)
}

var results: [[String: Any]] = []
let request = VNRecognizeTextRequest { req, err in
    if let err = err {
        fputs("Vision error: \(err)\n", stderr)
        return
    }
    guard let observations = req.results as? [VNRecognizedTextObservation] else { return }
    for obs in observations {
        if let candidate = obs.topCandidates(1).first {
            let box = obs.boundingBox
            results.append([
                "text": candidate.string,
                "confidence": Double(candidate.confidence),
                "bbox": [
                    Double(box.origin.x),
                    Double(1.0 - box.origin.y - box.size.height),
                    Double(box.size.width),
                    Double(box.size.height)
                ]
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
    let data = try JSONSerialization.data(withJSONObject: results, options: [])
    if let jsonStr = String(data: data, encoding: .utf8) {
        print(jsonStr)
    }
} catch {
    fputs("OCR exception: \(error)\n", stderr)
    exit(1)
}
"""


class GateG1Error(ValueError):
    """Raised when Gate G1 (`G1_BIBLE_LOCK`) blocks progression."""

    def __init__(self, blocking_issues: list[str], bible: ProductBible | None = None) -> None:
        self.blocking_issues = blocking_issues
        self.bible = bible
        joined = "; ".join(blocking_issues)
        super().__init__(f"Gate G1_BIBLE_LOCK failed: {joined}")


@dataclass(frozen=True)
class OcrDetection:
    text: str
    confidence: float
    bbox_norm: tuple[float, float, float, float] | None = None


# ---------------------------------------------------------------------------
# Pure-NumPy Color Math (sRGB <-> CIELAB D65)
# ---------------------------------------------------------------------------


def rgb_to_hex(rgb: Sequence[float | int]) -> str:
    r, g, b = (int(np.clip(round(float(c)), 0, 255)) for c in rgb[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def srgb_to_lab(rgb: np.ndarray | Sequence[float]) -> np.ndarray:
    """Convert sRGB (0..255) array of shape `(..., 3)` to CIELAB D65 `(L*, a*, b*)`."""
    arr = np.asarray(rgb, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr.reshape(1, 3)

    c = np.clip(arr / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    # IEC 61966-2-1 sRGB to CIE XYZ (D65)
    r_lin, g_lin, b_lin = lin[..., 0], lin[..., 1], lin[..., 2]
    x = 0.4124564 * r_lin + 0.3575761 * g_lin + 0.1804375 * b_lin
    y = 0.2126729 * r_lin + 0.7151522 * g_lin + 0.0721750 * b_lin
    z = 0.0193339 * r_lin + 0.1191920 * g_lin + 0.9503041 * b_lin

    # Normalize by D65 illuminant white point
    xr = x / 0.95047
    yr = y / 1.00000
    zr = z / 1.08883

    delta = 6.0 / 29.0
    delta3 = delta**3
    inv_3delta2 = 1.0 / (3.0 * delta**2)

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > delta3, np.cbrt(t), t * inv_3delta2 + 4.0 / 29.0)

    fx, fy, fz = _f(xr), _f(yr), _f(zr)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)

    lab = np.stack([l_star, a_star, b_star], axis=-1)
    return lab[0] if single else lab


def extract_foreground_palette(
    image_path: Path | str,
    *,
    max_colors: int = 3,
    default_finish: MaterialFinish = MaterialFinish.MATTE,
    bg_threshold: float = 24.0,
) -> list[ColorInvariant]:
    """Deterministically extract dominant foreground CIELAB colors in pure numpy/PIL."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        mask = extract_foreground_mask(img, bg_threshold=bg_threshold)
        pixels = np.asarray(rgb_img, dtype=np.uint8)[mask]

    if len(pixels) == 0:
        # Defensive fallback
        return [
            ColorInvariant(
                color_id="clr_primary_body",
                part_name="primary_body",
                hex="#808080",
                lab=(53.59, 0.0, 0.0),
                finish=default_finish,
                max_delta_e_00=6.0,
                is_hard_fail=True,
            )
        ]

    # Deterministic stride subsample up to 15,000 pixels
    stride = max(1, len(pixels) // 15000)
    sample = pixels[::stride]

    # Quantize into 16x16x16 coarse bins to discover distinct dominant color modes
    quant = (sample >> 4).astype(np.int32)
    keys = (quant[:, 0] << 8) | (quant[:, 1] << 4) | quant[:, 2]
    uniq_keys, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)

    seed_centers: list[np.ndarray] = []
    for idx in order:
        k = int(uniq_keys[idx])
        bin_mask = keys == k
        med = np.median(sample[bin_mask], axis=0).astype(np.float64)
        # Keep distinct color peaks (Euclidean RGB distance >= 30)
        if all(float(np.linalg.norm(med - existing)) >= 30.0 for existing in seed_centers):
            seed_centers.append(med)
        if len(seed_centers) >= max_colors:
            break

    if not seed_centers:
        seed_centers = [np.median(sample, axis=0).astype(np.float64)]

    # Deterministic k-means refinement + median centroid readout (exact on solid fills)
    sample_f = sample.astype(np.float64)
    centers = np.stack(seed_centers, axis=0)
    for _ in range(8):
        dists = np.linalg.norm(sample_f[:, None, :] - centers[None, :, :], axis=-1)
        labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for ci in range(len(centers)):
            cluster_pts = sample_f[labels == ci]
            if len(cluster_pts) > 0:
                new_centers[ci] = np.mean(cluster_pts, axis=0)
        if np.allclose(new_centers, centers, atol=0.5):
            break
        centers = new_centers

    dists = np.linalg.norm(sample_f[:, None, :] - centers[None, :, :], axis=-1)
    labels = np.argmin(dists, axis=1)

    clusters: list[tuple[int, np.ndarray]] = []
    min_cluster_pixels = max(10, int(len(sample) * 0.02))
    for ci in range(len(centers)):
        pts = sample[labels == ci]
        if len(pts) >= min_cluster_pixels or len(clusters) == 0:
            if len(pts) > 0:
                med_rgb = np.median(pts, axis=0)
                clusters.append((len(pts), med_rgb))

    clusters.sort(key=lambda item: -item[0])

    slot_names = (
        ("clr_primary_body", "primary_body"),
        ("clr_secondary_accent", "secondary_accent"),
        ("clr_trim_detail", "trim_detail"),
    )
    palette: list[ColorInvariant] = []
    for idx, (_count, rgb_vec) in enumerate(clusters[:max_colors]):
        cid, pname = (
            slot_names[idx]
            if idx < len(slot_names)
            else (f"clr_accent_{idx + 1}", f"accent_{idx + 1}")
        )
        hex_val = rgb_to_hex(rgb_vec)
        lab_vec = srgb_to_lab(rgb_vec)
        lab_tuple = (
            round(float(lab_vec[0]), 3),
            round(float(lab_vec[1]), 3),
            round(float(lab_vec[2]), 3),
        )
        palette.append(
            ColorInvariant(
                color_id=cid,
                part_name=pname,
                hex=hex_val,
                lab=lab_tuple,
                finish=default_finish,
                max_delta_e_00=6.0,
                is_hard_fail=True,
            )
        )
    return palette


def compute_foreground_aspect_ratio(
    image_path: Path | str,
    *,
    bg_threshold: float = 24.0,
) -> float:
    """Compute foreground bounding-box aspect ratio (`width / height`)."""
    with Image.open(image_path) as img:
        mask = extract_foreground_mask(img, bg_threshold=bg_threshold)
    x0, y0, x1, y1 = compute_foreground_bbox(mask)
    fg_w = max(1, x1 - x0 + 1)
    fg_h = max(1, y1 - y0 + 1)
    return round(fg_w / fg_h, 4)


# ---------------------------------------------------------------------------
# Local OCR Extraction (macOS Vision primary, Tesseract fallback)
# ---------------------------------------------------------------------------


def _ensure_swift_ocr_script() -> Path:
    script_path = Path(tempfile.gettempdir()) / "consistency_harness_vision_ocr_v1.swift"
    if not script_path.is_file() or script_path.read_text(encoding="utf-8") != _SWIFT_VISION_OCR_SCRIPT:
        script_path.write_text(_SWIFT_VISION_OCR_SCRIPT, encoding="utf-8")
    return script_path


def run_local_ocr(
    image_path: Path | str,
    *,
    timeout_sec: float = 15.0,
    prefer_engine: str | None = None,
) -> tuple[OcrEngine, list[OcrDetection]]:
    """Run deterministic local OCR using macOS Vision (primary) or Tesseract (fallback)."""
    path = Path(image_path).resolve()
    if not path.is_file():
        return (OcrEngine.NONE, [])

    engines: list[str]
    if prefer_engine == "tesseract":
        engines = ["tesseract", "macos_vision"]
    elif prefer_engine == "none":
        return (OcrEngine.NONE, [])
    else:
        engines = ["macos_vision", "tesseract"]

    for eng in engines:
        if eng == "macos_vision" and shutil.which("swift"):
            try:
                script = _ensure_swift_ocr_script()
                proc = subprocess.run(
                    ["swift", str(script), str(path)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    raw_items = json.loads(proc.stdout.strip())
                    detections: list[OcrDetection] = []
                    for item in raw_items:
                        text = str(item.get("text", "")).strip()
                        conf = float(item.get("confidence", 0.0))
                        raw_bbox = item.get("bbox")
                        bbox: tuple[float, float, float, float] | None = None
                        if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
                            bbox = (
                                float(np.clip(raw_bbox[0], 0.0, 1.0)),
                                float(np.clip(raw_bbox[1], 0.0, 1.0)),
                                float(np.clip(raw_bbox[2], 0.0, 1.0)),
                                float(np.clip(raw_bbox[3], 0.0, 1.0)),
                            )
                        if text:
                            detections.append(OcrDetection(text=text, confidence=conf, bbox_norm=bbox))
                    return (OcrEngine.MACOS_VISION, detections)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass

        if eng == "tesseract" and shutil.which("tesseract"):
            try:
                proc = subprocess.run(
                    ["tesseract", str(path), "stdout", "--psm", "6"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
                if proc.returncode == 0:
                    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                    detections = [
                        OcrDetection(text=ln, confidence=0.85, bbox_norm=None) for ln in lines
                    ]
                    return (OcrEngine.TESSERACT, detections)
            except (OSError, subprocess.SubprocessError):
                pass

    return (OcrEngine.NONE, [])


def _is_usable_ocr_token(text: str) -> bool:
    cleaned = text.strip()
    if len(cleaned) < 2 or len(cleaned) > 120:
        return False
    # Must contain at least two alphanumeric or CJK characters
    valid_chars = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]", cleaned)
    return len(valid_chars) >= 2


def _make_text_id(text: str, index: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:28]
    if slug:
        return f"txt_{index:02d}_{slug}"[:52]
    return f"txt_{index:02d}"


def _infer_text_zone(role: ViewRole, bbox_norm: tuple[float, float, float, float] | None) -> TextZone:
    if role == ViewRole.BACK:
        return TextZone.BACK
    if role == ViewRole.PACKAGING:
        return TextZone.PACKAGING
    if role in (ViewRole.SIDE_LEFT, ViewRole.SIDE_RIGHT):
        return TextZone.SIDE
    if role == ViewRole.TOP:
        return TextZone.CAP
    if role == ViewRole.LOGO_CLOSEUP:
        return TextZone.FRONT_CENTER
    if bbox_norm is not None:
        y_center = bbox_norm[1] + bbox_norm[3] * 0.5
        if y_center < 0.35:
            return TextZone.FRONT_TOP
        if y_center > 0.72:
            return TextZone.FRONT_BOTTOM
    return TextZone.FRONT_CENTER


# ---------------------------------------------------------------------------
# Gate G1 Enforcement & Main Extraction Entry Point
# ---------------------------------------------------------------------------


def make_product_id(brand_name: str, product_name: str) -> str:
    """Normalize brand + product name into a schema-valid lowercase slug."""
    raw = f"{brand_name}_{product_name}".lower()
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    if len(slug) < 2:
        slug = "product_sku"
    if not slug[0].isalnum():
        slug = f"p_{slug}"
    return slug[:64]


def evaluate_gate_g1(
    assets: list[ProductAsset],
    invariants: ProductInvariants,
) -> GateG1Status:
    """Evaluate Gate G1_BIBLE_LOCK requirements before allowing planning or generation."""
    blocking: list[str] = []

    if not assets:
        blocking.append("No product assets provided.")

    front_assets = [a for a in assets if a.role == ViewRole.FRONT]
    if not front_assets:
        blocking.append(
            "Missing required 'front' product view asset (name a file with 'front'/'hero'/'正面' or supply role_manifest)."
        )

    for asset in assets:
        p = Path(asset.file_path)
        if not p.is_file():
            blocking.append(f"Asset '{asset.asset_id}' file missing on disk: {asset.file_path}")
        if asset.width < 32 or asset.height < 32:
            blocking.append(
                f"Asset '{asset.asset_id}' resolution too small ({asset.width}x{asset.height}); minimum is 32x32."
            )

    if not invariants.color_palette:
        blocking.append("Color palette extraction produced zero colors.")

    forbidden_lower = {f.lower() for f in invariants.forbidden_text}
    for txt in invariants.must_preserve_text:
        if txt.exact_text.lower() in forbidden_lower:
            blocking.append(
                f"Contradiction between must_preserve_text and forbidden_text: '{txt.exact_text}'"
            )

    return GateG1Status(
        passed=len(blocking) == 0,
        checked_at=utc_now(),
        blocking_issues=blocking,
    )


def extract_product_bible(
    assets_dir: Path | str,
    *,
    product_name: str,
    brand_name: str,
    product_id: str | None = None,
    category: str = "consumer_product",
    output_dir: Path | str | None = None,
    role_manifest: dict[str, str] | None = None,
    rigidity: Rigidity = Rigidity.RIGID,
    default_finish: MaterialFinish = MaterialFinish.MATTE,
    must_preserve_texts: list[str] | None = None,
    forbidden_texts: list[str] | None = None,
    custom_colors: list[dict[str, Any]] | None = None,
    structural_features: list[StructuralFeature] | None = None,
    zone_ownership: ZoneOwnership | None = None,
    prohibited_drifts: list[str] | None = None,
    physical_dimensions_mm: PhysicalDimensionsMm | None = None,
    target_platform: TargetPlatform = TargetPlatform.GENERIC,
    target_aspect_ratio: AspectRatio = AspectRatio.R_9_16,
    target_consistency_score: float = 99.0,
    creative_constraints: list[str] | None = None,
    compliance_rules: list[str] | None = None,
    enable_ocr: bool = True,
    ocr_engine: str | None = None,
    enforce_g1: bool = True,
) -> ProductBible:
    """Ingest a product photo directory and build a schema-validated `ProductBible`.

    Also generates `canonical_sheet.png` and `alpha_cutout.png` inside `output_dir`
    (or `<assets_dir>/_canonical` when `output_dir` is omitted) and enforces
    Gate `G1_BIBLE_LOCK`.
    """
    src_dir = Path(assets_dir).resolve()
    image_files = discover_image_files(src_dir)
    if not image_files:
        if enforce_g1:
            raise GateG1Error([f"No supported product images found in {src_dir}"])
        raise FileNotFoundError(f"No supported product images found in {src_dir}")

    # Load optional role_manifest.json inside assets_dir if not explicitly passed
    resolved_manifest = dict(role_manifest or {})
    manifest_file = src_dir / "role_manifest.json"
    from .masters import read_masters

    truth, lock = read_masters(src_dir)
    if truth:
        if role_manifest or structural_features or zone_ownership:
            raise ValueError("Reviewed roles, structure and zones must come from product_truth.json.")
        resolved_manifest = {name: role.value for name, role in truth.photo_roles.items()}
        structural_features = truth.structure
        zone_ownership = truth.zone_ownership
        rigidity = truth.rigidity
        prohibited_drifts = [*truth.forbidden, *(prohibited_drifts or [])]
        zone_ownership = zone_ownership.model_copy(update={
            "prohibited_bleed_rules": [
                *zone_ownership.prohibited_bleed_rules,
                *(f"Keep {part} {color} in every view." for part, color in truth.trim_color_lock.items()),
            ],
        })
    elif not resolved_manifest and manifest_file.is_file():
        loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("role_manifest.json must map filenames to view roles.")
        resolved_manifest = {k: ViewRole(v).value for k, v in loaded.items()}

    # 1. Classify and inspect all source assets
    role_counts: dict[ViewRole, int] = {}
    used_ids: set[str] = set()
    assets: list[ProductAsset] = []
    for img_path in image_files:
        role = classify_view_role(img_path, role_manifest=resolved_manifest)
        role_counts[role] = role_counts.get(role, 0) + 1
        candidate_id = make_asset_id(role, index=role_counts[role], stem=img_path.stem)
        if candidate_id in used_ids:
            candidate_id = make_asset_id(role, index=role_counts[role])
            suffix = 2
            while candidate_id in used_ids:
                candidate_id = f"asset_{role.value}_{suffix:02d}"
                suffix += 1
        used_ids.add(candidate_id)
        assets.append(
            inspect_image_asset(
                img_path,
                role=role,
                asset_id=candidate_id,
                is_canonical_generated=False,
            )
        )

    front_assets = [a for a in assets if a.role == ViewRole.FRONT]
    if not front_assets:
        blocking = [
            "Missing required 'front' product view asset (provide a front image or role_manifest mapping)."
        ]
        if enforce_g1:
            raise GateG1Error(blocking)
        # Non-enforcing diagnostic mode uses first asset only for diagnostic construction
        hero_front = assets[0]
    else:
        hero_front = front_assets[0]

    logo_assets = [a for a in assets if a.role == ViewRole.LOGO_CLOSEUP]
    logo_closeup_id = logo_assets[0].asset_id if logo_assets else None

    # 2. Build Canonical Pack artifacts (canonical_sheet.png & alpha_cutout.png)
    out_dir = Path(output_dir).resolve() if output_dir else (src_dir / "_canonical")
    out_dir.mkdir(parents=True, exist_ok=True)

    canonical_sheet_asset = build_canonical_sheet(
        assets,
        out_dir / "canonical_sheet.png",
        product_name=product_name,
        brand_name=brand_name,
    )
    alpha_cutout_asset = build_alpha_cutout(
        hero_front.file_path,
        out_dir / "alpha_cutout.png",
    )
    all_assets = [*assets, canonical_sheet_asset, alpha_cutout_asset]

    # 3. Deterministic ¥0 color palette extraction (CIELAB D65)
    palette = extract_foreground_palette(
        hero_front.file_path,
        max_colors=3,
        default_finish=default_finish,
    )
    if custom_colors:
        merged_palette: list[ColorInvariant] = []
        for idx, entry in enumerate(custom_colors, start=1):
            hex_val = str(entry["hex"]).upper()
            if not hex_val.startswith("#"):
                hex_val = f"#{hex_val}"
            rgb = hex_to_rgb(hex_val)
            lab_vec = srgb_to_lab(rgb)
            merged_palette.append(
                ColorInvariant(
                    color_id=str(entry.get("color_id") or f"clr_custom_{idx:02d}"),
                    part_name=str(entry.get("part_name") or f"part_{idx}"),
                    hex=hex_val,
                    lab=(
                        round(float(lab_vec[0]), 3),
                        round(float(lab_vec[1]), 3),
                        round(float(lab_vec[2]), 3),
                    ),
                    pantone=entry.get("pantone"),
                    finish=MaterialFinish(entry.get("finish", default_finish.value)),
                    max_delta_e_00=float(entry.get("max_delta_e_00", 6.0)),
                    is_hard_fail=bool(entry.get("is_hard_fail", True)),
                )
            )
        # Append auto-extracted colors that aren't already covered by hex
        existing_hex = {c.hex.upper() for c in merged_palette}
        for auto_color in palette:
            if auto_color.hex.upper() not in existing_hex:
                merged_palette.append(auto_color)
        palette = merged_palette

    # 4. Deterministic geometry aspect ratios per view
    front_ar = compute_foreground_aspect_ratio(hero_front.file_path)
    back_assets = [a for a in assets if a.role == ViewRole.BACK]
    side_assets = [a for a in assets if a.role in (ViewRole.SIDE_LEFT, ViewRole.SIDE_RIGHT)]
    top_assets = [a for a in assets if a.role == ViewRole.TOP]

    geometry = GeometryInvariant(
        rigidity=rigidity,
        canonical_aspect_ratios=CanonicalAspectRatios(
            front=front_ar,
            back=compute_foreground_aspect_ratio(back_assets[0].file_path) if back_assets else None,
            side=compute_foreground_aspect_ratio(side_assets[0].file_path) if side_assets else None,
            top=compute_foreground_aspect_ratio(top_assets[0].file_path) if top_assets else None,
        ),
        aspect_tolerance_pct=8.0 if rigidity in (Rigidity.RIGID, Rigidity.LIQUID_CONTAINER) else 12.0,
        silhouette_iou_min=0.90 if rigidity in (Rigidity.RIGID, Rigidity.LIQUID_CONTAINER) else 0.82,
        physical_dimensions_mm=physical_dimensions_mm,
    )

    # 5. Deterministic local OCR -> must_preserve_text[]
    ocr_engine_used = OcrEngine.NONE
    text_invariants: list[TextInvariant] = []
    seen_texts_lower: set[str] = set()

    def _add_text(
        raw_text: str,
        zone: TextZone,
        *,
        min_sim: float = 0.95,
        hard_fail: bool = True,
    ) -> None:
        cleaned = " ".join(raw_text.strip().split())
        if not cleaned or len(cleaned) > 200:
            return
        key = cleaned.lower()
        if key in seen_texts_lower:
            return
        seen_texts_lower.add(key)
        text_invariants.append(
            TextInvariant(
                text_id=_make_text_id(cleaned, len(text_invariants) + 1),
                exact_text=cleaned,
                zone=zone,
                case_sensitive=True,
                min_ocr_similarity=min_sim,
                is_hard_fail=hard_fail,
            )
        )

    # Always lock explicit brand name & user-declared texts first
    if not truth or truth.visible_brand:
        _add_text(brand_name, TextZone.FRONT_CENTER, min_sim=0.95, hard_fail=True)
    for user_txt in must_preserve_texts or []:
        _add_text(user_txt, TextZone.FRONT_CENTER, min_sim=0.95, hard_fail=True)

    if enable_ocr and (not truth or truth.visible_brand):
        ocr_roles = (
            ViewRole.LOGO_CLOSEUP,
            ViewRole.FRONT,
            ViewRole.BACK,
            ViewRole.PACKAGING,
        )
        ocr_targets = [a for a in assets if a.role in ocr_roles]
        for asset in ocr_targets:
            eng, detections = run_local_ocr(asset.file_path, prefer_engine=ocr_engine)
            if eng != OcrEngine.NONE:
                ocr_engine_used = eng
            for det in detections:
                if det.confidence >= 0.45 and _is_usable_ocr_token(det.text):
                    zone = _infer_text_zone(asset.role, det.bbox_norm)
                    is_front = zone in (
                        TextZone.FRONT_TOP,
                        TextZone.FRONT_CENTER,
                        TextZone.FRONT_BOTTOM,
                    )
                    _add_text(
                        det.text,
                        zone,
                        min_sim=0.95 if is_front else 0.90,
                        hard_fail=is_front,
                    )

    # 6. Zone ownership & structural features defaults
    default_zones = zone_ownership or ZoneOwnership(
        front_only=[f"{brand_name} primary front logo and hero typography"],
        back_only=(
            ["Back label ingredients, barcode, and batch code"] if back_assets else []
        ),
        side_only=(["Clean side profile without front label text"] if side_assets else []),
        prohibited_bleed_rules=[
            "Front brand mark must not duplicate onto the back surface.",
            "Back ingredients/barcode must never bleed onto the front view.",
        ],
    )

    default_features = list(structural_features or [])
    if not default_features:
        default_features.append(
            StructuralFeature(
                feature_id="feat_primary_silhouette",
                name="Primary Product Silhouette",
                zone="front_center",
                count=1,
                description=f"Rigid {category} body silhouette matching canonical front aspect ratio {front_ar:.3f}.",
                required_visibility_views=[ViewRole.FRONT],
                is_hard_fail=True,
            )
        )
        if logo_assets or text_invariants:
            default_features.append(
                StructuralFeature(
                    feature_id="feat_brand_wordmark",
                    name=f"{brand_name} Wordmark",
                    zone="front_center",
                    count=1,
                    description=f"Crisp legible '{brand_name}' brand typography on the front label.",
                    required_visibility_views=[ViewRole.FRONT]
                    + ([ViewRole.LOGO_CLOSEUP] if logo_assets else []),
                    is_hard_fail=True,
                )
            )

    combined_forbidden = list(dict.fromkeys([*DEFAULT_FORBIDDEN_TEXT, *(forbidden_texts or [])]))
    combined_drifts = list(dict.fromkeys([*DEFAULT_PROHIBITED_DRIFTS, *(prohibited_drifts or [])]))

    invariants = ProductInvariants(
        must_preserve_text=text_invariants,
        forbidden_text=combined_forbidden,
        color_palette=palette,
        geometry=geometry,
        structural_features=default_features,
        zone_ownership=default_zones,
        prohibited_drifts=combined_drifts,
    )

    # 7. Gate G1 evaluation
    gate_g1 = evaluate_gate_g1(all_assets, invariants)
    manifest_sha = compute_manifest_sha256(all_assets, invariants)

    now = utc_now()
    bible = ProductBible(
        product_id=product_id or make_product_id(brand_name, product_name),
        product_name=product_name,
        brand_name=brand_name,
        category=category,
        created_at=now,
        updated_at=now,
        assets=all_assets,
        canonical_pack=CanonicalPack(
            hero_front_asset_id=hero_front.asset_id,
            multi_view_sheet_asset_id=canonical_sheet_asset.asset_id,
            alpha_cutout_asset_id=alpha_cutout_asset.asset_id,
            logo_closeup_asset_id=logo_closeup_id,
            manifest_sha256=manifest_sha,
        ),
        invariants=invariants,
        user_requirements=UserRequirements(
            target_platform=target_platform,
            target_aspect_ratio=target_aspect_ratio,
            target_consistency_score=target_consistency_score,
            creative_constraints=list(creative_constraints or []),
            compliance_rules=list(compliance_rules or []),
        ),
        gate_g1_status=gate_g1,
        metadata={
            "ocr_engine_used": ocr_engine_used.value,
            "source_assets_dir": str(src_dir),
            "canonical_output_dir": str(out_dir),
            "source_asset_count": len(assets),
            "master_lock_sha256": lock,
            "identity_reference": truth.identity_reference if truth else None,
            "visible_brand": truth.visible_brand if truth else True,
        },
    )

    # Always validate against product_bible.schema.json
    validate_model(bible, schema_name="product_bible")

    if enforce_g1 and not gate_g1.passed:
        raise GateG1Error(gate_g1.blocking_issues, bible=bible)

    if output_dir is not None:
        dump_validated_json(bible, out_dir / "product_bible.json", schema_name="product_bible")

    return bible


__all__ = [
    "DEFAULT_FORBIDDEN_TEXT",
    "DEFAULT_PROHIBITED_DRIFTS",
    "GateG1Error",
    "OcrDetection",
    "rgb_to_hex",
    "hex_to_rgb",
    "srgb_to_lab",
    "extract_foreground_palette",
    "compute_foreground_aspect_ratio",
    "run_local_ocr",
    "make_product_id",
    "evaluate_gate_g1",
    "extract_product_bible",
]
