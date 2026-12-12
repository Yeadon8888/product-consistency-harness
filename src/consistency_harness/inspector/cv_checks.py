"""Layer B (CV): 100% pure Python/NumPy/Pillow deterministic visual checks (¥0).

Implements:
- Exact CIEDE2000 (Delta-E00, Sharma et al. 2005) color distance in pure NumPy
- Connected-component isolated foreground ROI segmentation (watermark-immune)
- Dominant Lab color palette matching & `COLOR_SHIFT` detection
- Canonical silhouette aspect ratio, aspect-preserving mask IoU & solidity ->
  `ASPECT_DISTORTION` / `SHAPE_MUTATION` detection
- Pure-NumPy windowed SSIM + luminance/ROI delta -> `TEMPORAL_FLICKER` detection
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from consistency_harness.bible.extractor import rgb_to_hex, srgb_to_lab
from consistency_harness.bible.reference_pack import (
    compute_foreground_bbox,
    extract_foreground_mask,
)
from consistency_harness.inspector.frame_sampler import SampledFrame
from consistency_harness.models import (
    ColorInvariant,
    ColorMetrics,
    Defect,
    DefectCategory,
    DefectSource,
    GeometryMetrics,
    PartDeltaE,
    ProductBible,
    RepairLevel,
    RiskTier,
    Severity,
    ShotSpec,
    TemporalMetrics,
    ViewRole,
)

# ---------------------------------------------------------------------------
# 1. Exact CIEDE2000 (Delta-E 2000) in Pure NumPy (Sharma, Wu, Dalal 2005)
# ---------------------------------------------------------------------------

_POW25_7 = float(25**7)


def ciede2000(
    lab1: np.ndarray | Sequence[float],
    lab2: np.ndarray | Sequence[float],
    *,
    kL: float = 1.0,
    kC: float = 1.0,
    kH: float = 1.0,
) -> float | np.ndarray:
    """Compute exact CIEDE2000 perceptual color difference (Delta-E00).

    Accepts either single `(L*, a*, b*)` triples (returning `float`) or
    broadcastable NumPy arrays of shape `(..., 3)` (returning `np.ndarray`).
    Follows Sharma, Wu, and Dalal (2005), Color Research & Application 30(1).
    """
    a1_arr = np.asarray(lab1, dtype=np.float64)
    a2_arr = np.asarray(lab2, dtype=np.float64)
    scalar = a1_arr.ndim == 1 and a2_arr.ndim == 1

    L1, a1, b1 = a1_arr[..., 0], a1_arr[..., 1], a1_arr[..., 2]
    L2, a2, b2 = a2_arr[..., 0], a2_arr[..., 1], a2_arr[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)

    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + _POW25_7)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2

    C1_p = np.hypot(a1_p, b1)
    C2_p = np.hypot(a2_p, b2)

    h1_p = np.where((a1_p == 0.0) & (b1 == 0.0), 0.0, np.degrees(np.arctan2(b1, a1_p)) % 360.0)
    h2_p = np.where((a2_p == 0.0) & (b2 == 0.0), 0.0, np.degrees(np.arctan2(b2, a2_p)) % 360.0)

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    C_prod = C1_p * C2_p
    dh_raw = h2_p - h1_p
    dh_p = np.where(
        C_prod == 0.0,
        0.0,
        np.where(
            np.abs(dh_raw) <= 180.0,
            dh_raw,
            np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0),
        ),
    )

    dH_p = 2.0 * np.sqrt(np.maximum(C_prod, 0.0)) * np.sin(np.radians(0.5 * dh_p))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    h_sum = h1_p + h2_p
    h_diff = np.abs(h1_p - h2_p)
    h_bar_p = np.where(
        C_prod == 0.0,
        h_sum,
        np.where(
            h_diff <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p**7
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + _POW25_7))

    L_minus_50_sq = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_minus_50_sq) / np.sqrt(20.0 + L_minus_50_sq)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    term_L = dL_p / (kL * S_L)
    term_C = dC_p / (kC * S_C)
    term_H = dH_p / (kH * S_H)

    dE_sq = term_L**2 + term_C**2 + term_H**2 + R_T * term_C * term_H
    dE = np.sqrt(np.maximum(dE_sq, 0.0))
    return float(dE) if scalar else dE


# ---------------------------------------------------------------------------
# 2. Watermark-Immune Foreground Product Mask Isolation (Pure NumPy)
# ---------------------------------------------------------------------------


def _label_components_4(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Fast 4-connected component labeling on a small 2D boolean mask (H, W)."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    areas: list[int] = [0]
    current = 0
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return labels, areas

    # Row-run BFS is very fast on <= 256x256 grids
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0] != 0:
            continue
        current += 1
        stack = [(y0, x0)]
        labels[y0, x0] = current
        count = 0
        while stack:
            cy, cx = stack.pop()
            count += 1
            if cy > 0 and mask[cy - 1, cx] and labels[cy - 1, cx] == 0:
                labels[cy - 1, cx] = current
                stack.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and labels[cy + 1, cx] == 0:
                labels[cy + 1, cx] = current
                stack.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and labels[cy, cx - 1] == 0:
                labels[cy, cx - 1] = current
                stack.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and labels[cy, cx + 1] == 0:
                labels[cy, cx + 1] = current
                stack.append((cy, cx + 1))
        areas.append(count)
    return labels, areas


def isolate_product_mask(
    img: Image.Image,
    *,
    bg_threshold: float = 24.0,
) -> np.ndarray:
    """Extract primary product foreground mask, filtering out detached watermark/caption specks."""
    raw_mask = extract_foreground_mask(img, bg_threshold=bg_threshold)
    h, w = raw_mask.shape
    if not np.any(raw_mask):
        return raw_mask

    # Downsample to <= 200px max side for millisecond connected-component filtering
    max_side = max(h, w)
    scale = min(1.0, 200.0 / max(max_side, 1))
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))

    small_pil = Image.fromarray((raw_mask.astype(np.uint8) * 255), mode="L").resize(
        (sw, sh), Image.Resampling.NEAREST
    )
    small_mask = np.asarray(small_pil, dtype=np.uint8) > 127
    labels, areas = _label_components_4(small_mask)
    if len(areas) <= 2:
        return raw_mask

    comp_areas = areas[1:]
    largest_idx = int(np.argmax(comp_areas)) + 1
    largest_area = areas[largest_idx]
    total_area = sum(comp_areas)
    if largest_area == 0 or total_area == 0:
        return raw_mask

    keep_ids: set[int] = {largest_idx}
    # If the main component is < 82% of foreground (e.g. slightly detached cap/base),
    # retain substantial secondary product components while rejecting small edge text.
    if largest_area / total_area < 0.82:
        for cid in range(1, len(areas)):
            if cid == largest_idx:
                continue
            if areas[cid] < max(12, int(largest_area * 0.08)):
                continue
            cys, _ = np.nonzero(labels == cid)
            if len(cys) == 0:
                continue
            y_center_norm = float(cys.mean()) / max(sh, 1)
            # Exclude narrow caption/watermark bands at extreme top/bottom edges
            if y_center_norm < 0.12 or y_center_norm > 0.88:
                continue
            keep_ids.add(cid)

    keep_small = np.isin(labels, list(keep_ids))
    # Dilate by 1px on small grid so boundary pixels aren't shaved on upsample
    padded = np.pad(keep_small, 1, mode="constant", constant_values=False)
    dilated_small = (
        padded[1:-1, 1:-1]
        | padded[:-2, 1:-1]
        | padded[2:, 1:-1]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
    )
    keep_full = (
        np.asarray(
            Image.fromarray((dilated_small.astype(np.uint8) * 255), mode="L").resize(
                (w, h), Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )
        > 127
    )
    filtered = raw_mask & keep_full
    if float(filtered.mean()) < 0.002:
        return raw_mask
    return filtered


def get_product_bbox_norm(
    image_path: Path | str,
    *,
    bg_threshold: float = 24.0,
) -> tuple[float, float, float, float]:
    """Return product foreground normalized bbox `[x, y, width, height]` in `[0, 1]`."""
    with Image.open(image_path) as img:
        w, h = img.size
        mask = isolate_product_mask(img, bg_threshold=bg_threshold)
    x0, y0, x1, y1 = compute_foreground_bbox(mask)
    return (
        round(float(np.clip(x0 / max(w, 1), 0.0, 1.0)), 4),
        round(float(np.clip(y0 / max(h, 1), 0.0, 1.0)), 4),
        round(float(np.clip((x1 - x0 + 1) / max(w, 1), 0.0, 1.0)), 4),
        round(float(np.clip((y1 - y0 + 1) / max(h, 1), 0.0, 1.0)), 4),
    )


# ---------------------------------------------------------------------------
# 3. Foreground ROI Dominant Lab Color Extraction & COLOR_SHIFT Check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DominantColorCluster:
    rgb: tuple[int, int, int]
    hex: str
    lab: tuple[float, float, float]
    pixel_ratio: float


def extract_dominant_foreground_clusters(
    image_path: Path | str,
    *,
    max_clusters: int = 8,
    min_cluster_ratio: float = 0.015,
    bg_threshold: float = 24.0,
) -> list[DominantColorCluster]:
    """Deterministically extract dominant foreground color clusters (median RGB + Lab)."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        mask = isolate_product_mask(img, bg_threshold=bg_threshold)
        pixels = np.asarray(rgb_img, dtype=np.uint8)[mask]

    if len(pixels) == 0:
        return []

    stride = max(1, len(pixels) // 15000)
    sample = pixels[::stride]

    quant = (sample >> 4).astype(np.int32)
    keys = (quant[:, 0] << 8) | (quant[:, 1] << 4) | quant[:, 2]
    uniq_keys, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)

    seed_centers: list[np.ndarray] = []
    for idx in order:
        k = int(uniq_keys[idx])
        bin_mask = keys == k
        med = np.median(sample[bin_mask], axis=0).astype(np.float64)
        if all(float(np.linalg.norm(med - existing)) >= 26.0 for existing in seed_centers):
            seed_centers.append(med)
        if len(seed_centers) >= max_clusters:
            break

    if not seed_centers:
        seed_centers = [np.median(sample, axis=0).astype(np.float64)]

    sample_f = sample.astype(np.float64)
    centers = np.stack(seed_centers, axis=0)
    for _ in range(8):
        dists = np.linalg.norm(sample_f[:, None, :] - centers[None, :, :], axis=-1)
        labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for ci in range(len(centers)):
            pts = sample_f[labels == ci]
            if len(pts) > 0:
                new_centers[ci] = np.mean(pts, axis=0)
        if np.allclose(new_centers, centers, atol=0.5):
            break
        centers = new_centers

    dists = np.linalg.norm(sample_f[:, None, :] - centers[None, :, :], axis=-1)
    labels = np.argmin(dists, axis=1)

    total_sample = max(len(sample), 1)
    min_pixels = max(10, int(total_sample * min_cluster_ratio))
    raw_clusters: list[tuple[int, np.ndarray]] = []
    for ci in range(len(centers)):
        pts = sample[labels == ci]
        if len(pts) >= min_pixels or (len(pts) > 0 and len(raw_clusters) == 0):
            raw_clusters.append((len(pts), np.median(pts, axis=0)))

    raw_clusters.sort(key=lambda item: -item[0])

    result: list[DominantColorCluster] = []
    for count, rgb_vec in raw_clusters:
        r, g, b = (int(np.clip(round(float(v)), 0, 255)) for v in rgb_vec[:3])
        lab_vec = srgb_to_lab((r, g, b))
        result.append(
            DominantColorCluster(
                rgb=(r, g, b),
                hex=rgb_to_hex((r, g, b)),
                lab=(round(float(lab_vec[0]), 3), round(float(lab_vec[1]), 3), round(float(lab_vec[2]), 3)),
                pixel_ratio=round(count / total_sample, 4),
            )
        )
    return result


def _match_colors_to_clusters(
    expected_colors: Sequence[ColorInvariant],
    clusters: Sequence[DominantColorCluster],
) -> list[tuple[ColorInvariant, DominantColorCluster, float]]:
    """Assign each expected ColorInvariant to its best observed dominant cluster."""
    if not expected_colors or not clusters:
        return []

    m = len(expected_colors)
    k = len(clusters)
    exp_labs = np.array([c.lab for c in expected_colors], dtype=np.float64)
    obs_labs = np.array([cl.lab for cl in clusters], dtype=np.float64)
    dist_mat = np.asarray(ciede2000(exp_labs[:, None, :], obs_labs[None, :, :]), dtype=np.float64)

    # First pass: exact 1-to-1 optimal assignment when sizes are modest and k >= m
    assigned_idx: list[int] = [0] * m
    if k >= m and m <= 5 and k <= 8:
        best_cost = float("inf")
        best_perm: tuple[int, ...] = tuple(range(m))
        for perm in itertools.permutations(range(k), m):
            cost = sum(float(dist_mat[i, perm[i]]) for i in range(m))
            if cost < best_cost:
                best_cost = cost
                best_perm = perm
        assigned_idx = list(best_perm)
    else:
        used: set[int] = set()
        # Sort all (dist, exp_i, obs_j) pairs greedily
        pairs = sorted(
            ((float(dist_mat[i, j]), i, j) for i in range(m) for j in range(k)),
            key=lambda x: x[0],
        )
        matched_exp: set[int] = set()
        for _, i, j in pairs:
            if i in matched_exp:
                continue
            if k >= m and j in used:
                continue
            assigned_idx[i] = j
            matched_exp.add(i)
            used.add(j)
            if len(matched_exp) == m:
                break
        for i in range(m):
            if i not in matched_exp:
                assigned_idx[i] = int(np.argmin(dist_mat[i]))

    # Diagnostic fidelity refinement: if primary_body failed its threshold, prefer reporting
    # the dominant unmatched large cluster (e.g. magenta body) rather than tiny text ink.
    used_good: set[int] = {
        assigned_idx[i]
        for i, col in enumerate(expected_colors)
        if float(dist_mat[i, assigned_idx[i]]) <= col.max_delta_e_00
    }
    for i, col in enumerate(expected_colors):
        chosen = assigned_idx[i]
        if float(dist_mat[i, chosen]) > col.max_delta_e_00 and (
            i == 0 or "primary" in col.part_name.lower() or "body" in col.part_name.lower()
        ):
            large_unmatched = [
                j for j in range(k) if j not in used_good and clusters[j].pixel_ratio >= 0.15
            ]
            if large_unmatched:
                # Pick largest dominant unmatched cluster
                dominant_j = max(large_unmatched, key=lambda j: clusters[j].pixel_ratio)
                assigned_idx[i] = dominant_j

    return [
        (expected_colors[i], clusters[assigned_idx[i]], round(float(dist_mat[i, assigned_idx[i]]), 3))
        for i in range(m)
    ]


@dataclass
class ColorCheckResult:
    metrics: ColorMetrics
    defects: list[Defect] = field(default_factory=list)
    per_frame_max_delta_e: list[float] = field(default_factory=list)
    color_score: float = 100.0


def check_color_fidelity(
    frames: Sequence[SampledFrame],
    bible: ProductBible,
    shot: ShotSpec | None = None,
    *,
    warning_ratio: float = 0.75,
) -> ColorCheckResult:
    """Measure observed foreground Lab colors vs `bible.invariants.color_palette[]`."""
    active_ids = set(shot.audit_overrides.active_color_ids) if (shot and shot.audit_overrides.active_color_ids) else None
    active_colors = [
        c for c in bible.invariants.color_palette if (active_ids is None or c.color_id in active_ids)
    ]
    if not active_colors:
        active_colors = list(bible.invariants.color_palette)

    if not frames or not active_colors:
        return ColorCheckResult(
            metrics=ColorMetrics(per_part_delta_e=[], max_delta_e_00=0.0, mean_delta_e_00=0.0, color_passed=True),
            defects=[],
            per_frame_max_delta_e=[0.0 for _ in frames],
            color_score=100.0,
        )

    # Track worst frame per color_id
    worst_per_color: dict[str, tuple[ColorInvariant, DominantColorCluster, float, SampledFrame]] = {}
    per_frame_max: list[float] = []

    for frame in frames:
        clusters = extract_dominant_foreground_clusters(
            frame.file_path,
            max_clusters=max(8, len(active_colors) + 4),
        )
        if not clusters:
            per_frame_max.append(0.0)
            continue
        matches = _match_colors_to_clusters(active_colors, clusters)
        frame_max_de = max((de for _, _, de in matches), default=0.0)
        per_frame_max.append(round(frame_max_de, 3))

        for color_inv, obs_cluster, de_val in matches:
            prev = worst_per_color.get(color_inv.color_id)
            if prev is None or de_val > prev[2]:
                worst_per_color[color_inv.color_id] = (color_inv, obs_cluster, de_val, frame)

    per_part: list[PartDeltaE] = []
    defects: list[Defect] = []
    hero_ref_id = bible.canonical_pack.hero_front_asset_id

    for color_inv in active_colors:
        entry = worst_per_color.get(color_inv.color_id)
        if entry is None:
            continue
        _, obs_cluster, de_val, worst_frame = entry
        passed = de_val <= color_inv.max_delta_e_00
        per_part.append(
            PartDeltaE(
                color_id=color_inv.color_id,
                part_name=color_inv.part_name,
                expected_hex=color_inv.hex.upper(),
                observed_hex=obs_cluster.hex.upper(),
                delta_e_00=round(de_val, 3),
                max_allowed=color_inv.max_delta_e_00,
                passed=passed,
            )
        )

        warn_threshold = color_inv.max_delta_e_00 * warning_ratio
        if de_val > color_inv.max_delta_e_00:
            bbox = get_product_bbox_norm(worst_frame.file_path)
            defects.append(
                Defect(
                    defect_id="def_color_placeholder",
                    category=DefectCategory.COLOR_SHIFT,
                    severity=Severity.CRITICAL,
                    hard_fail=bool(color_inv.is_hard_fail),
                    source=DefectSource.DETERMINISTIC_CV,
                    timestamp_sec=worst_frame.timestamp_sec,
                    frame_index=worst_frame.frame_index,
                    bbox_norm=bbox,
                    evidence_frame_path=str(worst_frame.file_path),
                    reference_asset_id=hero_ref_id,
                    expected=f"{color_inv.part_name} color {color_inv.hex.upper()} (Delta-E00 <= {color_inv.max_delta_e_00:.1f})",
                    observed=f"Observed {obs_cluster.hex.upper()} with Delta-E00 = {de_val:.2f}",
                    root_cause_hypothesis=(
                        f"Product surface albedo for '{color_inv.part_name}' drifted severely under "
                        f"generation/relighting (Delta-E00={de_val:.2f} > {color_inv.max_delta_e_00:.1f})."
                    ),
                    recommended_repair_level=RepairLevel.L1_PROMPT_PATCH,
                    confidence=0.98,
                )
            )
        elif de_val > warn_threshold:
            bbox = get_product_bbox_norm(worst_frame.file_path)
            defects.append(
                Defect(
                    defect_id="def_color_placeholder",
                    category=DefectCategory.COLOR_SHIFT,
                    severity=Severity.MAJOR,
                    hard_fail=False,
                    source=DefectSource.DETERMINISTIC_CV,
                    timestamp_sec=worst_frame.timestamp_sec,
                    frame_index=worst_frame.frame_index,
                    bbox_norm=bbox,
                    evidence_frame_path=str(worst_frame.file_path),
                    reference_asset_id=hero_ref_id,
                    expected=f"{color_inv.part_name} color {color_inv.hex.upper()} (target Delta-E00 <= {warn_threshold:.1f})",
                    observed=f"Observed {obs_cluster.hex.upper()} in warning band (Delta-E00 = {de_val:.2f})",
                    root_cause_hypothesis=(
                        f"Moderate chromatic tinting on '{color_inv.part_name}' approaching tolerance limit "
                        f"(Delta-E00={de_val:.2f} vs limit {color_inv.max_delta_e_00:.1f})."
                    ),
                    recommended_repair_level=RepairLevel.L1_PROMPT_PATCH,
                    confidence=0.90,
                )
            )

    max_de = round(max((p.delta_e_00 for p in per_part), default=0.0), 3)
    mean_de = round(
        sum(p.delta_e_00 for p in per_part) / len(per_part) if per_part else 0.0, 3
    )
    color_passed = all(p.passed for p in per_part) and all(
        d.severity == Severity.MINOR for d in defects
    )

    # Calibrated 0..100 color score (clean H.264 dE <= 2.5 stays >= 99.1)
    if per_part:
        part_scores: list[float] = []
        for p in per_part:
            de = p.delta_e_00
            lim = p.max_allowed
            warn = lim * warning_ratio
            if de <= 2.5:
                s = 100.0 - (de * 0.32)
            elif de <= warn:
                s = 99.2 - ((de - 2.5) / max(warn - 2.5, 0.1)) * 1.7
            elif de <= lim:
                s = 95.5 - ((de - warn) / max(lim - warn, 0.1)) * 5.5
            else:
                s = max(0.0, 75.0 - (de - lim) * 1.8)
            part_scores.append(s)
        color_score = round(min(part_scores), 3)
    else:
        color_score = 100.0

    return ColorCheckResult(
        metrics=ColorMetrics(
            per_part_delta_e=per_part,
            max_delta_e_00=max_de,
            mean_delta_e_00=mean_de,
            color_passed=color_passed,
        ),
        defects=defects,
        per_frame_max_delta_e=per_frame_max,
        color_score=color_score,
    )


# ---------------------------------------------------------------------------
# 4. Geometry & Silhouette Integrity Check (Aspect Ratio + Normalized Mask IoU + Solidity)
# ---------------------------------------------------------------------------


def _embed_mask_aspect_preserving(mask: np.ndarray, size: int = 128) -> np.ndarray:
    """Crop tight foreground mask and center it in a square canvas preserving aspect ratio."""
    x0, y0, x1, y1 = compute_foreground_bbox(mask)
    crop = mask[y0 : y1 + 1, x0 : x1 + 1]
    ch, cw = crop.shape
    if ch == 0 or cw == 0:
        return np.zeros((size, size), dtype=bool)
    inner = max(8, size - 8)
    scale = inner / max(ch, cw)
    tw = max(1, int(round(cw * scale)))
    th = max(1, int(round(ch * scale)))
    resized = (
        np.asarray(
            Image.fromarray((crop.astype(np.uint8) * 255), mode="L").resize(
                (tw, th), Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )
        > 127
    )
    canvas = np.zeros((size, size), dtype=bool)
    py = (size - th) // 2
    px = (size - tw) // 2
    canvas[py : py + th, px : px + tw] = resized
    return canvas


def _embed_mask_stretched(mask: np.ndarray, size: int = 96) -> np.ndarray:
    """Normalize cropped mask into a fixed square (isolates contour mutation from aspect stretch)."""
    x0, y0, x1, y1 = compute_foreground_bbox(mask)
    crop = mask[y0 : y1 + 1, x0 : x1 + 1]
    if crop.size == 0:
        return np.zeros((size, size), dtype=bool)
    return (
        np.asarray(
            Image.fromarray((crop.astype(np.uint8) * 255), mode="L").resize(
                (size, size), Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )
        > 127
    )


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute intersection-over-union between two boolean masks of identical shape."""
    inter = int(np.logical_and(mask_a, mask_b).sum())
    union = int(np.logical_or(mask_a, mask_b).sum())
    if union == 0:
        return 1.0
    return float(inter / union)


def compute_mask_solidity(mask: np.ndarray) -> float:
    """Approximate silhouette solidity (fg area / orthogonal hull closure area) in pure NumPy."""
    x0, y0, x1, y1 = compute_foreground_bbox(mask)
    crop = mask[y0 : y1 + 1, x0 : x1 + 1]
    fg_area = int(crop.sum())
    if fg_area == 0:
        return 0.0
    # Orthogonal convex closure: pixels between first/last foreground in each row & column
    row_any = crop.any(axis=1)
    h, w = crop.shape
    row_fill = np.zeros_like(crop)
    if np.any(row_any):
        first_x = np.argmax(crop, axis=1)
        last_x = w - 1 - np.argmax(crop[:, ::-1], axis=1)
        cols = np.arange(w)[None, :]
        row_fill = row_any[:, None] & (cols >= first_x[:, None]) & (cols <= last_x[:, None])

    col_any = crop.any(axis=0)
    col_fill = np.zeros_like(crop)
    if np.any(col_any):
        first_y = np.argmax(crop, axis=0)
        last_y = h - 1 - np.argmax(crop[::-1, :], axis=0)
        rows = np.arange(h)[:, None]
        col_fill = col_any[None, :] & (rows >= first_y[None, :]) & (rows <= last_y[None, :])

    ortho_hull = row_fill | col_fill
    hull_area = max(int(ortho_hull.sum()), fg_area)
    return float(fg_area / hull_area)


def _resolve_reference_geometry(
    bible: ProductBible,
    shot: ShotSpec | None,
) -> tuple[float | None, np.ndarray | None, str | None, bool]:
    """Return `(expected_aspect_ratio, ref_mask, ref_asset_id, is_multi_angle_shot)`."""
    req_views = list(shot.required_views) if shot else [ViewRole.FRONT]
    is_multi_angle = len(set(req_views) - {ViewRole.FRONT, ViewRole.LOGO_CLOSEUP}) > 0 and (
        ViewRole.FRONT in req_views
    )

    ratios = bible.invariants.geometry.canonical_aspect_ratios
    ref_asset = None
    expected_ar = ratios.front

    if req_views == [ViewRole.BACK]:
        expected_ar = ratios.back or ratios.front
        backs = bible.assets_by_role(ViewRole.BACK)
        ref_asset = backs[0] if backs else bible.hero_front_asset
    elif set(req_views).issubset({ViewRole.SIDE_LEFT, ViewRole.SIDE_RIGHT}):
        expected_ar = ratios.side or ratios.front
        sides = bible.assets_by_role(ViewRole.SIDE_LEFT) or bible.assets_by_role(ViewRole.SIDE_RIGHT)
        ref_asset = sides[0] if sides else bible.hero_front_asset
    elif req_views == [ViewRole.TOP]:
        expected_ar = ratios.top or ratios.front
        tops = bible.assets_by_role(ViewRole.TOP)
        ref_asset = tops[0] if tops else bible.hero_front_asset
    else:
        expected_ar = ratios.front
        if bible.canonical_pack.alpha_cutout_asset_id:
            ref_asset = bible.get_asset(bible.canonical_pack.alpha_cutout_asset_id)
        if ref_asset is None or not Path(ref_asset.file_path).is_file():
            ref_asset = bible.hero_front_asset

    ref_mask: np.ndarray | None = None
    ref_asset_id: str | None = bible.canonical_pack.hero_front_asset_id
    if ref_asset is not None and Path(ref_asset.file_path).is_file():
        ref_asset_id = (
            bible.canonical_pack.hero_front_asset_id
            if ref_asset.role == ViewRole.ALPHA_CUTOUT
            else ref_asset.asset_id
        )
        with Image.open(ref_asset.file_path) as ref_img:
            ref_mask = isolate_product_mask(ref_img)
        if expected_ar is None:
            rx0, ry0, rx1, ry1 = compute_foreground_bbox(ref_mask)
            expected_ar = (rx1 - rx0 + 1) / max(ry1 - ry0 + 1, 1)

    return expected_ar, ref_mask, ref_asset_id, is_multi_angle


@dataclass
class GeometryCheckResult:
    metrics: GeometryMetrics
    defects: list[Defect] = field(default_factory=list)
    geometry_score: float = 100.0
    solidity_delta: float = 0.0
    per_frame_bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)


def check_geometry_and_silhouette(
    frames: Sequence[SampledFrame],
    bible: ProductBible,
    shot: ShotSpec | None = None,
) -> GeometryCheckResult:
    """Measure foreground aspect ratio, normalized silhouette IoU, and solidity."""
    if not frames:
        return GeometryCheckResult(
            metrics=GeometryMetrics(
                measured_aspect_ratios=[],
                max_aspect_error_pct=0.0,
                silhouette_iou=None,
                geometry_passed=True,
            ),
            defects=[],
            geometry_score=100.0,
        )

    expected_ar, ref_mask, ref_asset_id, is_multi_angle = _resolve_reference_geometry(bible, shot)
    geom_inv = bible.invariants.geometry
    aspect_tol = float(geom_inv.aspect_tolerance_pct)
    iou_min = float(geom_inv.silhouette_iou_min)
    if is_multi_angle or (shot is not None and shot.risk_tier == RiskTier.L3_HIGH):
        iou_min = min(iou_min, 0.80)

    ref_embed_ap = _embed_mask_aspect_preserving(ref_mask) if ref_mask is not None else None
    ref_embed_st = _embed_mask_stretched(ref_mask) if ref_mask is not None else None
    ref_solidity = compute_mask_solidity(ref_mask) if ref_mask is not None else None

    measured_ars: list[float] = []
    aspect_errors: list[float] = []
    ious_ap: list[float] = []
    ious_st: list[float] = []
    solidity_deltas: list[float] = []
    per_frame_bboxes: list[tuple[float, float, float, float]] = []

    worst_ar_err = -1.0
    worst_ar_frame: SampledFrame = frames[0]
    worst_ar_val = expected_ar or 1.0
    worst_ar_bbox: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)

    worst_iou_ap = 2.0
    worst_iou_st = 2.0
    worst_iou_frame: SampledFrame = frames[0]
    worst_iou_bbox: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)

    for frame in frames:
        with Image.open(frame.file_path) as img:
            w, h = img.size
            mask = isolate_product_mask(img)
        x0, y0, x1, y1 = compute_foreground_bbox(mask)
        fg_w = max(1, x1 - x0 + 1)
        fg_h = max(1, y1 - y0 + 1)
        ar = round(fg_w / fg_h, 4)
        bbox_norm = (
            round(float(np.clip(x0 / max(w, 1), 0.0, 1.0)), 4),
            round(float(np.clip(y0 / max(h, 1), 0.0, 1.0)), 4),
            round(float(np.clip(fg_w / max(w, 1), 0.0, 1.0)), 4),
            round(float(np.clip(fg_h / max(h, 1), 0.0, 1.0)), 4),
        )
        per_frame_bboxes.append(bbox_norm)
        measured_ars.append(ar)

        if expected_ar and expected_ar > 0:
            err_pct = abs(ar - expected_ar) / expected_ar * 100.0
        else:
            err_pct = 0.0
        aspect_errors.append(err_pct)
        if err_pct > worst_ar_err:
            worst_ar_err = err_pct
            worst_ar_frame = frame
            worst_ar_val = ar
            worst_ar_bbox = bbox_norm

        if ref_embed_ap is not None and ref_embed_st is not None:
            obs_ap = _embed_mask_aspect_preserving(mask)
            obs_st = _embed_mask_stretched(mask)
            iou_ap = compute_mask_iou(ref_embed_ap, obs_ap)
            iou_st = compute_mask_iou(ref_embed_st, obs_st)
            ious_ap.append(iou_ap)
            ious_st.append(iou_st)
            if iou_ap < worst_iou_ap:
                worst_iou_ap = iou_ap
                worst_iou_st = iou_st
                worst_iou_frame = frame
                worst_iou_bbox = bbox_norm

        if ref_solidity is not None:
            obs_sol = compute_mask_solidity(mask)
            solidity_deltas.append(abs(obs_sol - ref_solidity))

    max_ar_err = round(max(aspect_errors, default=0.0), 3)
    min_iou = round(min(ious_ap), 4) if ious_ap else None
    max_sol_delta = round(max(solidity_deltas, default=0.0), 4)

    defects: list[Defect] = []

    if expected_ar is not None and max_ar_err > aspect_tol:
        is_critical = max_ar_err > aspect_tol * 1.5
        defects.append(
            Defect(
                defect_id="def_geom_ar_placeholder",
                category=DefectCategory.ASPECT_DISTORTION,
                severity=Severity.CRITICAL if is_critical else Severity.MAJOR,
                hard_fail=is_critical,
                source=DefectSource.DETERMINISTIC_CV,
                timestamp_sec=worst_ar_frame.timestamp_sec,
                frame_index=worst_ar_frame.frame_index,
                bbox_norm=worst_ar_bbox,
                evidence_frame_path=str(worst_ar_frame.file_path),
                reference_asset_id=ref_asset_id,
                expected=f"Canonical foreground aspect ratio {expected_ar:.3f} (tolerance <= {aspect_tol:.1f}%)",
                observed=f"Measured aspect ratio {worst_ar_val:.3f} (error {max_ar_err:.1f}%)",
                root_cause_hypothesis=(
                    f"Product silhouette stretched or squashed beyond rigid tolerance "
                    f"({max_ar_err:.1f}% > {aspect_tol:.1f}%)."
                ),
                recommended_repair_level=RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
                confidence=0.97,
            )
        )

    if min_iou is not None and min_iou < iou_min:
        # Flag SHAPE_MUTATION if silhouette diverged substantially (either contour mutated
        # independent of aspect ratio, or overall aspect-preserving IoU collapsed).
        contour_mutated = worst_iou_st < min(iou_min, 0.86) or max_sol_delta > 0.14
        aspect_already_critical = any(
            d.category == DefectCategory.ASPECT_DISTORTION and d.severity == Severity.CRITICAL
            for d in defects
        )
        if contour_mutated or not aspect_already_critical:
            is_critical = min_iou < (iou_min - 0.12)
            defects.append(
                Defect(
                    defect_id="def_geom_shape_placeholder",
                    category=DefectCategory.SHAPE_MUTATION,
                    severity=Severity.CRITICAL if is_critical else Severity.MAJOR,
                    hard_fail=is_critical,
                    source=DefectSource.DETERMINISTIC_CV,
                    timestamp_sec=worst_iou_frame.timestamp_sec,
                    frame_index=worst_iou_frame.frame_index,
                    bbox_norm=worst_iou_bbox,
                    evidence_frame_path=str(worst_iou_frame.file_path),
                    reference_asset_id=ref_asset_id,
                    expected=f"Normalized silhouette IoU >= {iou_min:.2f}",
                    observed=f"Measured silhouette IoU = {min_iou:.3f} (solidity delta = {max_sol_delta:.3f})",
                    root_cause_hypothesis=(
                        f"Product contour silhouette deviated from canonical mask "
                        f"(IoU={min_iou:.3f} < {iou_min:.2f})."
                    ),
                    recommended_repair_level=RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
                    confidence=0.95,
                )
            )

    # Calibrated 0..100 geometry score (clean H.264/rounding stays >= 99.4)
    if max_ar_err <= 1.5:
        ar_score = 100.0 - max_ar_err * 0.25
    elif max_ar_err <= aspect_tol:
        ar_score = 99.625 - ((max_ar_err - 1.5) / max(aspect_tol - 1.5, 0.1)) * 4.125
    else:
        ar_score = max(0.0, 78.0 - (max_ar_err - aspect_tol) * 1.4)

    if min_iou is not None:
        if min_iou >= 0.96:
            iou_score = 99.5 + ((min_iou - 0.96) / 0.04) * 0.5
        elif min_iou >= iou_min:
            iou_score = 96.0 + ((min_iou - iou_min) / max(0.96 - iou_min, 0.01)) * 3.5
        else:
            iou_score = max(0.0, 78.0 * (min_iou / max(iou_min, 0.01)))
        geom_score = min(ar_score, iou_score)
    else:
        geom_score = ar_score

    geometry_passed = len(defects) == 0

    return GeometryCheckResult(
        metrics=GeometryMetrics(
            measured_aspect_ratios=measured_ars,
            max_aspect_error_pct=max_ar_err,
            silhouette_iou=min_iou,
            geometry_passed=geometry_passed,
        ),
        defects=defects,
        geometry_score=round(float(np.clip(geom_score, 0.0, 100.0)), 3),
        solidity_delta=max_sol_delta,
        per_frame_bboxes=per_frame_bboxes,
    )


# ---------------------------------------------------------------------------
# 5. Pure-NumPy Windowed SSIM & Temporal Stability / Flicker Check
# ---------------------------------------------------------------------------


def _box_blur_2d(arr: np.ndarray, win_size: int) -> np.ndarray:
    """Fast exact 2D uniform box mean via summed-area table (pure NumPy)."""
    r = win_size // 2
    padded = np.pad(arr, ((r, r), (r, r)), mode="reflect")
    # Horizontal cumulative sum
    csum_h = np.cumsum(np.pad(padded, ((0, 0), (1, 0)), mode="constant"), axis=1)
    h_mean = (csum_h[:, win_size:] - csum_h[:, :-win_size]) / float(win_size)
    # Vertical cumulative sum
    csum_v = np.cumsum(np.pad(h_mean, ((1, 0), (0, 0)), mode="constant"), axis=0)
    v_mean = (csum_v[win_size:, :] - csum_v[:-win_size, :]) / float(win_size)
    return v_mean


def _load_luma_array(image_path: Path | str, *, max_dim: int = 256) -> np.ndarray:
    """Load an image as float64 Rec.601 luminance `[0, 255]` resized to `<= max_dim`."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            nw = max(16, int(round(w * scale)))
            nh = max(16, int(round(h * scale)))
            rgb = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float64)
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def compute_ssim(
    img_a: np.ndarray | Path | str | Image.Image,
    img_b: np.ndarray | Path | str | Image.Image,
    *,
    win_size: int = 7,
    max_dim: int = 256,
) -> float:
    """Compute Wang et al. (2004) windowed Structural Similarity (SSIM) in pure NumPy."""

    def _to_luma(obj: np.ndarray | Path | str | Image.Image) -> np.ndarray:
        if isinstance(obj, np.ndarray):
            arr = obj.astype(np.float64)
            if arr.ndim == 3 and arr.shape[2] >= 3:
                return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            return arr
        if isinstance(obj, Image.Image):
            rgb = obj.convert("RGB")
            w, h = rgb.size
            if max(w, h) > max_dim:
                scale = max_dim / max(w, h)
                rgb = rgb.resize(
                    (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
                    Image.Resampling.BILINEAR,
                )
            arr = np.asarray(rgb, dtype=np.float64)
            return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        return _load_luma_array(obj, max_dim=max_dim)

    x = _to_luma(img_a)
    y = _to_luma(img_b)

    if x.shape != y.shape:
        target_h = min(x.shape[0], y.shape[0])
        target_w = min(x.shape[1], y.shape[1])
        x = np.asarray(
            Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), mode="L").resize(
                (target_w, target_h), Image.Resampling.BILINEAR
            ),
            dtype=np.float64,
        )
        y = np.asarray(
            Image.fromarray(np.clip(y, 0, 255).astype(np.uint8), mode="L").resize(
                (target_w, target_h), Image.Resampling.BILINEAR
            ),
            dtype=np.float64,
        )

    eff_win = min(win_size, x.shape[0], x.shape[1])
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)
    if eff_win < 3:
        eff_win = 1

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    if eff_win == 1:
        mu_x = float(x.mean())
        mu_y = float(y.mean())
        var_x = float(x.var())
        var_y = float(y.var())
        cov_xy = float(np.mean((x - mu_x) * (y - mu_y)))
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
        den = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
        return float(np.clip(num / max(den, 1e-12), -1.0, 1.0))

    mu_x = _box_blur_2d(x, eff_win)
    mu_y = _box_blur_2d(y, eff_win)
    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = np.maximum(_box_blur_2d(x * x, eff_win) - mu_x_sq, 0.0)
    sigma_y_sq = np.maximum(_box_blur_2d(y * y, eff_win) - mu_y_sq, 0.0)
    sigma_xy = _box_blur_2d(x * y, eff_win) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.clip(ssim_map.mean(), -1.0, 1.0))


@dataclass
class TemporalCheckResult:
    metrics: TemporalMetrics
    defects: list[Defect] = field(default_factory=list)
    per_frame_ssim_prev: list[float | None] = field(default_factory=list)
    temporal_score: float = 100.0


def check_temporal_stability(
    frames: Sequence[SampledFrame],
    shot: ShotSpec | None = None,
    *,
    per_frame_product_bboxes: Sequence[tuple[float, float, float, float]] | None = None,
    major_ssim_threshold: float = 0.72,
    critical_ssim_threshold: float = 0.55,
    luma_jump_major: float = 0.12,
    luma_jump_critical: float = 0.25,
) -> TemporalCheckResult:
    """Detect frame-to-frame temporal flicker, flashes, and sudden morph spikes via pure-NumPy SSIM.

    Evaluates both full-frame AND foreground product ROI SSIM / luminance delta so
    bright flashes on light studio backdrops cannot hide behind static white margins.
    """
    n = len(frames)
    if n <= 1:
        return TemporalCheckResult(
            metrics=TemporalMetrics(
                frames_analyzed=n,
                min_adjacent_ssim=None,
                mean_adjacent_ssim=None,
                flicker_spikes_sec=[],
                temporal_passed=True,
            ),
            defects=[],
            per_frame_ssim_prev=[None for _ in frames],
            temporal_score=100.0,
        )

    eff_major_ssim = major_ssim_threshold
    if shot is not None and shot.risk_tier == RiskTier.L3_HIGH:
        eff_major_ssim = min(eff_major_ssim, 0.66)

    lumas = [_load_luma_array(f.file_path) for f in frames]
    mean_lumas = [float(arr.mean()) / 255.0 for arr in lumas]

    # Determine an aggregate product ROI box (median bbox across frames) for focused flicker sensing
    roi_slice: tuple[slice, slice] | None = None
    h0, w0 = lumas[0].shape
    if per_frame_product_bboxes:
        valid_boxes = [
            b for b in per_frame_product_bboxes if b[2] > 0.05 and b[3] > 0.05 and (b[2] * b[3]) < 0.90
        ]
        if valid_boxes:
            bx = float(np.median([b[0] for b in valid_boxes]))
            by = float(np.median([b[1] for b in valid_boxes]))
            bw = float(np.median([b[2] for b in valid_boxes]))
            bh = float(np.median([b[3] for b in valid_boxes]))
            x0 = max(0, int(round(bx * w0)))
            y0 = max(0, int(round(by * h0)))
            x1 = min(w0, max(x0 + 16, int(round((bx + bw) * w0))))
            y1 = min(h0, max(y0 + 16, int(round((by + bh) * h0))))
            roi_slice = (slice(y0, y1), slice(x0, x1))

    adj_ssims: list[float] = []
    luma_deltas: list[float] = []
    roi_mads: list[float] = []
    per_frame_ssim: list[float | None] = [None]

    for i in range(1, n):
        full_s = compute_ssim(lumas[i - 1], lumas[i])
        full_l_delta = abs(mean_lumas[i] - mean_lumas[i - 1])
        full_mad = float(np.mean(np.abs(lumas[i] - lumas[i - 1]))) / 255.0

        if roi_slice is not None and lumas[i - 1].shape == lumas[i].shape:
            roi_a = lumas[i - 1][roi_slice]
            roi_b = lumas[i][roi_slice]
            roi_s = compute_ssim(roi_a, roi_b)
            roi_l_delta = abs(float(roi_b.mean()) - float(roi_a.mean())) / 255.0
            roi_mad = float(np.mean(np.abs(roi_b - roi_a))) / 255.0
            s_val = min(full_s, roi_s)
            l_delta = max(full_l_delta, roi_l_delta)
            mad = max(full_mad, roi_mad)
        else:
            s_val = full_s
            l_delta = full_l_delta
            mad = full_mad

        adj_ssims.append(s_val)
        luma_deltas.append(l_delta)
        roi_mads.append(mad)
        per_frame_ssim.append(round(s_val, 4))

    median_ssim = float(np.median(adj_ssims)) if adj_ssims else 1.0

    # Identify anomalous transitions and attribute 1-frame flash spikes cleanly
    spike_frame_indices: list[tuple[int, float, float, float]] = []
    skip_next = False

    for trans_idx in range(len(adj_ssims)):
        if skip_next:
            skip_next = False
            continue
        frame_idx = trans_idx + 1
        s_val = adj_ssims[trans_idx]
        l_delta = luma_deltas[trans_idx]
        mad = roi_mads[trans_idx]

        local_drop = (median_ssim - s_val) > 0.16 and s_val < 0.86
        is_anomaly = (
            s_val < eff_major_ssim
            or l_delta > luma_jump_major
            or mad > 0.15
            or local_drop
        )
        if not is_anomaly:
            continue

        # Check if frame_idx is an isolated flash (low SSIM on both sides, but neighbors match)
        if frame_idx + 1 < n:
            next_s = adj_ssims[trans_idx + 1]
            next_l = luma_deltas[trans_idx + 1]
            if next_s < 0.86 or next_l > luma_jump_major:
                bridge_ssim = compute_ssim(lumas[frame_idx - 1], lumas[frame_idx + 1])
                if bridge_ssim > max(s_val, next_s) + 0.12 and bridge_ssim >= 0.85:
                    # Single-frame flash/morph at frame_idx; don't double-report recovery frame_idx+1
                    skip_next = True

        spike_frame_indices.append((frame_idx, s_val, l_delta, mad))

    defects: list[Defect] = []
    flicker_times: list[float] = []

    for frame_idx, s_val, l_delta, mad in spike_frame_indices:
        frame = frames[frame_idx]
        flicker_times.append(round(frame.timestamp_sec, 3))
        is_critical = (
            s_val < critical_ssim_threshold
            or l_delta > luma_jump_critical
            or mad > 0.25
        )
        defects.append(
            Defect(
                defect_id="def_temporal_placeholder",
                category=DefectCategory.TEMPORAL_FLICKER,
                severity=Severity.CRITICAL if is_critical else Severity.MAJOR,
                hard_fail=is_critical,
                source=DefectSource.DETERMINISTIC_CV,
                timestamp_sec=frame.timestamp_sec,
                frame_index=frame.frame_index,
                bbox_norm=(0.0, 0.0, 1.0, 1.0),
                evidence_frame_path=str(frame.file_path),
                reference_asset_id=None,
                expected=f"Smooth adjacent frame transition (SSIM >= {eff_major_ssim:.2f}, luma delta <= {luma_jump_major:.2f})",
                observed=(
                    f"Temporal flicker/flash spike at t={frame.timestamp_sec:.2f}s "
                    f"(SSIM={s_val:.3f}, luma_delta={l_delta:.3f}, roi_mad={mad:.3f})"
                ),
                root_cause_hypothesis=(
                    "Sudden mid-clip flash, luminance jump, or diffusion morph instability "
                    "between adjacent frames."
                ),
                recommended_repair_level=RepairLevel.L3_TEMPORAL_ANCHOR_TIGHTEN,
                confidence=0.96,
            )
        )

    min_ssim = round(min(adj_ssims), 4)
    mean_ssim = round(float(np.mean(adj_ssims)), 4)
    temporal_passed = len(defects) == 0

    if temporal_passed:
        if mean_ssim >= 0.95 and min_ssim >= 0.90:
            temporal_score = 99.2 + 0.8 * min(1.0, (mean_ssim - 0.95) / 0.05)
        elif mean_ssim >= 0.85:
            temporal_score = 96.0 + 3.2 * ((mean_ssim - 0.85) / 0.10)
        else:
            temporal_score = max(80.0, mean_ssim * 100.0)
    else:
        temporal_score = max(
            0.0, min(75.0, min_ssim * 90.0) - 8.0 * max(0, len(flicker_times) - 1)
        )

    return TemporalCheckResult(
        metrics=TemporalMetrics(
            frames_analyzed=n,
            min_adjacent_ssim=min_ssim,
            mean_adjacent_ssim=mean_ssim,
            flicker_spikes_sec=flicker_times,
            temporal_passed=temporal_passed,
        ),
        defects=defects,
        per_frame_ssim_prev=per_frame_ssim,
        temporal_score=round(float(np.clip(temporal_score, 0.0, 100.0)), 3),
    )


__all__ = [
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
]
