"""Canonical asset ingestion, view-role classification, SHA-256 manifests,
multi-view reference sheet synthesis, and clean alpha cutout generation (¥0).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from consistency_harness.models import (
    ProductAsset,
    ProductInvariants,
    ViewRole,
)

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
)

# Priority order for role classification from filenames (more specific first).
_ROLE_PATTERNS: tuple[tuple[ViewRole, tuple[str, ...]], ...] = (
    (ViewRole.CANONICAL_SHEET, ("canonical_sheet", "multiview", "multi_view", "ref_sheet", "sheet")),
    (ViewRole.ALPHA_CUTOUT, ("alpha_cutout", "cutout", "nobg", "no_bg", "transparent", "抠图")),
    (ViewRole.LOGO_CLOSEUP, ("logo_closeup", "logo", "brandmark", "wordmark", "商标", "标志", "标识")),
    (ViewRole.SIDE_LEFT, ("side_left", "left_side", "left_profile", "left", "左侧", "左面")),
    (ViewRole.SIDE_RIGHT, ("side_right", "right_side", "right_profile", "right", "右侧", "右面")),
    (ViewRole.THREE_QUARTER, ("three_quarter", "3_4", "34view", "45deg", "angle", "斜角", "半侧")),
    (ViewRole.BACK, ("back", "rear", "behind", "ingredient", "背面", "后面", "反面", "成分")),
    (ViewRole.TOP, ("top", "overhead", "cap", "lid", "俯视", "顶部", "顶面")),
    (ViewRole.BOTTOM, ("bottom", "base", "underside", "底部", "底面")),
    (ViewRole.PACKAGING, ("packaging", "package", "box", "carton", "外盒", "包装", "礼盒")),
    (ViewRole.IN_USE, ("in_use", "inuse", "hand", "lifestyle", "model", "ugc", "上手", "场景", "使用")),
    (ViewRole.DETAIL, ("detail", "closeup", "close_up", "macro", "texture", "细节", "特写", "微距")),
    (ViewRole.FRONT, ("front", "hero", "main", "packshot", "正面", "主图", "正视图")),
)

_CANONICAL_PANEL_ORDER: tuple[ViewRole, ...] = (
    ViewRole.FRONT,
    ViewRole.BACK,
    ViewRole.SIDE_LEFT,
    ViewRole.SIDE_RIGHT,
    ViewRole.THREE_QUARTER,
    ViewRole.LOGO_CLOSEUP,
    ViewRole.DETAIL,
    ViewRole.TOP,
    ViewRole.BOTTOM,
    ViewRole.PACKAGING,
    ViewRole.IN_USE,
)


def compute_file_sha256(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_manifest_sha256(
    assets: Iterable[ProductAsset],
    invariants: ProductInvariants,
) -> str:
    """Compute deterministic SHA-256 over ordered asset digests and product invariants."""
    ordered_assets = sorted(
        (
            {
                "asset_id": a.asset_id,
                "role": a.role.value,
                "sha256": a.sha256,
                "width": a.width,
                "height": a.height,
            }
            for a in assets
        ),
        key=lambda item: (item["asset_id"], item["sha256"]),
    )
    payload = {
        "assets": ordered_assets,
        "invariants": invariants.model_dump(mode="json"),
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_asset_id(role: ViewRole, index: int = 1, stem: str = "") -> str:
    """Create a schema-valid AssetId matching `^asset_[a-z0-9_-]{1,48}$`."""
    clean_stem = re.sub(r"[^a-z0-9_-]+", "_", stem.lower()).strip("_-")
    if index == 1 and (not clean_stem or clean_stem == role.value):
        raw = f"asset_{role.value}"
    elif clean_stem:
        raw = f"asset_{role.value}_{clean_stem}"
    else:
        raw = f"asset_{role.value}_{index:02d}"
    return raw[:54]


def classify_view_role(
    file_path: Path | str,
    role_manifest: dict[str, str] | None = None,
) -> ViewRole:
    """Classify an image's product `ViewRole` from optional manifest or filename."""
    path = Path(file_path)
    if role_manifest:
        for key in (path.name, path.stem, path.name.lower(), path.stem.lower()):
            if key in role_manifest:
                return ViewRole(str(role_manifest[key]).strip().lower())

    stem_lower = path.stem.lower()
    normalized = re.sub(r"[\s\-]+", "_", stem_lower)
    tokens = set(re.split(r"[_\W]+", normalized))

    for role, keywords in _ROLE_PATTERNS:
        for kw in keywords:
            if kw in tokens or kw in normalized:
                return role

    # Fallback for generic "side" without left/right qualifier
    if "side" in tokens or "侧面" in normalized:
        return ViewRole.SIDE_LEFT

    return ViewRole.DETAIL


def inspect_image_asset(
    file_path: Path | str,
    role: ViewRole,
    *,
    asset_id: str | None = None,
    is_canonical_generated: bool = False,
    notes: str = "",
) -> ProductAsset:
    """Read image metadata + SHA-256 and build a schema-valid `ProductAsset`."""
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Product asset file not found: {path}")

    with Image.open(path) as img:
        width, height = img.size
        has_alpha = _image_has_meaningful_alpha(img)

    digest = compute_file_sha256(path)
    aid = asset_id or make_asset_id(role, stem=path.stem)
    return ProductAsset(
        asset_id=aid,
        role=role,
        file_path=str(path),
        sha256=digest,
        width=width,
        height=height,
        aspect_ratio=round(width / max(height, 1), 6),
        has_alpha=has_alpha,
        is_canonical_generated=is_canonical_generated,
        notes=notes,
    )


def _image_has_meaningful_alpha(img: Image.Image) -> bool:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        alpha = np.asarray(img.convert("RGBA"))[:, :, 3]
        return bool(np.any(alpha < 245))
    return False


def _flood_exterior_background(bg_candidate: np.ndarray) -> np.ndarray:
    """Pure-NumPy border-connected exterior background flood-fill.

    Propagates exterior background connectivity across full horizontal and
    vertical `bg_candidate` runs until fixed point so interior bright labels
    and specular highlights inside the product silhouette stay foreground.
    """
    h, w = bg_candidate.shape
    ext = np.zeros((h, w), dtype=bool)
    ext[0, :] = bg_candidate[0, :]
    ext[-1, :] = bg_candidate[-1, :]
    ext[:, 0] |= bg_candidate[:, 0]
    ext[:, -1] |= bg_candidate[:, -1]

    if not np.any(ext):
        return ext

    while True:
        prev_count = int(ext.sum())
        for axis in (1, 0):
            b = bg_candidate if axis == 1 else bg_candidate.T
            e = ext if axis == 1 else ext.T
            seg = np.cumsum(~b, axis=1, dtype=np.int64)
            row_offsets = np.arange(b.shape[0], dtype=np.int64)[:, None] * (b.shape[1] + 1)
            seg_flat = (seg + row_offsets).ravel()
            active_segs = seg_flat[e.ravel()]
            if active_segs.size == 0:
                continue
            max_seg = int(seg_flat[-1])
            active = np.bincount(active_segs, minlength=max_seg + 1) > 0
            e[:] = b & active[seg_flat].reshape(b.shape)
        if int(ext.sum()) == prev_count:
            break
    return ext


def extract_foreground_mask(
    img: Image.Image,
    *,
    bg_threshold: float = 24.0,
) -> np.ndarray:
    """Extract a boolean foreground mask (H, W) in pure numpy + Pillow.

    Uses existing transparency when present; otherwise estimates studio border
    background color and flood-fills exterior background from the border so
    bright interior labels/highlights stay intact inside the product silhouette.
    """
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    h, w, _ = arr.shape

    alpha = arr[:, :, 3]
    if np.any(alpha < 245) and np.any(alpha > 200):
        mask = alpha > 128
        if mask.mean() >= 0.005:
            return mask

    rgb = arr[:, :, :3].astype(np.float32)
    border_strip = max(2, min(8, min(h, w) // 20))
    border_pixels = np.concatenate(
        [
            rgb[:border_strip, :, :].reshape(-1, 3),
            rgb[-border_strip:, :, :].reshape(-1, 3),
            rgb[:, :border_strip, :].reshape(-1, 3),
            rgb[:, -border_strip:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(border_pixels, axis=0)

    dist = np.linalg.norm(rgb - bg_rgb, axis=-1)
    bg_candidate = dist <= bg_threshold

    exterior_bg = _flood_exterior_background(bg_candidate)
    mask = ~exterior_bg

    # Guard degenerate full-bleed photos where borders are part of foreground
    fg_ratio = float(mask.mean())
    if fg_ratio < 0.005 or fg_ratio > 0.995:
        fallback = dist > max(bg_threshold * 0.6, 12.0)
        if 0.005 <= float(fallback.mean()) <= 0.995:
            return fallback
        margin_y = max(1, int(h * 0.12))
        margin_x = max(1, int(w * 0.12))
        center_mask = np.zeros((h, w), dtype=bool)
        center_mask[margin_y : h - margin_y, margin_x : w - margin_x] = True
        return center_mask

    return mask


def compute_foreground_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Return tight foreground bounding box `(x0, y0, x1, y1)` inclusive."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or len(ys) == 0:
        h, w = mask.shape
        return (0, 0, max(w - 1, 0), max(h - 1, 0))
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def build_alpha_cutout(
    hero_front_path: Path | str,
    output_path: Path | str,
    *,
    bg_threshold: float = 24.0,
) -> ProductAsset:
    """Create a transparent RGBA foreground cutout PNG from the hero front photo."""
    src = Path(hero_front_path).resolve()
    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as img:
        rgba = img.convert("RGBA")
        mask = extract_foreground_mask(rgba, bg_threshold=bg_threshold)
        arr = np.asarray(rgba, dtype=np.uint8).copy()
        arr[:, :, 3] = np.where(mask, 255, 0).astype(np.uint8)
        # Zero RGB on fully transparent pixels for clean compositing
        arr[~mask, :3] = 0
        out_img = Image.fromarray(arr, mode="RGBA")
        out_img.save(dst, format="PNG")

    return inspect_image_asset(
        dst,
        role=ViewRole.ALPHA_CUTOUT,
        asset_id="asset_alpha_cutout",
        is_canonical_generated=True,
        notes=f"Deterministic foreground alpha cutout derived from {src.name}",
    )


def _load_label_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_canonical_sheet(
    assets: list[ProductAsset],
    output_path: Path | str,
    *,
    product_name: str = "",
    brand_name: str = "",
    cell_size: tuple[int, int] = (480, 480),
) -> ProductAsset:
    """Build a crisp studio-labeled multi-view canonical reference grid PNG."""
    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Order source assets deterministically by canonical role priority
    source_assets = [
        a
        for a in assets
        if a.role not in (ViewRole.CANONICAL_SHEET, ViewRole.ALPHA_CUTOUT)
        and Path(a.file_path).is_file()
    ]
    order_map = {role: idx for idx, role in enumerate(_CANONICAL_PANEL_ORDER)}
    source_assets.sort(key=lambda a: (order_map.get(a.role, 99), a.asset_id))
    selected = source_assets[:6]
    if not selected:
        raise ValueError("Cannot build canonical_sheet.png without at least one readable source asset")

    n = len(selected)
    cols = 1 if n == 1 else (2 if n <= 4 else 3)
    rows = (n + cols - 1) // cols

    cell_w, cell_h = cell_size
    pad = 24
    header_h = 64
    label_h = 38

    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = header_h + rows * (cell_h + label_h) + (rows + 1) * pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 246, 248))
    draw = ImageDraw.Draw(canvas)

    # Top title banner
    draw.rectangle([(0, 0), (canvas_w, header_h)], fill=(20, 26, 36))
    title_font = _load_label_font(22)
    cell_font = _load_label_font(16)
    banner_title = "CANONICAL PRODUCT REFERENCE SHEET"
    if brand_name or product_name:
        banner_title = f"{banner_title}  |  {brand_name} {product_name}".strip()
    draw.text((pad, 20), banner_title, fill=(248, 250, 252), font=title_font)

    for idx, asset in enumerate(selected):
        row = idx // cols
        col = idx % cols
        x0 = pad + col * (cell_w + pad)
        y0 = header_h + pad + row * (cell_h + label_h + pad)

        # Card container
        draw.rectangle(
            [(x0, y0), (x0 + cell_w, y0 + cell_h + label_h)],
            fill=(255, 255, 255),
            outline=(208, 214, 224),
            width=2,
        )
        # Panel role header
        draw.rectangle(
            [(x0, y0), (x0 + cell_w, y0 + label_h)],
            fill=(35, 44, 59),
        )
        label = f"[{idx + 1}] {asset.role.value.upper()}  ({asset.asset_id})"
        draw.text((x0 + 12, y0 + 10), label, fill=(248, 250, 252), font=cell_font)

        with Image.open(asset.file_path) as raw_img:
            rgb_img = Image.new("RGB", raw_img.size, (255, 255, 255))
            if raw_img.mode in ("RGBA", "LA"):
                rgb_img.paste(raw_img, mask=raw_img.split()[-1])
            else:
                rgb_img = raw_img.convert("RGB")
            fitted = ImageOps.contain(rgb_img, (cell_w - 24, cell_h - 24), Image.Resampling.LANCZOS)
            paste_x = x0 + (cell_w - fitted.width) // 2
            paste_y = y0 + label_h + (cell_h - fitted.height) // 2
            canvas.paste(fitted, (paste_x, paste_y))

    canvas.save(dst, format="PNG")
    return inspect_image_asset(
        dst,
        role=ViewRole.CANONICAL_SHEET,
        asset_id="asset_canonical_sheet",
        is_canonical_generated=True,
        notes=f"Canonical {cols}x{rows} multi-view sheet covering {n} reference views",
    )


def discover_image_files(assets_dir: Path | str) -> list[Path]:
    """Return sorted list of supported image files inside a directory."""
    directory = Path(assets_dir).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Assets directory not found: {directory}")
    files = [
        p
        for p in sorted(directory.iterdir())
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    return files


__all__ = [
    "SUPPORTED_IMAGE_EXTENSIONS",
    "compute_file_sha256",
    "compute_manifest_sha256",
    "make_asset_id",
    "classify_view_role",
    "inspect_image_asset",
    "extract_foreground_mask",
    "compute_foreground_bbox",
    "build_alpha_cutout",
    "build_canonical_sheet",
    "discover_image_files",
]
