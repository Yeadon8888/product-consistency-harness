"""An optional, reviewed group of product masters. No filename guessing in this mode."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pydantic import Field

from ..models import (
    ProductBible, Rigidity, ShotPlan, StrictModel, StructuralFeature, ViewRole, ZoneOwnership,
    utc_now,
)
from .reference_pack import compute_file_sha256, compute_manifest_sha256, discover_image_files


class ProductTruth(StrictModel):
    photo_roles: dict[str, ViewRole] = Field(min_length=1)
    required_views: list[ViewRole] = Field(min_length=1)
    structure: list[StructuralFeature] = Field(min_length=1)
    zone_ownership: ZoneOwnership
    rigidity: Rigidity
    forbidden: list[str] = Field(default_factory=list)
    trim_color_lock: dict[str, str] = Field(default_factory=dict)
    identity_reference: str | None = None
    visible_brand: bool = True


def _snapshot(directory: Path) -> tuple[ProductTruth, dict]:
    if (directory / "role_manifest.json").exists():
        raise ValueError("Use product_truth.json as the only role manifest for reviewed masters.")
    card = directory / "product_truth.json"
    truth = ProductTruth.model_validate_json(card.read_bytes())
    photos = discover_image_files(directory)
    if set(truth.photo_roles) != {p.name for p in photos}:
        raise ValueError("Every master must be present and explicitly listed in photo_roles.")
    roles = set(truth.photo_roles.values())
    if roles.intersection({ViewRole.CANONICAL_SHEET, ViewRole.ALPHA_CUTOUT}):
        raise ValueError("Generated artifacts cannot be input masters.")
    missing = {ViewRole.FRONT, *truth.required_views} - roles
    if missing:
        raise ValueError(f"Missing required masters: {sorted(missing)}")
    if truth.identity_reference is not None:
        if truth.photo_roles.get(truth.identity_reference) != ViewRole.IN_USE:
            raise ValueError("identity_reference must name an approved in_use image.")
    if set(truth.zone_ownership.front_only) & set(truth.zone_ownership.back_only):
        raise ValueError("A feature cannot be both front_only and back_only.")
    return truth, {
        "truth_sha256": compute_file_sha256(card),
        "masters": {p.name: compute_file_sha256(p) for p in photos},
    }


def lock_masters(directory: Path, reviewed_by: str) -> Path:
    """Record an explicit joint review. Extraction never grants approval automatically."""
    if not reviewed_by.strip():
        raise ValueError("A reviewer is required.")
    _, snapshot = _snapshot(directory)
    for name in snapshot["masters"]:
        with Image.open(directory / name) as image:
            image.verify()
    snapshot.update(reviewed_by=reviewed_by.strip(), reviewed_at=utc_now().isoformat())
    path = directory / "masters.lock.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def read_masters(directory: Path) -> tuple[ProductTruth | None, str | None]:
    lock = directory / "masters.lock.json"
    if not (directory / "product_truth.json").exists() and not lock.exists():
        return None, None
    if not lock.is_file() or not (directory / "product_truth.json").is_file():
        raise ValueError("Reviewed assets require product_truth.json and masters.lock.json.")
    truth, current = _snapshot(directory)
    saved = json.loads(lock.read_text(encoding="utf-8"))
    if not saved.get("reviewed_by") or any(saved.get(k) != v for k, v in current.items()):
        raise ValueError("Master group or facts changed. Review the entire group and lock again.")
    return truth, compute_file_sha256(lock)


def verify_sources(bible: ProductBible, plan: ShotPlan | None = None) -> None:
    """Reject stale inputs before reuse, including a fresh lock paired with an old plan."""
    digest = compute_manifest_sha256(bible.assets, bible.invariants)
    if digest != bible.canonical_pack.manifest_sha256 or (
        plan and (plan.bible_manifest_sha256 != digest or plan.product_id != bible.product_id)
    ):
        raise ValueError("Product Bible or plan is stale. Rebuild from reviewed masters.")
    lock = bible.metadata.get("master_lock_sha256")
    if plan and plan.metadata.get("master_lock_sha256") != lock:
        raise ValueError("Plan belongs to another master review.")
    if directory := bible.metadata.get("source_assets_dir"):
        card, current = read_masters(Path(directory))
        if card and (card.identity_reference != bible.metadata.get("identity_reference")
                     or card.visible_brand != bible.metadata.get("visible_brand")):
            raise ValueError("Product identity or visibility changed after approval.")
        if current != lock:
            raise ValueError("Master approval changed. Rebuild the Bible and plan.")
    elif lock:
        raise ValueError("Missing reviewed source directory.")
    for asset in bible.assets:
        path = Path(asset.file_path)
        if not path.is_file() or compute_file_sha256(path) != asset.sha256:
            raise ValueError(f"Missing or changed asset: {asset.asset_id}. Rebuild the Bible and plan.")
