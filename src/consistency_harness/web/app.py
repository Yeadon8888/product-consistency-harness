"""Read-only local dashboard. All production and repair actions belong to the agent CLI."""
from __future__ import annotations

import mimetypes
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from consistency_harness.cli import collect_doctor_report
from consistency_harness.config import HarnessPaths
from consistency_harness.methodology import load_methodology
from consistency_harness.models import ShotStatus
from consistency_harness.reporting.progress import progress
from consistency_harness.reporting.html_report import (
    ReportBundle,
    _aggregate_dimension_scores,
    _compute_overall_score,
    _compute_run_passed,
    load_run_bundle,
    render_html_report,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

_SAFE_RUN_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,80}$")
_SAFE_ASSET_ID_RE = re.compile(r"^asset_[a-z0-9_-]{1,48}$")


def _resolve_run_dir(runs_dir: Path, run_id: str, *, must_exist: bool = True) -> Path:
    if (
        not run_id
        or "/" in run_id
        or "\\" in run_id
        or ".." in run_id
        or "\x00" in run_id
        or not _SAFE_RUN_ID_RE.match(run_id)
    ):
        raise HTTPException(status_code=403, detail=f"Invalid run_id: {run_id!r}")

    base = runs_dir.resolve()
    target = (base / run_id).resolve()
    if not target.is_relative_to(base) or target == base:
        raise HTTPException(status_code=403, detail="Run path escapes runs_dir.")
    if (base / run_id).is_symlink():
        raise HTTPException(status_code=403, detail="Run symlink blocked.")
    if must_exist and (not target.is_dir() or not any(
        (target / name).is_file()
        for name in ("iteration_state.json", "product_bible.json", "bible/product_bible.json")
    )):
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return target


def _safe_file_url(run_id: str, run_dir: Path, raw_path: str | None) -> str | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    resolved = p.resolve() if p.is_file() else (run_dir / p).resolve()
    if not resolved.is_file():
        return None
    base = run_dir.resolve()
    if resolved.is_relative_to(base):
        rel = resolved.relative_to(base).as_posix()
        return f"/api/runs/{quote(run_id, safe='')}/files/{quote(rel, safe='/')}"
    return None


def _compute_pipeline_stages(bundle: ReportBundle, run_dir: Path) -> list[dict[str, Any]]:
    bible_ok = bundle.bible is not None and bundle.bible.gate_g1_status.passed
    plan_ok = bundle.shot_plan is not None
    state = bundle.iteration_state
    shots = state.shots if state else []

    any_kf = any(bool(s.keyframe_gate_history) for s in shots)
    any_cand = any(bool(s.candidates) for s in shots)
    any_audit = bool(bundle.candidate_audits) or bundle.final_audit is not None
    any_repair = any(bool(s.repair_history) for s in shots)
    all_passed = bool(shots) and all(s.status == ShotStatus.PASSED for s in shots)
    any_escalated = any(s.status in (ShotStatus.ESCALATED, ShotStatus.FAILED) for s in shots)
    assembled = bool(state and state.assembly and state.assembly.passed
                     and _safe_file_url(run_dir.name, run_dir, state.assembly.assembled_video_path))

    def _st(done: bool, escalated: bool = False, skipped: bool = False) -> str:
        if escalated:
            return "escalated"
        if done:
            return "done"
        if skipped:
            return "skipped"
        return "pending"

    dry_run = bool(state and state.config.dry_run)
    return [
        {
            "id": "S1",
            "name": "Product Bible & G1 Lock",
            "name_zh": "产品圣经与G1门禁",
            "status": _st(bible_ok, escalated=(bundle.bible is not None and not bible_ok)),
            "detail": f"{len(bundle.bible.assets)} assets locked" if bundle.bible else "Not extracted",
        },
        {
            "id": "S2",
            "name": "Script-to-Shot Planner",
            "name_zh": "风险分层分镜规划",
            "status": _st(plan_ok),
            "detail": f"{len(bundle.shot_plan.shots)} atomic shots" if bundle.shot_plan else "Not planned",
        },
        {
            "id": "S3",
            "name": "Keyframe Anchor Gate",
            "name_zh": "首尾帧锚点门禁",
            "status": _st(any_kf or any_cand, skipped=dry_run),
            "detail": "Pre-video anchor filter" if (any_kf or any_cand) else ("Dry run" if dry_run else "Pending"),
        },
        {
            "id": "S4",
            "name": "Multi-Provider Video Engine",
            "name_zh": "多引擎视频生成",
            "status": _st(any_cand, skipped=dry_run),
            "detail": f"{sum(len(s.candidates) for s in shots)} candidate clip(s)" if any_cand else ("Dry run" if dry_run else "Pending"),
        },
        {
            "id": "S5",
            "name": "99% Multi-Layer Inspector",
            "name_zh": "多层99%质检门禁",
            "status": _st(any_audit, escalated=any_escalated, skipped=dry_run),
            "detail": f"{len(bundle.candidate_audits)} audit report(s)" if any_audit else ("Dry run" if dry_run else "Pending"),
        },
        {
            "id": "S6",
            "name": "Closed-Loop Self-Iteration",
            "name_zh": "L1-L5闭环自迭代",
            "status": _st(all_passed or any_repair, escalated=any_escalated, skipped=dry_run),
            "detail": (
                f"{sum(len(s.repair_history) for s in shots)} repair(s) applied"
                if any_repair
                else ("Passed first try" if all_passed else ("Dry run" if dry_run else "Pending"))
            ),
        },
        {
            "id": "S7",
            "name": "Assembly & Visual Report",
            "name_zh": "终版合成与可视化报告",
            "status": _st(assembled, escalated=(any_escalated and not assembled), skipped=dry_run),
            "detail": "MP4 ready" if assembled else ("Dry run" if dry_run else "Pending"),
        },
    ]


def _build_run_summary(run_id: str, run_dir: Path) -> dict[str, Any]:
    bundle = load_run_bundle(run_dir, include_candidates=False)
    passed, status_label = _compute_run_passed(bundle)
    overall_score = _compute_overall_score(bundle)
    state = bundle.iteration_state
    bible = bundle.bible

    shots = state.shots if state else []
    passed_shots = sum(1 for s in shots if s.status == ShotStatus.PASSED)
    escalated_shots = sum(
        1 for s in shots if s.status in (ShotStatus.ESCALATED, ShotStatus.FAILED)
    )
    total_attempts = sum(len(s.candidates) for s in shots)

    mtime_iso = datetime.fromtimestamp(run_dir.stat().st_mtime, tz=timezone.utc).isoformat()
    return {
        "run_id": state.run_id if state else run_id,
        "dir_name": run_id,
        "progress": progress(bundle),
        "product_id": bible.product_id if bible else (state.product_id if state else "unknown"),
        "product_name": bible.product_name if bible else run_id,
        "brand_name": bible.brand_name if bible else "",
        "status": status_label,
        "passed": passed,
        "overall_score": overall_score,
        "target_score": state.config.target_score if state else 99.0,
        "shot_count": len(shots),
        "passed_shots": passed_shots,
        "escalated_shots": escalated_shots,
        "total_attempts": total_attempts,
        "spent_cny": state.budget.spent_cny if state else 0.0,
        "budget_cap_cny": state.config.max_total_spend_cny if state else 0.0,
        "started_at": state.started_at.isoformat() if state else mtime_iso,
        "updated_at": state.updated_at.isoformat() if state else mtime_iso,
        "finished_at": state.finished_at.isoformat() if (state and state.finished_at) else None,
        "has_final_video": bool(
            state and state.assembly and state.assembly.assembled_video_path
        ),
        "has_html_report": (run_dir / "audit_report.html").is_file(),
    }


def _build_run_detail(run_id: str, run_dir: Path) -> dict[str, Any]:
    bundle = load_run_bundle(run_dir)
    passed, status_label = _compute_run_passed(bundle)
    overall_score = _compute_overall_score(bundle)
    dim_scores = _aggregate_dimension_scores(bundle)
    state = bundle.iteration_state

    # Media URLs for frontend rendering
    bible_asset_urls: dict[str, str] = {}
    if bundle.bible is not None:
        for asset in bundle.bible.assets:
            bible_asset_urls[asset.asset_id] = (
                f"/api/runs/{quote(run_id, safe='')}/bible-assets/{quote(asset.asset_id, safe='')}"
            )

    cand_media: dict[str, dict[str, Any]] = {}
    if state is not None:
        for s in state.shots:
            for c in s.candidates:
                audit = bundle.candidate_audits.get(c.candidate_id)
                frames_map: dict[str, str] = {}
                if audit is not None:
                    for fr in audit.sampled_frames:
                        f_url = _safe_file_url(run_id, run_dir, fr.file_path)
                        if f_url:
                            frames_map[str(fr.frame_index)] = f_url
                cand_media[c.candidate_id] = {
                    "video_url": _safe_file_url(run_id, run_dir, c.video_path),
                    "start_keyframe_url": _safe_file_url(run_id, run_dir, c.start_keyframe_path),
                    "end_keyframe_url": _safe_file_url(run_id, run_dir, c.end_keyframe_path),
                    "contact_sheet_url": _safe_file_url(
                        run_id,
                        run_dir,
                        audit.contact_sheet_path if audit else None,
                    ),
                    "frames": frames_map,
                }

    final_video_url = (
        _safe_file_url(run_id, run_dir, state.assembly.assembled_video_path)
        if (state and state.assembly)
        else None
    )

    return {
        "run_id": run_id,
        "status": status_label,
        "passed": passed,
        "overall_score": overall_score,
        "target_score": state.config.target_score if state else 99.0,
        "progress": progress(bundle),
        "report_url": f"/api/runs/{quote(run_id, safe='')}/report.html",
        "final_video_url": final_video_url,
        "pipeline_stages": _compute_pipeline_stages(bundle, run_dir),
        "dimension_scores": dim_scores.model_dump(mode="json") if dim_scores else None,
        "bible": bundle.bible.model_dump(mode="json") if bundle.bible else None,
        "shot_plan": bundle.shot_plan.model_dump(mode="json") if bundle.shot_plan else None,
        "iteration_state": state.model_dump(mode="json") if state else None,
        "final_audit": bundle.final_audit.model_dump(mode="json") if bundle.final_audit else None,
        "candidate_audits": {
            cid: rep.model_dump(mode="json")
            for cid, rep in bundle.candidate_audits.items()
        },
        "media_urls": {
            "bible_assets": bible_asset_urls,
            "final_video": final_video_url,
            "candidates": cand_media,
        },
    }


def create_app(runs_dir: Path | None = None) -> FastAPI:
    """Serve persisted run data without loading credentials or starting a producer."""
    base_runs_dir = (
        Path(runs_dir).resolve()
        if runs_dir is not None
        else HarnessPaths.from_root().runs_dir.resolve()
    )

    app = FastAPI(
        title="Product Consistency Dashboard",
        version="0.1.0",
        docs_url=None, redoc_url=None, openapi_url=None,
    )
    app.state.runs_dir = base_runs_dir

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=500, detail="Dashboard static index.html missing.")
        return HTMLResponse(
            content=index_file.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/doctor")
    def api_doctor(strict: bool = False) -> dict[str, Any]:
        return collect_doctor_report(runs_dir=base_runs_dir, strict_base_stack=strict)

    @app.get("/api/methodology")
    def api_methodology() -> dict[str, Any]:
        store = load_methodology()
        rules = store.all_rules()
        return {
            "loaded_from_file": store.loaded_from_file,
            "source_path": str(store.source_path) if store.source_path else None,
            "rule_count": len(rules),
            "rules": [r.model_dump(mode="json") for r in rules],
        }

    @app.get("/api/runs")
    def api_list_runs() -> dict[str, Any]:
        summaries: list[dict[str, Any]] = []
        if base_runs_dir.is_dir():
            for child in base_runs_dir.iterdir():
                if not child.is_dir() or child.is_symlink() or not _SAFE_RUN_ID_RE.fullmatch(child.name):
                    continue
                if not (
                    (child / "iteration_state.json").is_file()
                    or (child / "product_bible.json").is_file()
                    or (child / "bible" / "product_bible.json").is_file()
                ):
                    continue
                try:
                    summaries.append(_build_run_summary(child.name, child))
                except Exception:
                    continue
        summaries.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
        return {
            "runs_dir": str(base_runs_dir),
            "count": len(summaries),
            "runs": summaries,
        }

    @app.get("/api/runs/{run_id}")
    def api_get_run(run_id: str) -> dict[str, Any]:
        run_dir = _resolve_run_dir(base_runs_dir, run_id, must_exist=True)
        return _build_run_detail(run_id, run_dir)

    @app.get("/api/runs/{run_id}/report.html", response_class=HTMLResponse)
    def api_get_run_report_html(run_id: str) -> HTMLResponse:
        run_dir = _resolve_run_dir(base_runs_dir, run_id, must_exist=True)
        bundle = load_run_bundle(run_dir)
        html_doc = render_html_report(
            bundle,
            embed_images=True,
            asset_url_prefix=f"/api/runs/{quote(run_id, safe='')}/files/",
        )
        return HTMLResponse(content=html_doc, headers={"Cache-Control": "no-cache"})

    @app.get("/api/runs/{run_id}/bible-assets/{asset_id}")
    def api_get_bible_asset(run_id: str, asset_id: str) -> FileResponse:
        run_dir = _resolve_run_dir(base_runs_dir, run_id, must_exist=True)
        if not _SAFE_ASSET_ID_RE.match(asset_id):
            raise HTTPException(status_code=403, detail=f"Invalid asset_id: {asset_id!r}")
        bundle = load_run_bundle(run_dir)
        if bundle.bible is None:
            raise HTTPException(status_code=404, detail="ProductBible not found for run.")
        asset = bundle.bible.get_asset(asset_id)
        if asset is None:
            raise HTTPException(status_code=404, detail=f"Asset not found: {asset_id}")
        target = Path(asset.file_path).resolve()
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Registered asset file missing on disk.")
        media_type, _ = mimetypes.guess_type(str(target))
        if not media_type or not (media_type.startswith(("image/", "video/", "audio/"))
                                  or media_type == "application/json") or media_type == "image/svg+xml":
            raise HTTPException(status_code=403, detail="Unsupported artifact type.")
        return FileResponse(target, media_type=media_type)

    @app.get("/api/runs/{run_id}/files/{file_path:path}")
    def api_get_run_file(run_id: str, file_path: str, request: Request) -> FileResponse:
        run_dir = _resolve_run_dir(base_runs_dir, run_id, must_exist=True)

        # Defense-in-depth against encoded or raw traversal attempts
        raw_path = unquote(request.scope.get("raw_path", b"").decode("latin-1"))
        decoded_sub = unquote(file_path)
        for check_str in (file_path, decoded_sub, raw_path):
            if "\x00" in check_str or "\\" in check_str:
                raise HTTPException(status_code=403, detail="Path traversal blocked.")
            segments = check_str.split("/")
            if ".." in segments:
                raise HTTPException(status_code=403, detail="Path traversal blocked.")
        if decoded_sub.startswith("/"):
            raise HTTPException(status_code=403, detail="Absolute file path blocked.")

        if any(part.startswith(".") for part in Path(decoded_sub).parts):
            raise HTTPException(status_code=403, detail="Hidden files are private.")
        target = (run_dir / decoded_sub).resolve()
        if not target.is_relative_to(run_dir) or target == run_dir:
            raise HTTPException(status_code=403, detail="Path traversal blocked.")
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"File not found: {file_path}")

        media_type, _ = mimetypes.guess_type(str(target))
        if not media_type or not (media_type.startswith(("image/", "video/", "audio/"))
                                  or media_type == "application/json") or media_type == "image/svg+xml":
            raise HTTPException(status_code=403, detail="Unsupported artifact type.")
        return FileResponse(target, media_type=media_type)

    return app
