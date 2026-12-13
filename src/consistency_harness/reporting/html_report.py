"""Stage 7: Self-Contained Visual HTML Audit & Consistency Diff Report Generator.

Builds `audit_report.html` from `product_bible.json`, `shot_plan.json`,
`iteration_state.json`, and per-candidate `audit_report.json` files.

Security invariant:
- Every untrusted / user-supplied / OCR / VLM / prompt string is escaped via
  `html.escape(..., quote=True)` before emission.
- Hex colors used in CSS styles are strictly validated against `^#[0-9A-Fa-f]{6}$`.
"""

from __future__ import annotations

import base64
import difflib
import html
import io
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from PIL import Image, UnidentifiedImageError

from consistency_harness.models import (
    AuditReport,
    CandidateRecord,
    Defect,
    DimensionScore,
    DimensionScores,
    IterationState,
    ProductBible,
    RunStatus,
    SampledFrameRecord,
    Severity,
    ShotIterationState,
    ShotPlan,
    ShotSpec,
    ShotStatus,
)
from consistency_harness.schema_utils import dump_validated_json

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _esc(value: Any) -> str:
    """Safely HTML-escape any value for element text or attribute context."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def _safe_hex(value: str | None, fallback: str = "#64748B") -> str:
    if value and _HEX_RE.match(value.strip()):
        return value.strip().upper()
    return fallback


def _resolve_existing_path(raw: str | Path | None, run_dir: Path | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p.resolve()
    if run_dir is not None:
        candidate = (run_dir / p).resolve()
        if candidate.is_file():
            return candidate
    return None


def _encode_image_data_uri(path: Path, *, max_dim: int = 880) -> str | None:
    """Encode an image file into a compact base64 data URI, resilient to bad files."""
    try:
        with Image.open(path) as img:
            has_alpha = img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            )
            work = img.convert("RGBA" if has_alpha else "RGB")
            w, h = work.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                work = work.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )
            buf = io.BytesIO()
            if has_alpha:
                work.save(buf, format="PNG", optimize=True)
                mime = "image/png"
            else:
                work.save(buf, format="JPEG", quality=84, optimize=True)
                mime = "image/jpeg"
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:{mime};base64,{b64}"
    except (OSError, UnidentifiedImageError, ValueError):
        return None


def _build_media_url(
    path: Path | None,
    *,
    run_dir: Path | None,
    asset_url_prefix: str = "",
) -> str | None:
    if path is None or not path.is_file():
        return None
    resolved = path.resolve()
    if run_dir is not None:
        resolved_run = run_dir.resolve()
        if resolved.is_relative_to(resolved_run):
            rel = resolved.relative_to(resolved_run).as_posix()
            encoded = quote(rel, safe="/")
            if asset_url_prefix:
                prefix = asset_url_prefix.rstrip("/") + "/"
                return f"{prefix}{encoded}"
            return encoded
    if not asset_url_prefix:
        return f"file://{quote(str(resolved), safe='/')}"
    return None


def _image_src(
    raw_path: str | Path | None,
    *,
    run_dir: Path | None,
    embed_images: bool,
    asset_url_prefix: str = "",
    max_dim: int = 880,
) -> str | None:
    resolved = _resolve_existing_path(raw_path, run_dir)
    if resolved is None:
        return None
    if embed_images:
        uri = _encode_image_data_uri(resolved, max_dim=max_dim)
        if uri is not None:
            return uri
    return _build_media_url(resolved, run_dir=run_dir, asset_url_prefix=asset_url_prefix)


@dataclass
class ReportBundle:
    """All structured run artifacts loaded for visual HTML reporting."""

    run_dir: Path | None = None
    bible: ProductBible | None = None
    shot_plan: ShotPlan | None = None
    iteration_state: IterationState | None = None
    final_audit: AuditReport | None = None
    candidate_audits: dict[str, AuditReport] = field(default_factory=dict)


def _load_json_if_exists(paths: list[Path]) -> tuple[Path | None, dict[str, Any] | None]:
    for path in paths:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return (path, data)
            except (OSError, ValueError):
                continue
    return (None, None)


def load_run_bundle(run_dir: Path | str, *, include_candidates: bool = True) -> ReportBundle:
    """Load `ProductBible`, `ShotPlan`, `IterationState`, and all `AuditReport`s from `run_dir`."""
    base = Path(run_dir).resolve()

    _, bible_data = _load_json_if_exists(
        [base / "product_bible.json", base / "bible" / "product_bible.json"]
    )
    bible = ProductBible.model_validate(bible_data) if bible_data else None

    _, plan_data = _load_json_if_exists(
        [base / "shot_plan.json", base / "plan" / "shot_plan.json"]
    )
    shot_plan = ShotPlan.model_validate(plan_data) if plan_data else None

    _, state_data = _load_json_if_exists([base / "iteration_state.json"])
    iteration_state = IterationState.model_validate(state_data) if state_data else None

    # Load final audit report
    final_audit_candidates: list[Path] = []
    if (
        iteration_state is not None
        and iteration_state.assembly is not None
        and iteration_state.assembly.final_audit_report_path
    ):
        resolved_fa = _resolve_existing_path(
            iteration_state.assembly.final_audit_report_path, base
        )
        if resolved_fa is not None:
            final_audit_candidates.append(resolved_fa)
    final_audit_candidates.extend(
        [
            base / "final" / "audit_report.json",
            base / "audit_report.json",
            base / "assembly" / "audit_report.json",
            base / "audits" / "assembled_final" / "audit_report.json",
        ]
    )
    if iteration_state and (not iteration_state.assembly or not iteration_state.assembly.final_audit_report_path):
        final_audit_candidates = []
    _, final_audit_data = _load_json_if_exists(final_audit_candidates)
    final_audit = AuditReport.model_validate(final_audit_data) if final_audit_data else None

    # Load per-candidate audits
    candidate_audits: dict[str, AuditReport] = {}
    if include_candidates and iteration_state is not None:
        for shot_state in iteration_state.shots:
            for cand in shot_state.candidates:
                audit_path = _resolve_existing_path(cand.audit_report_path, base)
                if audit_path is None:
                    # Fallback convention searches
                    for guess in (
                        base / "audits" / cand.candidate_id / "audit_report.json",
                        base / "shots" / shot_state.shot_id / cand.candidate_id / "audit_report.json",
                        base / "audits" / f"{cand.candidate_id}.json",
                    ):
                        if guess.is_file():
                            audit_path = guess
                            break
                if audit_path is not None:
                    try:
                        raw = json.loads(audit_path.read_text(encoding="utf-8"))
                        candidate_audits[cand.candidate_id] = AuditReport.model_validate(raw)
                    except (OSError, ValueError):
                        continue

    return ReportBundle(
        run_dir=base,
        bible=bible,
        shot_plan=shot_plan,
        iteration_state=iteration_state,
        final_audit=final_audit,
        candidate_audits=candidate_audits,
    )


# ---------------------------------------------------------------------------
# Summary Metrics & Diff Formatters
# ---------------------------------------------------------------------------


def _aggregate_dimension_scores(bundle: ReportBundle) -> DimensionScores | None:
    if bundle.final_audit is not None:
        return bundle.final_audit.dimension_scores

    reports: list[AuditReport] = []
    if bundle.iteration_state is not None:
        for shot in bundle.iteration_state.shots:
            if shot.best_candidate_id and shot.best_candidate_id in bundle.candidate_audits:
                reports.append(bundle.candidate_audits[shot.best_candidate_id])
            elif shot.candidates:
                last_id = shot.candidates[-1].candidate_id
                if last_id in bundle.candidate_audits:
                    reports.append(bundle.candidate_audits[last_id])
    if not reports and bundle.candidate_audits:
        reports = list(bundle.candidate_audits.values())
    if not reports:
        return None

    def _avg(field_name: str, weight: float) -> DimensionScore:
        vals = [getattr(r.dimension_scores, field_name).score for r in reports]
        avg_score = round(sum(vals) / len(vals), 2)
        return DimensionScore(
            score=avg_score,
            weight=weight,
            weighted_contribution=round(avg_score * weight, 3),
            notes=f"Mean across {len(reports)} winning shot audit(s).",
        )

    return DimensionScores(
        brand_logo_text=_avg("brand_logo_text", 0.25),
        geometry_silhouette=_avg("geometry_silhouette", 0.25),
        color_material=_avg("color_material", 0.20),
        detail_zone_ownership=_avg("detail_zone_ownership", 0.15),
        temporal_stability=_avg("temporal_stability", 0.15),
    )


def _compute_overall_score(bundle: ReportBundle) -> float:
    if bundle.final_audit is not None:
        return round(bundle.final_audit.composite_score, 2)
    if (
        bundle.iteration_state is not None
        and bundle.iteration_state.assembly is not None
        and bundle.iteration_state.assembly.final_score is not None
    ):
        return round(bundle.iteration_state.assembly.final_score, 2)
    if bundle.iteration_state is not None:
        scored = [s.best_score for s in bundle.iteration_state.shots if s.candidates]
        if scored:
            return round(sum(scored) / len(scored), 2)
    return 0.0


def _compute_run_passed(bundle: ReportBundle) -> tuple[bool, str]:
    if bundle.iteration_state is not None:
        st = bundle.iteration_state.status
        if st == RunStatus.PASSED:
            return (True, "PASSED")
        return (False, st.value)
    if bundle.final_audit is not None:
        return (bundle.final_audit.passed, bundle.final_audit.decision.value)
    return (False, "UNKNOWN")


def _render_prompt_diff_html(prev_prompt: str, curr_prompt: str) -> str:
    """Render a safe HTML inline diff highlighting added/removed prompt tokens."""
    if not prev_prompt and not curr_prompt:
        return '<span class="muted">No prompt snapshot recorded.</span>'
    if not prev_prompt:
        return f'<div class="diff-block"><span class="diff-ctx">{_esc(curr_prompt)}</span></div>'
    if prev_prompt == curr_prompt:
        return f'<div class="diff-block"><span class="diff-ctx">{_esc(curr_prompt)}</span></div>'

    prev_tokens = re.findall(r"\S+|\s+", prev_prompt)
    curr_tokens = re.findall(r"\S+|\s+", curr_prompt)
    matcher = difflib.SequenceMatcher(a=prev_tokens, b=curr_tokens, autojunk=False)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(f'<span class="diff-ctx">{_esc("".join(curr_tokens[j1:j2]))}</span>')
        elif tag == "delete":
            parts.append(f'<del class="diff-del">{_esc("".join(prev_tokens[i1:i2]))}</del>')
        elif tag == "insert":
            parts.append(f'<ins class="diff-add">{_esc("".join(curr_tokens[j1:j2]))}</ins>')
        elif tag == "replace":
            parts.append(f'<del class="diff-del">{_esc("".join(prev_tokens[i1:i2]))}</del>')
            parts.append(f'<ins class="diff-add">{_esc("".join(curr_tokens[j1:j2]))}</ins>')
    return f'<div class="diff-block">{"".join(parts)}</div>'


def _render_ocr_char_diff(expected: str, observed: str) -> str:
    """Highlight character-level mismatches between expected and observed OCR text."""
    if not observed:
        return '<span class="ocr-miss">&lt;not detected&gt;</span>'
    if expected == observed:
        return f'<span class="ocr-ok">{_esc(observed)}</span>'
    matcher = difflib.SequenceMatcher(a=expected, b=observed, autojunk=False)
    chunks: list[str] = []
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        seg = _esc(observed[j1:j2])
        if not seg:
            continue
        if tag == "equal":
            chunks.append(f'<span class="ocr-ok">{seg}</span>')
        else:
            chunks.append(f'<mark class="ocr-err">{seg}</mark>')
    return "".join(chunks)


# ---------------------------------------------------------------------------
# SVG Visualizations (Gauge, Sparkline, BBox Overlay)
# ---------------------------------------------------------------------------


def _render_score_gauge_svg(score: float, target: float, passed: bool) -> str:
    clamped = max(0.0, min(100.0, score))
    radius = 52.0
    circumference = 2.0 * 3.141592653589793 * radius
    dash_offset = circumference * (1.0 - clamped / 100.0)
    stroke_color = "#10B981" if passed else ("#F59E0B" if clamped >= 85.0 else "#F43F5E")
    return (
        '<svg class="gauge-svg" viewBox="0 0 132 132" role="img" '
        f'aria-label="Composite Consistency Score {clamped:.2f}%">'
        '<circle class="gauge-track" cx="66" cy="66" r="52" />'
        f'<circle class="gauge-arc" cx="66" cy="66" r="52" '
        f'stroke="{stroke_color}" '
        f'stroke-dasharray="{circumference:.2f}" '
        f'stroke-dashoffset="{dash_offset:.2f}" />'
        f'<text class="gauge-val" x="66" y="64" text-anchor="middle">{clamped:.1f}%</text>'
        f'<text class="gauge-sub" x="66" y="84" text-anchor="middle">TARGET {target:.1f}%</text>'
        "</svg>"
    )


def _render_shot_sparkline_svg(
    candidates: list[CandidateRecord],
    target_score: float,
) -> str:
    if not candidates:
        return '<div class="muted">No candidate attempts recorded yet.</div>'

    width = 460
    height = 136
    pad_l, pad_r, pad_t, pad_b = 42, 24, 18, 28
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    scores = [c.composite_score for c in candidates]
    min_y = max(0.0, min(60.0, min(scores) - 8.0))
    max_y = 100.0
    span_y = max(1.0, max_y - min_y)

    def _y(val: float) -> float:
        clamped = max(min_y, min(max_y, val))
        return pad_t + plot_h * (1.0 - (clamped - min_y) / span_y)

    n = len(candidates)
    xs = [
        pad_l + (plot_w * 0.5 if n == 1 else (plot_w * i / (n - 1)))
        for i in range(n)
    ]
    ys = [_y(c.composite_score) for c in candidates]

    target_y = _y(target_score)
    cap_y = _y(85.0)

    svg_parts: list[str] = [
        f'<svg class="sparkline-svg" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Iteration Score Trajectory">',
        # Grid & reference lines
        f'<line x1="{pad_l}" y1="{target_y:.1f}" x2="{width - pad_r}" y2="{target_y:.1f}" '
        'stroke="#D4AF37" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.85" />',
        f'<text x="{pad_l - 6}" y="{target_y + 3:.1f}" text-anchor="end" '
        'class="spark-axis" fill="#D4AF37">99%</text>',
        f'<line x1="{pad_l}" y1="{cap_y:.1f}" x2="{width - pad_r}" y2="{cap_y:.1f}" '
        'stroke="#F43F5E" stroke-width="1" stroke-dasharray="2 3" opacity="0.55" />',
        f'<text x="{pad_l - 6}" y="{cap_y + 3:.1f}" text-anchor="end" '
        'class="spark-axis" fill="#FB7185">85%</text>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" '
        'stroke="rgba(226,232,240,0.16)" stroke-width="1" />',
    ]

    # Subtle vertical bars behind nodes
    bar_w = min(28.0, max(12.0, plot_w / max(n * 2.5, 4.0)))
    for x, y, cand in zip(xs, ys, candidates):
        bar_color = (
            "rgba(16, 185, 129, 0.22)"
            if cand.passed
            else ("rgba(244, 63, 94, 0.22)" if cand.critical_count > 0 else "rgba(245, 158, 11, 0.22)")
        )
        bar_h = max(2.0, (pad_t + plot_h) - y)
        svg_parts.append(
            f'<rect x="{x - bar_w / 2:.1f}" y="{y:.1f}" width="{bar_w:.1f}" '
            f'height="{bar_h:.1f}" rx="3" fill="{bar_color}" />'
        )

    # Trajectory polyline
    if n >= 2:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
        svg_parts.append(
            f'<polyline points="{pts}" fill="none" stroke="#94A3B8" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round" />'
        )

    # Nodes & labels
    for x, y, cand in zip(xs, ys, candidates):
        node_fill = (
            "#10B981"
            if cand.passed
            else ("#F43F5E" if cand.critical_count > 0 else "#F59E0B")
        )
        ring = (
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8.5" fill="none" '
            'stroke="#D4AF37" stroke-width="1.6" />'
            if cand.selected_as_best
            else ""
        )
        svg_parts.append(ring)
        svg_parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{node_fill}" '
            'stroke="#0B0E11" stroke-width="1.6" />'
        )
        label_y = max(12.0, y - 10.0)
        svg_parts.append(
            f'<text x="{x:.1f}" y="{label_y:.1f}" text-anchor="middle" '
            f'class="spark-score" fill="{node_fill}">{cand.composite_score:.1f}</text>'
        )
        tag = f"v{cand.attempt_index}" + (" ★" if cand.selected_as_best else "")
        svg_parts.append(
            f'<text x="{x:.1f}" y="{height - 8}" text-anchor="middle" '
            f'class="spark-label">{_esc(tag)}</text>'
        )

    svg_parts.append("</svg>")
    return "".join(svg_parts)


def _render_bbox_overlay_svg(defects: list[Defect], frame_index: int) -> str:
    """Render SVG defect bounding boxes for a specific frame index."""
    frame_defects = [
        d for d in defects if d.bbox_norm is not None and d.frame_index == frame_index
    ]
    if not frame_defects:
        frame_defects = [d for d in defects if d.bbox_norm is not None]
    if not frame_defects:
        return ""

    rects: list[str] = []
    for d in frame_defects:
        assert d.bbox_norm is not None
        x, y, w, h = d.bbox_norm
        color = (
            "#F43F5E"
            if d.severity == Severity.CRITICAL
            else ("#F59E0B" if d.severity == Severity.MAJOR else "#38BDF8")
        )
        rx = max(0.0, min(100.0, x * 100.0))
        ry = max(0.0, min(100.0, y * 100.0))
        rw = max(1.0, min(100.0 - rx, w * 100.0))
        rh = max(1.0, min(100.0 - ry, h * 100.0))
        label_y = max(4.5, ry - 1.2)
        rects.append(
            f'<rect x="{rx:.2f}" y="{ry:.2f}" width="{rw:.2f}" height="{rh:.2f}" '
            f'fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-width="0.9" />'
            f'<text x="{rx:.2f}" y="{label_y:.2f}" fill="{color}" font-size="3.4" '
            f'font-family="monospace" font-weight="700">{_esc(d.defect_id)} {_esc(d.category.value)}</text>'
        )
    return (
        '<svg class="bbox-overlay" viewBox="0 0 100 100" preserveAspectRatio="none">'
        + "".join(rects)
        + "</svg>"
    )


# ---------------------------------------------------------------------------
# Section Renderers
# ---------------------------------------------------------------------------


def _pick_representative_frame(audit: AuditReport) -> SampledFrameRecord | None:
    if not audit.sampled_frames:
        return None
    # Prefer a frame carrying critical/major defects so problems are immediately visible
    for frame in audit.sampled_frames:
        if frame.defect_ids:
            return frame
    return audit.sampled_frames[0]


def _render_color_chips(audit: AuditReport) -> str:
    parts = audit.deterministic_metrics.color_metrics.per_part_delta_e
    if not parts:
        return '<div class="muted">No CIELAB ΔE00 part comparisons recorded.</div>'

    chips: list[str] = []
    for item in parts:
        exp_hex = _safe_hex(item.expected_hex)
        obs_hex = _safe_hex(item.observed_hex)
        badge_cls = "pill-pass" if item.passed else "pill-fail"
        badge_txt = "PASS" if item.passed else "DRIFT"
        chips.append(
            f"""
            <div class="color-chip">
              <div class="swatch-pair">
                <span class="swatch" style="background:{exp_hex}" title="Expected {_esc(exp_hex)}"></span>
                <span class="swatch" style="background:{obs_hex}" title="Observed {_esc(obs_hex)}"></span>
              </div>
              <div class="color-meta">
                <div class="color-title">
                  <strong>{_esc(item.part_name)}</strong>
                  <span class="pill {badge_cls}">{badge_txt}</span>
                </div>
                <div class="mono tiny">
                  EXP {_esc(exp_hex)} → OBS {_esc(obs_hex)} · ΔE₀₀ <strong>{item.delta_e_00:.2f}</strong> / ≤{item.max_allowed:.1f}
                </div>
              </div>
            </div>
            """
        )
    return f'<div class="color-chip-grid">{"".join(chips)}</div>'


def _render_ocr_table(audit: AuditReport) -> str:
    ocr = audit.deterministic_metrics.ocr_results
    rows: list[str] = []
    for match in ocr.expected_matches:
        pill = (
            '<span class="pill pill-pass">MATCH</span>'
            if match.matched
            else '<span class="pill pill-fail">MISMATCH</span>'
        )
        rows.append(
            f"""
            <tr>
              <td class="mono">{_esc(match.text_id)}</td>
              <td class="mono">{_esc(match.expected_text)}</td>
              <td class="mono">{_render_ocr_char_diff(match.expected_text, match.best_observed_text)}</td>
              <td class="mono">{match.similarity * 100:.1f}%</td>
              <td>{pill}</td>
            </tr>
            """
        )
    for hit in ocr.forbidden_hits:
        rows.append(
            f"""
            <tr class="row-alert">
              <td class="mono">FORBIDDEN</td>
              <td class="mono">&lt;must not appear&gt;</td>
              <td class="mono"><mark class="ocr-err">{_esc(hit.text)}</mark> (f#{hit.frame_index} @{hit.timestamp_sec:.2f}s)</td>
              <td class="mono">0.0%</td>
              <td><span class="pill pill-fail">HARD FAIL</span></td>
            </tr>
            """
        )
    for hit in ocr.hallucinated_overlay_hits:
        rows.append(
            f"""
            <tr class="row-alert">
              <td class="mono">OVERLAY</td>
              <td class="mono">&lt;no AI captions&gt;</td>
              <td class="mono"><mark class="ocr-err">{_esc(hit.text)}</mark> (f#{hit.frame_index} @{hit.timestamp_sec:.2f}s)</td>
              <td class="mono">0.0%</td>
              <td><span class="pill pill-fail">HARD FAIL</span></td>
            </tr>
            """
        )

    if not rows:
        return (
            f'<div class="muted">OCR Engine: <span class="mono">{_esc(ocr.engine.value)}</span> · '
            f'{ocr.frames_scanned} frame(s) scanned · no active text targets.</div>'
        )

    return f"""
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Text ID</th>
            <th>Expected</th>
            <th>Observed Diff</th>
            <th>Sim</th>
            <th>Gate</th>
          </tr>
        </thead>
        <tbody>{"".join(rows)}</tbody>
      </table>
    </div>
    """


def _render_defects_list(defects: list[Defect]) -> str:
    if not defects:
        return '<div class="empty-ok">✓ Zero product consistency defects detected on this candidate.</div>'
    items: list[str] = []
    for d in defects:
        sev_cls = (
            "pill-fail"
            if d.severity == Severity.CRITICAL
            else ("pill-warn" if d.severity == Severity.MAJOR else "pill-info")
        )
        hf_badge = '<span class="pill pill-veto">HARD VETO</span>' if d.hard_fail else ""
        items.append(
            f"""
            <div class="defect-card sev-{_esc(d.severity.value)}">
              <div class="defect-head">
                <span class="mono">{_esc(d.defect_id)}</span>
                <span class="pill {sev_cls}">{_esc(d.severity.value.upper())}</span>
                <strong>{_esc(d.category.value)}</strong>
                {hf_badge}
                <span class="mono tiny muted">t={d.timestamp_sec:.2f}s · frame #{d.frame_index} · {_esc(d.source.value)} · conf {d.confidence:.2f}</span>
              </div>
              <div class="defect-body">
                <div><span class="label-k">Expected:</span> {_esc(d.expected)}</div>
                <div><span class="label-k">Observed:</span> {_esc(d.observed)}</div>
                <div><span class="label-k">Root Cause:</span> {_esc(d.root_cause_hypothesis)}</div>
                <div><span class="label-k">Recommended Repair:</span> <span class="mono">{_esc(d.recommended_repair_level.value)}</span></div>
              </div>
            </div>
            """
        )
    return f'<div class="defect-list">{"".join(items)}</div>'


def _render_visual_inspection_strip(
    bundle: ReportBundle,
    audit: AuditReport,
    *,
    embed_images: bool,
    asset_url_prefix: str,
    strip_id: str,
) -> str:
    hero_asset = bundle.bible.hero_front_asset if bundle.bible is not None else None
    ref_src = (
        _image_src(
            hero_asset.file_path,
            run_dir=bundle.run_dir,
            embed_images=embed_images,
            asset_url_prefix=asset_url_prefix,
            max_dim=760,
        )
        if hero_asset is not None
        else None
    )

    rep_frame = _pick_representative_frame(audit)
    frame_src = (
        _image_src(
            rep_frame.file_path,
            run_dir=bundle.run_dir,
            embed_images=embed_images,
            asset_url_prefix=asset_url_prefix,
            max_dim=760,
        )
        if rep_frame is not None
        else None
    )
    bbox_svg = (
        _render_bbox_overlay_svg(audit.defects, rep_frame.frame_index)
        if rep_frame is not None
        else ""
    )

    ref_media = (
        f'<img src="{_esc(ref_src)}" alt="Canonical Product Reference" class="compare-img" />'
        if ref_src
        else '<div class="img-placeholder">Canonical reference image unavailable</div>'
    )
    safe_strip_id = re.sub(r"[^a-zA-Z0-9_-]", "_", strip_id)
    frame_media = (
        f'<div class="frame-stage" data-bbox-stage="{safe_strip_id}">'
        f'<img src="{_esc(frame_src)}" alt="Sampled Video Frame" class="compare-img" />'
        f"{bbox_svg}</div>"
        if frame_src
        else '<div class="img-placeholder">Sampled frame preview unavailable</div>'
    )

    # Compact sampled frame filmstrip (up to 6 frames)
    thumbs: list[str] = []
    for f in audit.sampled_frames[:6]:
        t_src = _image_src(
            f.file_path,
            run_dir=bundle.run_dir,
            embed_images=embed_images,
            asset_url_prefix=asset_url_prefix,
            max_dim=320,
        )
        if not t_src:
            continue
        has_def = bool(f.defect_ids)
        t_cls = "thumb-card thumb-defect" if has_def else "thumb-card"
        de_txt = f"ΔE {f.delta_e_00:.1f}" if f.delta_e_00 is not None else "ΔE —"
        ssim_txt = f"SSIM {f.ssim_from_prev:.3f}" if f.ssim_from_prev is not None else "SSIM —"
        thumbs.append(
            f"""
            <div class="{t_cls}">
              <img src="{_esc(t_src)}" alt="Frame {f.frame_index}" loading="lazy" />
              <div class="mono tiny">f#{f.frame_index} · {f.timestamp_sec:.2f}s · {de_txt} · {ssim_txt}</div>
            </div>
            """
        )
    filmstrip_html = (
        f'<div class="filmstrip">{"".join(thumbs)}</div>' if len(thumbs) > 1 else ""
    )

    toggle_ctrl = (
        f'<label class="bbox-toggle"><input type="checkbox" checked '
        f'data-bbox-toggle="{safe_strip_id}" /> '
        "Show Defect Bounding Boxes</label>"
        if bbox_svg
        else ""
    )

    frame_meta = (
        f"Frame #{rep_frame.frame_index} @ {rep_frame.timestamp_sec:.2f}s"
        if rep_frame is not None
        else "No frames sampled"
    )
    return f"""
    <div class="inspection-strip">
      <div class="strip-header">
        <h4>Side-by-Side Visual Inspection · Canonical vs Sampled Frame</h4>
        {toggle_ctrl}
      </div>
      <div class="compare-grid">
        <div class="compare-pane">
          <div class="pane-label">Canonical Product Reference ({_esc(hero_asset.role.value if hero_asset else "front")})</div>
          {ref_media}
        </div>
        <div class="compare-pane">
          <div class="pane-label">Sampled Output Frame · {_esc(frame_meta)}</div>
          {frame_media}
        </div>
      </div>
      {filmstrip_html}
      <div class="metrics-split">
        <div class="metric-panel">
          <h5>CIELAB ΔE₀₀ Color Fidelity</h5>
          {_render_color_chips(audit)}
        </div>
        <div class="metric-panel">
          <h5>OCR Brand Typography Diff ({_esc(audit.deterministic_metrics.ocr_results.engine.value)})</h5>
          {_render_ocr_table(audit)}
        </div>
      </div>
      <div class="metric-panel">
        <h5>Detected Defects ({audit.defect_counts.total} total · {audit.defect_counts.critical} critical · {audit.defect_counts.major} major · {audit.defect_counts.minor} minor)</h5>
        {_render_defects_list(audit.defects)}
      </div>
    </div>
    """


def _render_candidate_card(
    bundle: ReportBundle,
    cand: CandidateRecord,
    parent_cand: CandidateRecord | None,
    *,
    embed_images: bool,
    asset_url_prefix: str,
) -> str:
    audit = bundle.candidate_audits.get(cand.candidate_id)
    status_pill = (
        '<span class="pill pill-pass">PASS ≥99%</span>'
        if cand.passed
        else (
            '<span class="pill pill-fail">HARD FAIL</span>'
            if cand.critical_count > 0
            else '<span class="pill pill-warn">BELOW TARGET</span>'
        )
    )
    best_pill = '<span class="pill pill-gold">★ PARETO BEST</span>' if cand.selected_as_best else ""
    reg_pill = '<span class="pill pill-fail">REGRESSION</span>' if cand.is_regression else ""

    repair_html = ""
    if cand.repair_applied is not None:
        rep = cand.repair_applied
        diff_rows = "".join(
            f'<tr><td class="mono">{_esc(k)}</td><td class="mono">{_esc(json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)}</td></tr>'
            for k, v in rep.patch_diff.items()
        )
        patch_table = (
            f'<table class="data-table compact"><thead><tr><th>Patch Key</th><th>Applied Value</th></tr></thead><tbody>{diff_rows}</tbody></table>'
            if diff_rows
            else ""
        )
        prompt_diff = _render_prompt_diff_html(
            parent_cand.prompt_snapshot if parent_cand else "",
            cand.prompt_snapshot,
        )
        repair_html = f"""
        <div class="repair-box">
          <div class="repair-head">
            <span class="pill pill-repair">{_esc(rep.repair_level.value)}</span>
            <strong>{_esc(rep.action_type)}</strong>
            <span class="mono tiny muted">from {_esc(rep.from_candidate_id)} → {_esc(rep.to_candidate_id)} · triggers: {_esc(", ".join(rep.trigger_defect_ids))}</span>
          </div>
          <p class="repair-rationale">{_esc(rep.rationale)}</p>
          {patch_table}
          <div class="prompt-diff-wrap">
            <div class="tiny muted">Prompt Diff (Parent → Current)</div>
            {prompt_diff}
          </div>
        </div>
        """
    elif cand.prompt_snapshot:
        repair_html = f"""
        <div class="prompt-diff-wrap">
          <div class="tiny muted">Initial Compiled Prompt Snapshot</div>
          <div class="diff-block"><span class="diff-ctx">{_esc(cand.prompt_snapshot)}</span></div>
        </div>
        """

    vid_path = _resolve_existing_path(cand.video_path, bundle.run_dir)
    vid_url = _build_media_url(vid_path, run_dir=bundle.run_dir, asset_url_prefix=asset_url_prefix)
    video_html = (
        f'<div class="cand-video"><video controls preload="metadata" src="{_esc(vid_url)}"></video></div>'
        if vid_url
        else ""
    )

    inspection_html = (
        _render_visual_inspection_strip(
            bundle,
            audit,
            embed_images=embed_images,
            asset_url_prefix=asset_url_prefix,
            strip_id=f"strip_{cand.candidate_id}",
        )
        if audit is not None
        else '<div class="muted tiny">Detailed per-candidate audit JSON not attached.</div>'
    )

    is_open = " open" if (cand.selected_as_best or cand.attempt_index == 1) else ""
    return f"""
    <details class="candidate-card"{is_open}>
      <summary class="candidate-summary">
        <div class="cand-left">
          <span class="mono cand-id">{_esc(cand.candidate_id)}</span>
          {status_pill} {best_pill} {reg_pill}
          <span class="badge-tech">{_esc(cand.strategy.value)}</span>
          <span class="badge-tech">{_esc(cand.provider.value)} / {_esc(cand.model)}</span>
        </div>
        <div class="cand-right mono">
          <span class="score-chip">{cand.composite_score:.2f}%</span>
          <span class="def-counts">C:{cand.critical_count} M:{cand.major_count} m:{cand.minor_count}</span>
          <span class="muted">¥{cand.cost_cny:.2f}</span>
        </div>
      </summary>
      <div class="candidate-body">
        {repair_html}
        {video_html}
        {inspection_html}
      </div>
    </details>
    """


def _render_shot_section(
    bundle: ReportBundle,
    shot_state: ShotIterationState,
    shot_spec: ShotSpec | None,
    *,
    target_score: float,
    embed_images: bool,
    asset_url_prefix: str,
) -> str:
    status_cls = (
        "pill-pass"
        if shot_state.status == ShotStatus.PASSED
        else ("pill-fail" if shot_state.status in (ShotStatus.ESCALATED, ShotStatus.FAILED) else "pill-info")
    )
    title = shot_spec.scene_title if shot_spec else shot_state.shot_id
    risk_badge = f'<span class="badge-risk risk-{_esc(shot_spec.risk_tier.value)}">{_esc(shot_spec.risk_tier.value)}</span>' if shot_spec else ""
    meta_bits = []
    if shot_spec:
        meta_bits.append(f"{shot_spec.duration_sec:.1f}s")
        meta_bits.append(shot_spec.camera_motion.value)
        meta_bits.append(f"motion≤{shot_spec.motion_amplitude:.2f}")
    meta_bits.append(f"{len(shot_state.candidates)}/{shot_state.max_attempts} attempts")

    cand_by_id = {c.candidate_id: c for c in shot_state.candidates}
    cards_html = "".join(
        _render_candidate_card(
            bundle,
            cand,
            cand_by_id.get(cand.parent_candidate_id) if cand.parent_candidate_id else None,
            embed_images=embed_images,
            asset_url_prefix=asset_url_prefix,
        )
        for cand in shot_state.candidates
    )

    escalation_html = ""
    if shot_state.escalation_report is not None:
        esc = shot_state.escalation_report
        actions_li = "".join(
            f'<li><label><input type="checkbox" /> <span>{_esc(act)}</span></label></li>'
            for act in esc.recommended_human_actions
        )
        escalation_html = f"""
        <div class="escalation-inline">
          <h5>Escalation Checklist · {_esc(shot_state.shot_id)}</h5>
          <p>{_esc(esc.reason)}</p>
          <div class="mono tiny muted">Best Retained: {_esc(esc.best_candidate_id or "none")} · Remaining Defects: {_esc(", ".join(esc.remaining_defect_ids) or "none")}</div>
          <ul class="checklist">{actions_li}</ul>
        </div>
        """

    return f"""
    <section class="shot-section" id="shot-{_esc(shot_state.shot_id)}">
      <div class="shot-header">
        <div>
          <div class="shot-title-row">
            <span class="mono shot-id">{_esc(shot_state.shot_id)}</span>
            <h3>{_esc(title)}</h3>
            <span class="pill {status_cls}">{_esc(shot_state.status.value)}</span>
            {risk_badge}
          </div>
          <div class="mono tiny muted">{" · ".join(_esc(m) for m in meta_bits)}</div>
        </div>
        <div class="shot-best mono">
          <div class="tiny muted">BEST SCORE</div>
          <div class="big-num">{shot_state.best_score:.2f}%</div>
        </div>
      </div>

      <div class="timeline-card">
        <div class="tiny muted">SELF-ITERATION SCORE PROGRESSION (v1 → v{max(1, len(shot_state.candidates))})</div>
        {_render_shot_sparkline_svg(shot_state.candidates, target_score)}
      </div>

      {escalation_html}
      <div class="candidates-stack">
        {cards_html or '<div class="muted">No candidates executed for this shot.</div>'}
      </div>
    </section>
    """


def _render_escalation_banner(bundle: ReportBundle) -> str:
    if bundle.iteration_state is None:
        return ""
    escalated_shots = [
        s
        for s in bundle.iteration_state.shots
        if s.status in (ShotStatus.ESCALATED, ShotStatus.FAILED) or s.escalation_report is not None
    ]
    if not escalated_shots and bundle.iteration_state.status == RunStatus.PASSED:
        return ""
    if not escalated_shots:
        return ""

    blocks: list[str] = []
    for s in escalated_shots:
        esc = s.escalation_report
        reason = esc.reason if esc else f"Shot ended with status {s.status.value} (best {s.best_score:.2f}%)"
        actions = (
            esc.recommended_human_actions
            if esc
            else [
                "Inspect worst sampled frame defects and trigger surgical re-iteration (`consistency-harness iterate`).",
                "Escalate to L5_HYBRID_COMPOSITE_OR_SPLIT or provide higher-resolution front/logo reference photos.",
            ]
        )
        items_html = "".join(
            f'<li><label><input type="checkbox" /> <span>{_esc(a)}</span></label></li>'
            for a in actions
        )
        blocks.append(
            f"""
            <div class="esc-item">
              <div class="esc-item-head">
                <a class="mono" href="#shot-{_esc(s.shot_id)}">{_esc(s.shot_id)}</a>
                <span class="pill pill-fail">{_esc(s.status.value)} · {s.best_score:.2f}%</span>
                <span class="muted">{_esc(reason)}</span>
              </div>
              <ul class="checklist">{items_html}</ul>
            </div>
            """
        )

    return f"""
    <section class="panel escalation-panel">
      <div class="panel-head">
        <h2>Escalation Action Checklist · 人工介入清单</h2>
        <span class="pill pill-fail">{len(escalated_shots)} SHOT(S) BELOW 99% GATE</span>
      </div>
      {"".join(blocks)}
    </section>
    """


def _render_dimension_cards(dim_scores: DimensionScores | None) -> str:
    if dim_scores is None:
        return '<div class="muted">No dimension audit scores available yet.</div>'
    entries = [
        ("Brand / Logo / Text", "25%", dim_scores.brand_logo_text),
        ("Geometry / Silhouette", "25%", dim_scores.geometry_silhouette),
        ("Color / Material (ΔE₀₀)", "20%", dim_scores.color_material),
        ("Detail / Zone Ownership", "15%", dim_scores.detail_zone_ownership),
        ("Temporal Stability (SSIM)", "15%", dim_scores.temporal_stability),
    ]
    cards: list[str] = []
    for label, weight, dscore in entries:
        bar_cls = (
            "bar-pass"
            if dscore.score >= 99.0
            else ("bar-warn" if dscore.score >= 85.0 else "bar-fail")
        )
        cards.append(
            f"""
            <div class="dim-card">
              <div class="dim-top">
                <span class="dim-name">{_esc(label)}</span>
                <span class="mono tiny muted">wt {weight}</span>
              </div>
              <div class="dim-score mono">{dscore.score:.2f}%</div>
              <div class="dim-bar-track">
                <div class="dim-bar-fill {bar_cls}" style="width:{max(0.0, min(100.0, dscore.score)):.1f}%"></div>
              </div>
              <div class="dim-note">{_esc(dscore.notes)}</div>
            </div>
            """
        )
    return f'<div class="dim-grid">{"".join(cards)}</div>'


def _render_methodology_citations(shot_plan: ShotPlan | None) -> str:
    if shot_plan is None or not shot_plan.methodology_refs:
        return '<div class="muted">No methodology citations recorded.</div>'
    items: list[str] = []
    for ref in shot_plan.methodology_refs:
        shots_str = ", ".join(ref.applied_to_shots) if ref.applied_to_shots else "global"
        items.append(
            f"""
            <div class="meth-chip">
              <span class="mono meth-id">{_esc(ref.rule_id)}</span>
              <span class="meth-summary">{_esc(ref.summary)}</span>
              <span class="mono tiny muted">[{_esc(shots_str)}]</span>
            </div>
            """
        )
    return f'<div class="meth-grid">{"".join(items)}</div>'


def _render_bible_invariants(bundle: ReportBundle, *, embed_images: bool, asset_url_prefix: str) -> str:
    bible = bundle.bible
    if bible is None:
        return ""
    texts = "".join(
        f'<span class="inv-pill mono">"{_esc(t.exact_text)}" <small>({_esc(t.zone.value)})</small></span>'
        for t in bible.invariants.must_preserve_text
    )
    colors = "".join(
        f"""
        <span class="inv-color">
          <i style="background:{_safe_hex(c.hex)}"></i>
          <span class="mono">{_esc(c.part_name)} {_safe_hex(c.hex)}</span>
          <small class="muted">({c.finish.value}, ≤ΔE {c.max_delta_e_00:.1f})</small>
        </span>
        """
        for c in bible.invariants.color_palette
    )
    sheet_asset = (
        bible.get_asset(bible.canonical_pack.multi_view_sheet_asset_id)
        if bible.canonical_pack.multi_view_sheet_asset_id
        else None
    )
    sheet_src = (
        _image_src(
            sheet_asset.file_path,
            run_dir=bundle.run_dir,
            embed_images=embed_images,
            asset_url_prefix=asset_url_prefix,
            max_dim=960,
        )
        if sheet_asset
        else None
    )
    sheet_html = (
        f'<div class="sheet-preview"><img src="{_esc(sheet_src)}" alt="Canonical Multi-View Sheet" /></div>'
        if sheet_src
        else ""
    )
    return f"""
    <section class="panel">
      <div class="panel-head">
        <h2>Product Bible Invariants · 产品圣经锁定量</h2>
        <span class="mono tiny muted">Manifest SHA-256: {_esc(bible.canonical_pack.manifest_sha256[:16])}… · Gate G1: {"PASS" if bible.gate_g1_status.passed else "BLOCKED"}</span>
      </div>
      <div class="inv-row">
        <div class="inv-label">Must-Preserve Text</div>
        <div class="inv-list">{texts or '<span class="muted">None</span>'}</div>
      </div>
      <div class="inv-row">
        <div class="inv-label">CIELAB Palette</div>
        <div class="inv-list">{colors}</div>
      </div>
      <div class="inv-row">
        <div class="inv-label">Geometry Lock</div>
        <div class="mono tiny">
          rigidity={_esc(bible.invariants.geometry.rigidity.value)} ·
          front_ar={bible.invariants.geometry.canonical_aspect_ratios.front or "n/a"} ·
          aspect_tol≤{bible.invariants.geometry.aspect_tolerance_pct:.1f}% ·
          min_iou≥{bible.invariants.geometry.silhouette_iou_min:.2f}
        </div>
      </div>
      {sheet_html}
    </section>
    """


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------


def render_html_report(
    bundle: ReportBundle,
    *,
    embed_images: bool = True,
    asset_url_prefix: str = "",
) -> str:
    """Render a complete, self-contained HTML consistency audit report string."""
    passed, status_label = _compute_run_passed(bundle)
    overall_score = _compute_overall_score(bundle)
    target_score = (
        bundle.iteration_state.config.target_score
        if bundle.iteration_state is not None
        else (bundle.final_audit.target_score if bundle.final_audit is not None else 99.0)
    )
    dim_scores = _aggregate_dimension_scores(bundle)

    brand = bundle.bible.brand_name if bundle.bible else "Unknown Brand"
    product = bundle.bible.product_name if bundle.bible else "Product"
    run_id = (
        bundle.iteration_state.run_id
        if bundle.iteration_state
        else (bundle.final_audit.run_id if bundle.final_audit else "standalone_audit")
    )

    shots = bundle.iteration_state.shots if bundle.iteration_state else []
    total_shots = len(shots)
    passed_shots = sum(1 for s in shots if s.status == ShotStatus.PASSED)
    total_iterations = sum(len(s.candidates) for s in shots)
    spent_cny = bundle.iteration_state.budget.spent_cny if bundle.iteration_state else 0.0
    cap_cny = (
        bundle.iteration_state.config.max_total_spend_cny if bundle.iteration_state else 0.0
    )

    # Final assembled video player
    assembled_raw = (
        bundle.iteration_state.assembly.assembled_video_path
        if (bundle.iteration_state and bundle.iteration_state.assembly)
        else (
            bundle.final_audit.artifact_path
            if (bundle.final_audit and bundle.final_audit.artifact_path.endswith(".mp4"))
            else None
        )
    )
    assembled_path = _resolve_existing_path(assembled_raw, bundle.run_dir)
    assembled_url = _build_media_url(
        assembled_path, run_dir=bundle.run_dir, asset_url_prefix=asset_url_prefix
    )
    final_video_section = ""
    if assembled_url:
        final_video_section = f"""
        <section class="panel video-hero-panel">
          <div class="panel-head">
            <h2>Final Assembled Video · 终版合成成片</h2>
            <span class="mono tiny muted">{_esc(assembled_path.name if assembled_path else "")}</span>
          </div>
          <div class="final-video-wrap">
            <video controls preload="metadata" src="{_esc(assembled_url)}"></video>
          </div>
        </section>
        """

    # Shot sections
    shot_sections: list[str] = []
    for s_state in shots:
        s_spec = bundle.shot_plan.get_shot(s_state.shot_id) if bundle.shot_plan else None
        shot_sections.append(
            _render_shot_section(
                bundle,
                s_state,
                s_spec,
                target_score=target_score,
                embed_images=embed_images,
                asset_url_prefix=asset_url_prefix,
            )
        )

    # If standalone final_audit without iteration_state, still show visual inspection strip
    if not shot_sections and bundle.final_audit is not None:
        shot_sections.append(
            '<section class="panel">'
            "<h2>Standalone Visual Audit</h2>"
            + _render_visual_inspection_strip(
                bundle,
                bundle.final_audit,
                embed_images=embed_images,
                asset_url_prefix=asset_url_prefix,
                strip_id="strip_standalone",
            )
            + "</section>"
        )

    status_badge_cls = "hero-pass" if passed else "hero-fail"
    hard_fail_note = ""
    if bundle.final_audit and bundle.final_audit.hard_fail_triggered:
        reasons = "; ".join(bundle.final_audit.hard_fail_reasons)
        hard_fail_note = (
            f'<div class="hard-fail-bar"><strong>HARD-FAIL VETO:</strong> {_esc(reasons)}</div>'
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>99% Consistency Audit Report — {_esc(brand)} {_esc(product)} ({_esc(run_id)})</title>
  <style>
    :root {{
      --bg: #090C10;
      --surface: #11161D;
      --surface-2: #161D26;
      --border: rgba(226, 232, 240, 0.11);
      --text: #F1F5F9;
      --muted: #94A3B8;
      --emerald: #10B981;
      --gold: #D4AF37;
      --amber: #F59E0B;
      --crimson: #F43F5E;
      --sky: #38BDF8;
      --font-display: "Instrument Serif", "Songti SC", "Noto Serif SC", Georgia, serif;
      --font-sans: "IBM Plex Sans", "PingFang SC", "Hiragino Sans GB", -apple-system, sans-serif;
      --font-mono: "JetBrains Mono", "SF Mono", Menlo, Consolas, monospace;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background:
        radial-gradient(ellipse 80% 50% at 50% -10%, rgba(16, 185, 129, 0.09), transparent 65%),
        radial-gradient(circle at 90% 10%, rgba(212, 175, 55, 0.06), transparent 45%),
        var(--bg);
      color: var(--text);
      font-family: var(--font-sans);
      line-height: 1.55;
      padding: 28px 20px 64px;
    }}
    .container {{ max-width: 1240px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }}
    .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
    .tiny {{ font-size: 12px; }}
    .muted {{ color: var(--muted); }}
    .hero {{
      background: linear-gradient(145deg, rgba(22, 29, 38, 0.96), rgba(13, 18, 25, 0.98));
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 26px 28px;
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 24px;
      align-items: center;
    }}
    .kicker {{ font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase; color: var(--gold); }}
    .hero h1 {{
      margin: 6px 0 8px;
      font-family: var(--font-display);
      font-weight: 400;
      font-size: 34px;
      letter-spacing: -0.01em;
    }}
    .hero-badges {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 10px; }}
    .hero-pass {{ background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.45); }}
    .hero-fail {{ background: rgba(244, 63, 94, 0.16); color: #FDA4AF; border: 1px solid rgba(244, 63, 94, 0.45); }}
    .hero-pill {{ padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 12px; letter-spacing: 0.06em; }}
    .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-top: 18px; }}
    .kpi {{
      background: rgba(9, 12, 16, 0.65);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
    }}
    .kpi .k {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }}
    .kpi .v {{ font-size: 20px; font-weight: 600; margin-top: 2px; }}
    .gauge-svg {{ width: 136px; height: 136px; }}
    .gauge-track {{ fill: none; stroke: rgba(226, 232, 240, 0.10); stroke-width: 9; }}
    .gauge-arc {{ fill: none; stroke-width: 9; stroke-linecap: round; transform: rotate(-90deg); transform-origin: 66px 66px; }}
    .gauge-val {{ fill: var(--text); font-family: var(--font-mono); font-size: 23px; font-weight: 700; }}
    .gauge-sub {{ fill: var(--muted); font-family: var(--font-mono); font-size: 9.5px; letter-spacing: 0.06em; }}
    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px 22px;
    }}
    .panel-head {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 14px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
    }}
    .panel h2 {{ margin: 0; font-size: 17px; font-weight: 600; }}
    .dim-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }}
    .dim-card {{
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }}
    .dim-top {{ display: flex; justify-content: space-between; gap: 8px; font-size: 13px; }}
    .dim-score {{ font-size: 22px; font-weight: 700; margin: 6px 0; }}
    .dim-bar-track {{ height: 6px; background: rgba(255,255,255,0.08); border-radius: 99px; overflow: hidden; }}
    .dim-bar-fill {{ height: 100%; border-radius: 99px; }}
    .bar-pass {{ background: var(--emerald); }}
    .bar-warn {{ background: var(--amber); }}
    .bar-fail {{ background: var(--crimson); }}
    .dim-note {{ font-size: 11.5px; color: var(--muted); margin-top: 8px; }}
    .meth-grid {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .meth-chip {{
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 12.5px;
      display: inline-flex;
      gap: 8px;
      align-items: baseline;
    }}
    .meth-id {{ color: var(--gold); font-weight: 700; }}
    .pill {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      font-family: var(--font-mono);
      letter-spacing: 0.04em;
    }}
    .pill-pass {{ background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }}
    .pill-fail {{ background: rgba(244, 63, 94, 0.16); color: #FDA4AF; border: 1px solid rgba(244, 63, 94, 0.4); }}
    .pill-warn {{ background: rgba(245, 158, 11, 0.16); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.38); }}
    .pill-info {{ background: rgba(56, 189, 248, 0.14); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.35); }}
    .pill-gold {{ background: rgba(212, 175, 55, 0.16); color: #FDE68A; border: 1px solid rgba(212, 175, 55, 0.42); }}
    .pill-veto {{ background: #9F1239; color: #FFF1F2; }}
    .pill-repair {{ background: rgba(56, 189, 248, 0.16); color: #BAE6FD; border: 1px solid rgba(56, 189, 248, 0.4); }}
    .badge-tech {{
      font-family: var(--font-mono);
      font-size: 11px;
      padding: 2px 7px;
      border-radius: 6px;
      background: rgba(148, 163, 184, 0.12);
      color: #CBD5E1;
    }}
    .badge-risk {{ font-family: var(--font-mono); font-size: 11px; padding: 2px 7px; border-radius: 6px; }}
    .risk-L1_LOW {{ background: rgba(16, 185, 129, 0.15); color: #6EE7B7; }}
    .risk-L2_MEDIUM {{ background: rgba(245, 158, 11, 0.15); color: #FCD34D; }}
    .risk-L3_HIGH {{ background: rgba(244, 63, 94, 0.16); color: #FDA4AF; }}
    .shot-section {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px 22px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .shot-header {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }}
    .shot-title-row {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .shot-title-row h3 {{ margin: 0; font-size: 18px; }}
    .shot-id {{ color: var(--gold); font-weight: 700; }}
    .shot-best {{ text-align: right; }}
    .big-num {{ font-size: 24px; font-weight: 700; }}
    .timeline-card {{
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }}
    .sparkline-svg {{ width: 100%; max-width: 560px; height: auto; display: block; margin-top: 6px; }}
    .spark-axis {{ font-family: var(--font-mono); font-size: 10px; }}
    .spark-score {{ font-family: var(--font-mono); font-size: 10.5px; font-weight: 700; }}
    .spark-label {{ font-family: var(--font-mono); font-size: 10.5px; fill: #CBD5E1; }}
    .candidates-stack {{ display: flex; flex-direction: column; gap: 12px; }}
    .candidate-card {{
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }}
    .candidate-summary {{
      list-style: none;
      cursor: pointer;
      padding: 12px 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      background: rgba(255, 255, 255, 0.02);
    }}
    .candidate-summary::-webkit-details-marker {{ display: none; }}
    .cand-left, .cand-right {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .cand-id {{ font-weight: 700; color: var(--text); }}
    .score-chip {{ font-weight: 700; font-size: 14px; }}
    .def-counts {{ font-size: 12px; color: var(--muted); }}
    .candidate-body {{ padding: 16px; border-top: 1px solid var(--border); display: flex; flex-direction: column; gap: 16px; }}
    .repair-box {{
      background: rgba(56, 189, 248, 0.06);
      border: 1px solid rgba(56, 189, 248, 0.25);
      border-radius: 10px;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .repair-head {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
    .repair-rationale {{ margin: 0; font-size: 13.5px; color: #E2E8F0; }}
    .prompt-diff-wrap {{ display: flex; flex-direction: column; gap: 4px; }}
    .diff-block {{
      background: #0A0E14;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-family: var(--font-mono);
      font-size: 12px;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .diff-del {{ background: rgba(244, 63, 94, 0.24); color: #FECDD3; text-decoration: line-through; border-radius: 3px; padding: 0 2px; }}
    .diff-add {{ background: rgba(16, 185, 129, 0.24); color: #A7F3D0; text-decoration: none; border-radius: 3px; padding: 0 2px; }}
    .inspection-strip {{ display: flex; flex-direction: column; gap: 14px; }}
    .strip-header {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }}
    .strip-header h4 {{ margin: 0; font-size: 14px; color: #E2E8F0; }}
    .bbox-toggle {{ font-size: 12px; color: var(--muted); display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }}
    .compare-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }}
    .compare-pane {{
      background: #0A0E14;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .pane-label {{ font-family: var(--font-mono); font-size: 11px; color: var(--muted); text-transform: uppercase; }}
    .frame-stage {{ position: relative; width: 100%; display: inline-block; }}
    .compare-img {{ width: 100%; max-height: 440px; object-fit: contain; display: block; border-radius: 6px; background: #06080B; }}
    .bbox-overlay {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
    .bbox-hidden .bbox-overlay {{ display: none; }}
    .img-placeholder {{ padding: 48px 16px; text-align: center; color: var(--muted); font-size: 13px; border: 1px dashed var(--border); border-radius: 8px; }}
    .filmstrip {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 8px; }}
    .thumb-card {{ background: #0A0E14; border: 1px solid var(--border); border-radius: 8px; padding: 6px; }}
    .thumb-defect {{ border-color: rgba(244, 63, 94, 0.55); }}
    .thumb-card img {{ width: 100%; height: 96px; object-fit: contain; border-radius: 4px; display: block; margin-bottom: 4px; }}
    .metrics-split {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }}
    .metric-panel {{ background: rgba(9, 12, 16, 0.55); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
    .metric-panel h5 {{ margin: 0 0 10px; font-size: 13px; color: #CBD5E1; }}
    .color-chip-grid {{ display: flex; flex-direction: column; gap: 8px; }}
    .color-chip {{ display: flex; align-items: center; gap: 10px; background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
    .swatch-pair {{ display: flex; border-radius: 6px; overflow: hidden; border: 1px solid rgba(255,255,255,0.2); flex-shrink: 0; }}
    .swatch {{ width: 22px; height: 34px; display: block; }}
    .color-meta {{ flex: 1; min-width: 0; }}
    .color-title {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 13px; }}
    .table-wrap {{ overflow-x: auto; }}
    .data-table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    .data-table th, .data-table td {{ padding: 7px 8px; text-align: left; border-bottom: 1px solid var(--border); }}
    .data-table th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }}
    .data-table.compact td, .data-table.compact th {{ padding: 4px 8px; font-size: 11.5px; }}
    .row-alert {{ background: rgba(244, 63, 94, 0.10); }}
    .ocr-ok {{ color: #6EE7B7; }}
    .ocr-err {{ background: rgba(244, 63, 94, 0.28); color: #FFE4E6; padding: 0 3px; border-radius: 3px; }}
    .ocr-miss {{ color: #FDA4AF; font-style: italic; }}
    .defect-list {{ display: flex; flex-direction: column; gap: 8px; }}
    .defect-card {{ border-radius: 8px; padding: 10px 12px; border: 1px solid var(--border); background: var(--surface-2); }}
    .defect-card.sev-critical {{ border-left: 3px solid var(--crimson); }}
    .defect-card.sev-major {{ border-left: 3px solid var(--amber); }}
    .defect-card.sev-minor {{ border-left: 3px solid var(--sky); }}
    .defect-head {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 6px; }}
    .defect-body {{ font-size: 12.5px; display: grid; gap: 3px; }}
    .label-k {{ color: var(--muted); font-weight: 600; }}
    .empty-ok {{ color: #6EE7B7; font-size: 13px; padding: 6px 0; }}
    .final-video-wrap video, .cand-video video {{ width: 100%; max-height: 460px; border-radius: 10px; background: #000; display: block; }}
    .escalation-panel {{ border-color: rgba(244, 63, 94, 0.45); background: rgba(159, 18, 57, 0.10); }}
    .escalation-inline {{ background: rgba(244, 63, 94, 0.08); border: 1px solid rgba(244, 63, 94, 0.35); border-radius: 10px; padding: 12px 14px; }}
    .escalation-inline h5 {{ margin: 0 0 6px; color: #FDA4AF; }}
    .esc-item {{ padding: 10px 0; border-bottom: 1px solid var(--border); }}
    .esc-item:last-child {{ border-bottom: none; }}
    .esc-item-head {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 6px; }}
    .esc-item-head a {{ color: var(--gold); text-decoration: none; font-weight: 700; }}
    .checklist {{ list-style: none; padding: 0; margin: 6px 0 0; display: flex; flex-direction: column; gap: 5px; font-size: 13px; }}
    .checklist label {{ display: flex; gap: 8px; align-items: flex-start; cursor: pointer; }}
    .inv-row {{ display: flex; gap: 14px; align-items: baseline; flex-wrap: wrap; padding: 6px 0; }}
    .inv-label {{ width: 140px; font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; flex-shrink: 0; }}
    .inv-list {{ display: flex; flex-wrap: wrap; gap: 8px; flex: 1; }}
    .inv-pill {{ background: var(--surface-2); border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; font-size: 12px; }}
    .inv-color {{ display: inline-flex; align-items: center; gap: 6px; background: var(--surface-2); border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; font-size: 12px; }}
    .inv-color i {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block; border: 1px solid rgba(255,255,255,0.25); }}
    .sheet-preview {{ margin-top: 12px; }}
    .sheet-preview img {{ width: 100%; max-height: 360px; object-fit: contain; border-radius: 10px; border: 1px solid var(--border); background: #0A0E14; }}
    .hard-fail-bar {{ margin-top: 10px; background: rgba(244, 63, 94, 0.14); border: 1px solid rgba(244, 63, 94, 0.45); border-radius: 8px; padding: 8px 12px; font-size: 13px; color: #FFE4E6; }}
    @media (max-width: 720px) {{
      .hero {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main class="container">
    <header class="hero">
      <div>
        <div class="kicker">Product Consistency Video Harness · 99% Metrology Report</div>
        <h1>{_esc(brand)} · {_esc(product)}</h1>
        <div class="hero-badges">
          <span class="hero-pill {status_badge_cls}">{_esc(status_label)}</span>
          <span class="mono tiny muted">RUN {_esc(run_id)}</span>
          <span class="mono tiny muted">TARGET ≥ {target_score:.1f}%</span>
        </div>
        {hard_fail_note}
        <div class="kpi-row">
          <div class="kpi">
            <div class="k">Shots Passed</div>
            <div class="v mono">{passed_shots} / {total_shots}</div>
          </div>
          <div class="kpi">
            <div class="k">Total Iterations</div>
            <div class="v mono">{total_iterations}</div>
          </div>
          <div class="kpi">
            <div class="k">Total Spend (CNY)</div>
            <div class="v mono">¥{spent_cny:.2f} <span class="tiny muted">/ ¥{cap_cny:.2f}</span></div>
          </div>
          <div class="kpi">
            <div class="k">Composite Score</div>
            <div class="v mono">{overall_score:.2f}%</div>
          </div>
        </div>
      </div>
      <div>
        {_render_score_gauge_svg(overall_score, target_score, passed)}
      </div>
    </header>

    <section class="panel">
      <div class="panel-head">
        <h2>5-Dimension Consistency Telemetry · 五维一致性得分</h2>
        <span class="mono tiny muted">Formula: 0.25 Logo + 0.25 Geometry + 0.20 Color + 0.15 Detail/Zone + 0.15 Temporal</span>
      </div>
      {_render_dimension_cards(dim_scores)}
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2>Methodology Rule Citations · 实证方法论溯源</h2>
        <span class="mono tiny muted">{len(bundle.shot_plan.methodology_refs) if bundle.shot_plan else 0} rule(s) applied</span>
      </div>
      {_render_methodology_citations(bundle.shot_plan)}
    </section>

    {_render_escalation_banner(bundle)}
    {final_video_section}
    {_render_bible_invariants(bundle, embed_images=embed_images, asset_url_prefix=asset_url_prefix)}

    {"".join(shot_sections)}
  </main>

  <script>
    document.addEventListener('change', function (evt) {{
      var target = evt.target;
      if (!target || !target.dataset || !target.dataset.bboxToggle) return;
      var stage = document.querySelector('[data-bbox-stage="' + target.dataset.bboxToggle + '"]');
      if (stage) stage.classList.toggle('bbox-hidden', !target.checked);
    }});
  </script>
</body>
</html>
"""


def generate_html_report(
    run_dir: Path | str,
    output_path: Path | str | None = None,
    *,
    embed_images: bool = True,
    asset_url_prefix: str = "",
    bible: ProductBible | None = None,
    shot_plan: ShotPlan | None = None,
    iteration_state: IterationState | None = None,
    final_audit: AuditReport | None = None,
    candidate_audits: dict[str, AuditReport] | None = None,
) -> Path:
    """Load run artifacts from `run_dir` and atomically write `audit_report.html`."""
    base = Path(run_dir).resolve()
    bundle = load_run_bundle(base) if base.is_dir() else ReportBundle(run_dir=base)
    if bible is not None:
        bundle.bible = bible
    if shot_plan is not None:
        bundle.shot_plan = shot_plan
    if iteration_state is not None:
        bundle.iteration_state = iteration_state
    if final_audit is not None:
        bundle.final_audit = final_audit
    if candidate_audits is not None:
        merged = dict(bundle.candidate_audits)
        merged.update(candidate_audits)
        bundle.candidate_audits = merged

    html_doc = render_html_report(
        bundle,
        embed_images=embed_images,
        asset_url_prefix=asset_url_prefix,
    )
    target = Path(output_path).resolve() if output_path is not None else (base / "audit_report.html")
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(html_doc)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    state_file = base / "iteration_state.json"
    if (
        state_file.is_file()
        and bundle.iteration_state is not None
        and bundle.iteration_state.assembly is not None
        and bundle.iteration_state.assembly.html_report_path != str(target)
    ):
        updated_assembly = bundle.iteration_state.assembly.model_copy(
            update={"html_report_path": str(target)}
        )
        updated_state = bundle.iteration_state.model_copy(
            update={"assembly": updated_assembly}
        )
        dump_validated_json(updated_state, state_file, schema_name="iteration_state")

    return target


__all__ = [
    "ReportBundle",
    "load_run_bundle",
    "render_html_report",
    "generate_html_report",
]
