"""Click CLI for the 99% Product Consistency Video Harness (`consistency-harness`).

Commands:
- `doctor`: secret-free host & strict base-stack readiness check (`--strict-base-stack`)
- `init-bible`: Stage 1 deterministic Product Bible + canonical asset pack extraction
- `plan`: Stage 2 consistency-aware script-to-shot planning (`--fast`, `--allow-extra-providers`)
- `run`: End-to-end 7-stage pipeline execution + automatic `audit_report.html` generation
- `inspect`: Stage 5 multi-layer audit (`--vlm-mode agent-native|cangyuan|mock|none`)
- `apply-verdict`: Stage 5b merge agent-native VLM verdict with non-overridable hard-fail veto
- `iterate`: Stage 6 surgical per-shot self-iteration & automatic `audit_report.html` refresh
- `assemble-hypit`: Stage 7 local-only Hypit SVML/SVS/SVRun assembly (NO HypiHub!) + FFmpeg fallback
- `report`: Generate/refresh `audit_report.html` and print terminal consistency summary
- dashboard / ui: Serve the read-only local run dashboard
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any

import click

from consistency_harness import __version__
from consistency_harness.assembly.composer import AssemblyError
from consistency_harness.assembly.hypit_composer import assemble_with_hypit
from consistency_harness.bible.extractor import GateG1Error, extract_product_bible
from consistency_harness.config import (
    BudgetExceededError,
    HarnessConfig,
    HypiHubForbiddenError,
    LiveApiDisabledError,
    UnauthorizedProviderError,
)
from consistency_harness.inspector.scorer import ConsistencyInspector, apply_vlm_verdict
from consistency_harness.models import (
    AspectRatio,
    AssemblyState,
    AuditDecision,
    IterationState,
    MaterialFinish,
    ProductBible,
    ProviderName,
    RepairLevel,
    Resolution,
    Rigidity,
    RunStatus,
    ShotPlan,
    ShotStrategy,
    utc_now,
)
from consistency_harness.planner.shot_planner import plan_shots
from consistency_harness.providers.registry import ProviderRegistry
from consistency_harness.reporting.html_report import generate_html_report, load_run_bundle
from consistency_harness.schema_utils import dump_validated_json, validate_json_file

_PYTHON_STACK_PACKAGES: tuple[str, ...] = (
    "pydantic",
    "jsonschema",
    "Pillow",
    "numpy",
    "httpx",
    "click",
    "fastapi",
    "uvicorn",
    "python-dotenv",
    "python-multipart",
    "PyYAML",
)

_IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"})


def collect_doctor_report(
    runs_dir: Path | None = None,
    *,
    strict_base_stack: bool = False,
    model_profile: str | None = None,
) -> dict[str, Any]:
    """Build a strictly secret-free host diagnostics payload shared by CLI and Web UI."""
    config = _load_config(runs_dir=runs_dir, model_profile=model_profile)
    registry = ProviderRegistry(config)
    base = registry.doctor(strict_base_stack=strict_base_stack)

    pkg_versions: dict[str, str | None] = {}
    for pkg in _PYTHON_STACK_PACKAGES:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    base["harness_version"] = __version__
    base["python"] = {
        "version": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": pkg_versions,
    }
    base["paths"] = {
        "project_root": str(config.paths.project_root),
        "runs_dir": str(config.paths.runs_dir),
        "schemas_dir": str(config.paths.schemas_dir),
        "base_stack_path": str(config.paths.base_stack_path),
    }
    return base


def parse_defect_scenarios(entries: tuple[str, ...] | list[str]) -> dict[str, str]:
    """Parse `--defect-scenario shot_01=logo_garble` (or comma-separated pairs) into a dict."""
    scenarios: dict[str, str] = {}
    for raw in entries:
        if not raw or not raw.strip():
            continue
        for token in raw.split(","):
            piece = token.strip()
            if not piece:
                continue
            if "=" in piece:
                shot_key, scenario = piece.split("=", 1)
                shot_key = shot_key.strip()
                scenario = scenario.strip()
                if shot_key and scenario:
                    scenarios[shot_key] = scenario
            else:
                scenarios["all"] = piece
    return scenarios


def _load_bible_file(path: Path) -> ProductBible:
    data = json.loads(path.read_text(encoding="utf-8"))
    return ProductBible.model_validate(data)


def _load_shot_plan_file(path: Path) -> ShotPlan:
    data = json.loads(path.read_text(encoding="utf-8"))
    return ShotPlan.model_validate(data)


def _print_route_issues(plan: ShotPlan) -> None:
    for shot_id, issue in plan.metadata.get("route_issues", {}).items():
        click.echo(f"Blocked {shot_id} — {issue}")


def _print_run_terminal_summary(run_dir: Path, html_path: Path) -> None:
    bundle = load_run_bundle(run_dir)
    state = bundle.iteration_state
    bible = bundle.bible

    click.echo("=" * 72)
    title = (
        f"{bible.brand_name} · {bible.product_name}"
        if bible is not None
        else run_dir.name
    )
    click.echo(f"Product Consistency Harness Report — {title}")
    click.echo("=" * 72)

    if bundle.shot_plan and (route := bundle.shot_plan.metadata.get("model_route")):
        click.echo(f"Profile      : {route['profile']} · {route['image']} / {route['video']} / {route['vision_api']}")
        click.echo(f"Est. Cost    : ¥{bundle.shot_plan.cost_estimate.total_cny:.4f}")
        _print_route_issues(bundle.shot_plan)
    if state is not None:
        if pending := state.metadata.get("pending_review"):
            bundle_dir = Path(pending["path"]).parent
            click.echo(f"Review required ({pending['stage']}) — {bundle_dir / 'agent_vlm_prompt.md'}")
        if bundle.shot_plan and (missing := bundle.shot_plan.metadata.get("missing_views")):
            click.echo(f"Missing reference views — {missing}")
        passed_shots = sum(1 for s in state.shots if s.status.value == "PASSED")
        total_attempts = sum(len(s.candidates) for s in state.shots)
        click.echo(
            f"Run ID       : {state.run_id}\n"
            f"Status       : {state.status.value}\n"
            f"Target Gate  : >= {state.config.target_score:.1f}%\n"
            f"Shots Passed : {passed_shots}/{len(state.shots)}  (total attempts: {total_attempts})\n"
            f"Budget Spend : ¥{state.budget.spent_cny:.2f} / ¥{state.config.max_total_spend_cny:.2f}"
        )
        click.echo("-" * 72)
        click.echo(f"{'Shot':<10} {'Status':<11} {'Best':>7} {'Attempts':>9} {'Trajectory'}")
        for shot in state.shots:
            traj = " -> ".join(
                f"v{c.attempt_index}:{c.composite_score:.1f}"
                + ("*" if c.selected_as_best else "")
                for c in shot.candidates
            ) or "(none)"
            click.echo(
                f"{shot.shot_id:<10} {shot.status.value:<11} {shot.best_score:>6.2f}% "
                f"{len(shot.candidates):>5}/{shot.max_attempts:<3} {traj}"
            )
        if state.assembly and state.assembly.assembled_video_path:
            click.echo("-" * 72)
            click.echo(f"Final Video  : {state.assembly.assembled_video_path}")
            if state.assembly.final_score is not None:
                click.echo(f"Final Score  : {state.assembly.final_score:.2f}%")
    elif bundle.final_audit is not None:
        fa = bundle.final_audit
        click.echo(
            f"Audit ID     : {fa.audit_id}\n"
            f"Decision     : {fa.decision.value}\n"
            f"Score        : {fa.composite_score:.2f}% (target >= {fa.target_score:.1f}%)\n"
            f"Defects      : C={fa.defect_counts.critical} M={fa.defect_counts.major} m={fa.defect_counts.minor}"
        )
    click.echo(f"HTML Report  : {html_path}")
    click.echo("=" * 72)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(version=__version__, prog_name="consistency-harness")
def cli() -> None:
    """99% Product Consistency Video Generation, Inspection & Self-Iteration Harness."""


def _load_config(**kwargs: Any) -> HarnessConfig:
    try:
        return HarnessConfig.load(**kwargs)
    except (OSError, ValueError, PermissionError) as exc:
        raise click.ClickException(str(exc)) from exc


def _profile_option(command):
    return click.option("--profile", "model_profile", help="Named model profile from the local catalog.")(command)


@cli.command("models")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable routes, limits and estimates.")
def models_cmd(as_json: bool) -> None:
    """List the available image, video and API review routes without calling providers."""
    cfg = _load_config()
    profiles = []
    for name in cfg.profile_names:
        route = _load_config(model_profile=name, fast_mode=False)
        spec = route.base_stack
        if as_json:
            profiles.append({
                **spec.route_summary(), "fast_video": spec.autodl_fast_workflow_id or None,
                "image_max_refs": spec.cangyuan_image_default_max_refs,
                "video_max_refs": spec.autodl_max_ref_images,
                "video_max_seconds": spec.autodl_max_duration_sec,
                "resolutions": spec.autodl_allowed_resolutions,
                "image_cny": spec.cangyuan_image_default_cost_cny,
                "video_cny_per_sec": spec.autodl_pricing_cny_per_sec,
                "vision_cny": spec.vision_cost_cny,
                "credentials_present": {
                    "image": route.cangyuan.image_configured, "video": route.autodl.configured,
                    "vision": route.cangyuan.vlm_configured, "staging": route.r2.configured,
                },
            })
            continue
        names = spec.channel_names
        marker = "*" if name == cfg.base_stack.profile_name else " "
        click.echo(f"{marker} {name}   image={names['image']}/{spec.cangyuan_image_default_model}   "
                   f"video={names['video']}/{spec.autodl_default_workflow_id}   "
                   f"fast={spec.autodl_fast_workflow_id or 'unavailable'}   "
                   f"vision-api={names['vision']}/{spec.cangyuan_vlm_default_model}")

    if as_json:
        click.echo(json.dumps({"default": cfg.base_stack.profile_name, "profiles": profiles}, ensure_ascii=False))


@cli.command("status")
@click.option("--run-dir", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Machine-readable handoff for the host agent.")
def status_cmd(run_dir: Path, as_json: bool) -> None:
    """Read the persisted state and next agent action without spending or mutating anything."""
    from .reporting.progress import progress

    bundle = load_run_bundle(run_dir, include_candidates=False)
    state = bundle.iteration_state
    if not state:
        raise click.ClickException("No readable iteration_state.json in this run.")
    data = {"run_id": state.run_id, "status": state.status.value, **progress(bundle)}
    if data["review"]:
        data["review"]["report"] = state.metadata["pending_review"].get("path")
    if as_json:
        click.echo(json.dumps(data, ensure_ascii=False))
    else:
        click.echo(f"{state.run_id} · {state.status.value} · {data['passed_shots']}/{data['shot_count']} "
                   f"· ¥{data['spent_cny']:.4f} · {data['next_action']}")


@cli.command("doctor")
@_profile_option
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit diagnostics as JSON.")
@click.option(
    "--strict-base-stack",
    is_flag=True,
    default=False,
    help="Validate strict Hypit (NO HypiHub) + Cangyuan + AutoDL base-stack readiness.",
)
@click.option(
    "--runs-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override runs directory path for status display.",
)
def doctor_cmd(model_profile: str | None, as_json: bool, strict_base_stack: bool, runs_dir: Path | None) -> None:
    """Check local binaries, Python stack, base-stack policy, and provider key presence (secret-free)."""
    report = collect_doctor_report(runs_dir=runs_dir, strict_base_stack=strict_base_stack, model_profile=model_profile)
    if as_json:
        click.echo(json.dumps(report, ensure_ascii=False, indent=2))
        if strict_base_stack and not report.get("strict_base_stack_passed", False):
            raise SystemExit(1)
        return

    bs = report.get("base_stack") or {}
    click.echo(f"Model profile      : {report['model_route']['profile']}")
    click.echo(f"Product Consistency Harness v{report['harness_version']} — Host Doctor")
    click.echo("-" * 68)
    click.echo(
        f"Base Stack         : {bs.get('stack_name', 'product_default')} "
        f"(config={'OK' if bs.get('config_loaded') else 'MISSING'}, "
        f"forbid_hypihub={bs.get('forbid_hypihub')}, "
        f"allow_extra_providers={bs.get('allow_extra_providers')})\n"
        f"Offline Mock Ready : {'YES' if report['ready_for_offline'] else 'NO'}\n"
        f"Live Base Ready    : {'YES' if report['ready_for_live'] else 'NO'}\n"
        f"Local OCR Ready    : {'YES' if report['ocr_ready'] else 'NO'}\n"
        f"HypiHub Zero-Route : {'VERIFIED' if bs.get('hypihub_zero_routing_verified') else 'VIOLATION'}\n"
        f"Strict Base-Stack  : {'PASS' if report.get('strict_base_stack_passed') else 'FAIL'}\n"
        f"Python             : {report['python']['version']} ({report['python']['executable']})"
    )

    click.echo("\nLocal Binaries:")
    for name, info in report["binaries"].items():
        status = "OK" if info["available"] else "MISSING"
        detail = info["version"] or info["path"] or "not found on PATH"
        click.echo(f"  [{status:<7}] {name:<10} {detail}")

    click.echo("\nBase-Stack Credential Files & Skills (existence ONLY — secret values never printed):")
    for label, finfo in (bs.get("credential_files") or {}).items():
        status = "PRESENT" if finfo.get("exists") else "MISSING"
        click.echo(f"  [{status:<7}] {label:<22} {finfo.get('path')}")
    skills_found = bs.get("hypit_skills_installed") or []
    click.echo(
        f"  [{'OK' if skills_found else 'MISSING':<7}] {'hypit_skill':<22} "
        + (", ".join(skills_found) if skills_found else "not installed")
    )

    click.echo("\nPython Stack:")
    for pkg, ver in report["python"]["packages"].items():
        status = "OK" if ver else "MISSING"
        click.echo(f"  [{status:<7}] {pkg:<18} {ver or 'not installed'}")

    click.echo("\nProviders (env key names ONLY — secret values never displayed):")
    for name, pinfo in report["providers"].items():
        status = "READY" if pinfo["configured"] else "UNSET"
        present = ", ".join(pinfo.get("present_env_keys", [])) or "none"
        missing = ", ".join(pinfo.get("missing_env_keys", []))
        extra = f"present=[{present}]"
        if missing:
            extra += f" missing=[{missing}]"
        click.echo(f"  [{status:<7}] {name:<16} {extra}")

    routing = report["auto_routing"]
    click.echo(
        f"\nAuto Routing: image={routing['image']} ({routing.get('cangyuan_image_default')}) | "
        f"video={routing['video']} ({routing.get('autodl_workflow')}) | "
        f"vlm={routing['vlm']} (fallback={routing.get('vlm_fallback')}) | "
        f"assembly={routing.get('assembly')}"
    )

    warnings = bs.get("warnings") or []
    if warnings:
        click.echo("\nWarnings:")
        for w in warnings:
            click.echo(f"  [WARN] {w}")

    issues = bs.get("issues") or []
    if issues:
        click.echo("\nStrict Base-Stack Issues:")
        for iss in issues:
            click.echo(f"  [FAIL] {iss}")

    if strict_base_stack and not report.get("strict_base_stack_passed", False):
        raise click.ClickException(
            "Strict base-stack verification FAILED: " + "; ".join(issues)
        )


@cli.command("verify-delivery")
@click.option("--run-dir", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
def verify_delivery_cmd(run_dir: Path) -> None:
    """Read-only verification of source, anchor, clip and final audit evidence."""
    from .controller.delivery import verify_delivery

    try:
        click.echo(json.dumps(verify_delivery(run_dir.resolve()), indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command("lock-masters")
@click.option("--assets", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--reviewed-by", required=True, help="Reviewer who checked the entire group together.")
def lock_masters_cmd(assets: Path, reviewed_by: str) -> None:
    """Record a joint review of all photos and product_truth.json."""
    from .bible.masters import lock_masters

    try:
        click.echo(str(lock_masters(assets, reviewed_by)))
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command("init-bible")
@click.option(
    "--assets",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory containing product reference photos.",
)
@click.option("--product-name", required=True, type=str, help="Product display name.")
@click.option("--brand", required=True, type=str, help="Exact brand name to lock.")
@click.option(
    "--out",
    required=True,
    type=click.Path(path_type=Path),
    help="Output run directory (or target product_bible.json path).",
)
@click.option("--category", default="consumer_product", show_default=True, type=str)
@click.option(
    "--must-text",
    "must_texts",
    multiple=True,
    help="Exact packaging/logo text string to preserve (repeatable).",
)
@click.option(
    "--forbidden-text",
    "forbidden_texts",
    multiple=True,
    help="Forbidden text string/watermark to veto (repeatable).",
)
@click.option(
    "--aspect-ratio",
    default=AspectRatio.R_9_16.value,
    show_default=True,
    type=click.Choice([r.value for r in AspectRatio]),
)
@click.option(
    "--rigidity",
    default=Rigidity.RIGID.value,
    show_default=True,
    type=click.Choice([r.value for r in Rigidity]),
)
@click.option(
    "--finish",
    default=MaterialFinish.MATTE.value,
    show_default=True,
    type=click.Choice([m.value for m in MaterialFinish]),
)
@click.option("--no-ocr", is_flag=True, default=False, help="Skip local OCR extraction.")
def init_bible_cmd(
    assets: Path,
    product_name: str,
    brand: str,
    out: Path,
    category: str,
    must_texts: tuple[str, ...],
    forbidden_texts: tuple[str, ...],
    aspect_ratio: str,
    rigidity: str,
    finish: str,
    no_ocr: bool,
) -> None:
    """Stage 1: Extract immutable Product Bible & canonical reference pack."""
    out_dir = out.parent if out.suffix.lower() == ".json" else out
    try:
        bible = extract_product_bible(
            assets,
            product_name=product_name,
            brand_name=brand,
            category=category,
            output_dir=out_dir,
            rigidity=Rigidity(rigidity),
            default_finish=MaterialFinish(finish),
            must_preserve_texts=list(must_texts) or None,
            forbidden_texts=list(forbidden_texts) or None,
            target_aspect_ratio=AspectRatio(aspect_ratio),
            enable_ocr=not no_ocr,
        )
    except (GateG1Error, FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    saved_path = out if out.suffix.lower() == ".json" else (out_dir / "product_bible.json")
    if out.suffix.lower() == ".json" and saved_path.resolve() != (out_dir / "product_bible.json").resolve():
        dump_validated_json(bible, saved_path, schema_name="product_bible")

    colors = ", ".join(f"{c.part_name}={c.hex}" for c in bible.invariants.color_palette)
    texts = ", ".join(f'"{t.exact_text}"' for t in bible.invariants.must_preserve_text)
    click.echo(f"Gate G1      : {'PASS' if bible.gate_g1_status.passed else 'BLOCKED'}")
    click.echo(f"Product ID   : {bible.product_id}")
    click.echo(f"Assets       : {len(bible.assets)} (incl. canonical sheet & alpha cutout)")
    click.echo(f"Palette      : {colors}")
    click.echo(f"Locked Text  : {texts}")
    click.echo(f"Manifest SHA : {bible.canonical_pack.manifest_sha256[:20]}...")
    click.echo(f"Saved Bible  : {saved_path.resolve()}")


@cli.command("plan")
@_profile_option
@click.option(
    "--bible",
    "bible_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to product_bible.json.",
)
@click.option(
    "--script",
    "script_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to video script (.txt, .md, or .json).",
)
@click.option(
    "--out",
    "out_path",
    required=True,
    type=click.Path(path_type=Path),
    help="Destination path for shot_plan.json.",
)
@click.option(
    "--aspect-ratio",
    default=AspectRatio.R_9_16.value,
    show_default=True,
    type=click.Choice([r.value for r in AspectRatio]),
)
@click.option(
    "--resolution",
    default=Resolution.P768.value,
    show_default=True,
    type=click.Choice([r.value for r in Resolution]),
)
@click.option("--fps", default=24, show_default=True, type=int)
@click.option(
    "--provider",
    default=None,
    type=str,
    help="Optional provider override (base stack: auto, autodl, cangyuan, local_composite, mock).",
)
@click.option(
    "--fast",
    "fast_mode",
    is_flag=True,
    default=False,
    help="Use the selected profile’s fast video workflow.",
)
@click.option(
    "--allow-extra-providers",
    is_flag=True,
    default=False,
    help="Explicitly authorize non-base-stack third-party providers for this session.",
)
@click.option("--max-spend-cny", default=30.0, show_default=True, type=float)
def plan_cmd(
    model_profile: str | None,
    bible_path: Path,
    script_path: Path,
    out_path: Path,
    aspect_ratio: str,
    resolution: str,
    fps: int,
    provider: str | None,
    fast_mode: bool,
    allow_extra_providers: bool,
    max_spend_cny: float,
) -> None:
    """Stage 2: Compile Product Bible + script into a consistency-aware ShotPlan."""
    try:
        cfg = _load_config(
            model_profile=model_profile,
            fast_mode=fast_mode,
            allow_extra_providers=allow_extra_providers,
        )
        if provider is not None:
            cfg.validate_provider_allowed(provider)

        bible = _load_bible_file(bible_path)
        raw_script = script_path.read_text(encoding="utf-8")
        script_input: Any = (
            json.loads(raw_script) if script_path.suffix.lower() == ".json" else raw_script
        )
        provider_override = (
            None if (provider is None or provider.strip().lower() == "auto") else ProviderName(provider.strip().lower())
        )
        plan = plan_shots(
            bible,
            script_input,
            aspect_ratio=AspectRatio(aspect_ratio),
            resolution=Resolution(resolution),
            fps=fps,
            budget_cap_cny=max_spend_cny,
            provider_override=provider_override,
            fast_mode=fast_mode,
            base_stack=cfg.base_stack,
            output_path=out_path,
        )
    except (OSError, ValueError, HypiHubForbiddenError, UnauthorizedProviderError) as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Plan ID      : {plan.plan_id}")
    click.echo(f"Shots        : {len(plan.shots)} ({plan.global_spec.target_total_duration_sec:.1f}s total)")
    click.echo(
        f"Profile      : {cfg.base_stack.profile_name} · {cfg.autodl.active_workflow_id}"
    )
    click.echo(
        f"Est. Cost    : ¥{plan.cost_estimate.total_cny:.2f} / ¥{plan.cost_estimate.budget_cap_cny:.2f} "
        f"({'within budget' if plan.cost_estimate.within_budget else 'OVER BUDGET'})"
    )
    click.echo(
        f"Methodology  : {', '.join(r.rule_id for r in plan.methodology_refs) or 'none'}"
    )
    for s in plan.shots:
        click.echo(
            f"  {s.shot_id} | {s.duration_sec:>4.1f}s | {s.risk_tier.value:<9} | "
            f"{s.shot_strategy.value:<22} | {s.provider.value}/{s.model}"
        )
    _print_route_issues(plan)
    click.echo(f"Saved Plan   : {out_path.resolve()}")


@cli.command("run")
@_profile_option
@click.option(
    "--assets",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory containing product reference photos.",
)
@click.option(
    "--script",
    "script_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to video script file.",
)
@click.option("--product-name", required=True, type=str, help="Product display name.")
@click.option("--brand", required=True, type=str, help="Exact brand name.")
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(path_type=Path),
    help="Run output directory.",
)
@click.option(
    "--provider",
    default="mock",
    show_default=True,
    type=str,
    help="Generation provider (base stack: mock, local_composite, auto, autodl, cangyuan).",
)
@click.option(
    "--live",
    is_flag=True,
    default=False,
    help="Explicitly authorize paid live API providers.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Run Stages 1-2 planning & cost estimation only without generation.",
)
@click.option(
    "--fast",
    "fast_mode",
    is_flag=True,
    default=False,
    help="Use the selected profile’s fast video workflow.",
)
@click.option(
    "--allow-extra-providers",
    is_flag=True,
    default=False,
    help="Explicitly authorize non-base-stack third-party providers for this session.",
)
@click.option("--target-score", default=99.0, show_default=True, type=float)
@click.option("--max-iterations", default=5, show_default=True, type=int)
@click.option("--max-spend-cny", default=30.0, show_default=True, type=float)
@click.option(
    "--defect-scenario",
    "defect_scenarios_raw",
    multiple=True,
    help="Mock defect simulation entry like `shot_01=logo_garble` (repeatable).",
)
@click.option(
    "--must-text",
    "must_texts",
    multiple=True,
    help="Exact packaging/logo text string to lock (repeatable).",
)
@click.option(
    "--forbidden-text",
    "forbidden_texts",
    multiple=True,
    help="Forbidden text/watermark string to veto (repeatable).",
)
@click.option(
    "--aspect-ratio",
    default=AspectRatio.R_9_16.value,
    show_default=True,
    type=click.Choice([r.value for r in AspectRatio]),
)
def run_cmd(
    model_profile: str | None,
    assets: Path,
    script_path: Path,
    product_name: str,
    brand: str,
    out_dir: Path,
    provider: str,
    live: bool,
    dry_run: bool,
    fast_mode: bool,
    allow_extra_providers: bool,
    target_score: float,
    max_iterations: int,
    max_spend_cny: float,
    defect_scenarios_raw: tuple[str, ...],
    must_texts: tuple[str, ...],
    forbidden_texts: tuple[str, ...],
    aspect_ratio: str,
) -> None:
    """Run the full 7-stage 99% Consistency Harness pipeline and emit audit_report.html."""
    from consistency_harness.controller.pipeline import HarnessPipeline

    script_text = script_path.read_text(encoding="utf-8")
    defect_scenarios = parse_defect_scenarios(defect_scenarios_raw)

    config = _load_config(
        model_profile=model_profile,
        allow_live_apis=live,
        dry_run=dry_run,
        max_total_spend_cny=max_spend_cny,
        target_score=target_score,
        max_iterations_per_shot=max_iterations,
        fast_mode=fast_mode,
        allow_extra_providers=allow_extra_providers,
    )
    pipeline = HarnessPipeline(config=config)

    try:
        config.validate_provider_allowed(provider)
        result = pipeline.run(
            assets_dir=assets,
            script_text=script_text,
            run_dir=out_dir,
            product_name=product_name,
            brand=brand,
            provider=provider,
            target_score=target_score,
            max_iterations=max_iterations,
            max_spend_cny=max_spend_cny,
            dry_run=dry_run,
            defect_scenarios=defect_scenarios or None,
            must_preserve_text=list(must_texts) or None,
            forbidden_text=list(forbidden_texts) or None,
            aspect_ratio=aspect_ratio,
            fast_mode=fast_mode,
            allow_extra_providers=allow_extra_providers,
        )
    except (
        GateG1Error,
        LiveApiDisabledError,
        BudgetExceededError,
        HypiHubForbiddenError,
        UnauthorizedProviderError,
        ValueError,
        RuntimeError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc

    html_path = generate_html_report(
        result.run_dir,
        bible=result.bible,
        shot_plan=result.shot_plan,
        iteration_state=result.iteration_state,
        final_audit=result.final_audit_report,
    )
    _print_run_terminal_summary(result.run_dir, html_path)


@cli.command("inspect")
@_profile_option
@click.option(
    "--bible",
    "bible_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to product_bible.json.",
)
@click.option(
    "--video",
    "video_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to candidate video (.mp4) or keyframe image (.png/.jpg).",
)
@click.option(
    "--out",
    "out_path",
    required=True,
    type=click.Path(path_type=Path),
    help="Output path for audit_report.json (or directory).",
)
@click.option(
    "--shot-plan",
    "shot_plan_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional shot_plan.json for shot-specific overrides.",
)
@click.option("--shot-id", default=None, type=str, help="Optional shot_id inside shot_plan.json.")
@click.option("--target-score", default=99.0, show_default=True, type=float)
@click.option("--sample-fps", default=2.0, show_default=True, type=float)
@click.option(
    "--vlm-mode",
    default=None,
    type=click.Choice(["agent-native", "profile-api", "cangyuan", "mock", "none"]),
    help="VLM inspection mode (`agent-native` runs Layer A+B and emits NEEDS_AGENT_VLM_REVIEW bundle).",
)
@click.option(
    "--vlm-provider",
    default="none",
    show_default=True,
    type=str,
    help="Legacy/explicit VLM provider (`none`, `mock`, `agent-native`, `cangyuan`, `auto`, or extra).",
)
@click.option(
    "--allow-extra-providers",
    is_flag=True,
    default=False,
    help="Explicitly authorize non-base-stack third-party VLM providers for this session.",
)
@click.option("--live", is_flag=True, default=False, help="Authorize paid live VLM provider.")
def inspect_cmd(
    model_profile: str | None,
    bible_path: Path,
    video_path: Path,
    out_path: Path,
    shot_plan_path: Path | None,
    shot_id: str | None,
    target_score: float,
    sample_fps: float,
    vlm_mode: str | None,
    vlm_provider: str,
    allow_extra_providers: bool,
    live: bool,
) -> None:
    """Stage 5: Audit a video clip or keyframe against a locked Product Bible."""
    try:
        bible = _load_bible_file(bible_path)
        shot_spec = None
        if shot_plan_path is not None:
            plan = _load_shot_plan_file(shot_plan_path)
            shot_spec = plan.get_shot(shot_id) if shot_id else plan.shots[0]

        effective_vlm = (vlm_mode or vlm_provider or "none").strip().lower()
        if effective_vlm == "profile-api":
            effective_vlm = "cangyuan"
        agent_native_mode = effective_vlm in {"agent-native", "agent_native"}

        vlm = None
        if effective_vlm != "none" and not agent_native_mode:
            cfg = _load_config(
                model_profile=model_profile,
                allow_live_apis=live,
                allow_extra_providers=allow_extra_providers,
            )
            cfg.validate_provider_allowed(effective_vlm)
            vlm = ProviderRegistry(cfg).get_vlm_provider(effective_vlm)

        work_dir = out_path if out_path.suffix.lower() != ".json" else out_path.parent
        work_dir.mkdir(parents=True, exist_ok=True)
        inspector = ConsistencyInspector(target_score=target_score, save_report_json=False)

        if video_path.suffix.lower() in _IMAGE_SUFFIXES:
            report = inspector.inspect_keyframe(
                bible,
                shot_spec,
                video_path,
                work_dir,
                vlm_provider=vlm,
                target_score=target_score,
                agent_native_vlm=agent_native_mode,
            )
        else:
            report = inspector.inspect_video(
                bible,
                shot_spec,
                video_path,
                work_dir,
                vlm_provider=vlm,
                target_score=target_score,
                sample_fps=sample_fps,
                agent_native_vlm=agent_native_mode,
            )

        target_json = out_path if out_path.suffix.lower() == ".json" else (work_dir / "audit_report.json")
        dump_validated_json(report, target_json, schema_name="audit_report")
    except (
        OSError,
        ValueError,
        LiveApiDisabledError,
        HypiHubForbiddenError,
        UnauthorizedProviderError,
        RuntimeError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Audit ID     : {report.audit_id}")
    if report.decision == AuditDecision.NEEDS_AGENT_VLM_REVIEW:
        click.echo("Status       : NEEDS_AGENT_VLM_REVIEW")
        click.echo(f"Decision     : {report.decision.value} (Awaiting host agent-native multimodal verdict)")
        click.echo(f"Det. Report  : {report.metadata.get('deterministic_report_path')}")
        click.echo(f"VLM Prompt   : {report.metadata.get('agent_vlm_prompt_path')}")
        if report.contact_sheet_path:
            click.echo(f"ContactSheet : {report.contact_sheet_path}")
    else:
        click.echo(f"Decision     : {report.decision.value} ({'PASS' if report.passed else 'FAIL'})")
    click.echo(
        f"Score        : {report.composite_score:.2f}% "
        f"(raw={report.raw_weighted_score:.2f}%, target>={report.target_score:.1f}%)"
    )
    click.echo(
        f"Dimensions   : logo={report.dimension_scores.brand_logo_text.score:.1f} | "
        f"geom={report.dimension_scores.geometry_silhouette.score:.1f} | "
        f"color={report.dimension_scores.color_material.score:.1f} | "
        f"zone={report.dimension_scores.detail_zone_ownership.score:.1f} | "
        f"temp={report.dimension_scores.temporal_stability.score:.1f}"
    )
    click.echo(
        f"Defects      : critical={report.defect_counts.critical}, "
        f"major={report.defect_counts.major}, minor={report.defect_counts.minor}"
    )
    click.echo(f"Saved Audit  : {target_json.resolve()}")


@cli.command("apply-verdict")
@click.option(
    "--report",
    "--audit",
    "report_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to deterministic audit_report.json / deterministic_report.json.",
)
@click.option(
    "--verdict",
    "verdict_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to buyer_verdict.json emitted by host agent-native Gemini or independent auditor.",
)
@click.option(
    "--out",
    "out_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Output merged audit_report.json path (defaults to <report_dir>/audit_report.json).",
)
@click.option(
    "--bible",
    "bible_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional product_bible.json for reference asset linking.",
)
def apply_verdict_cmd(
    report_path: Path,
    verdict_path: Path,
    out_path: Path | None,
    bible_path: Path | None,
) -> None:
    """Stage 5b: Merge agent-native VLM verdict and strictly enforce non-overridable hard-fail vetoes."""
    try:
        bible = _load_bible_file(bible_path) if bible_path is not None else None
        target_out = out_path if out_path is not None else (report_path.parent / "audit_report.json")
        merged = apply_vlm_verdict(
            report_path,
            verdict_path,
            out_path=target_out,
            bible=bible,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Audit ID     : {merged.audit_id}")
    click.echo(f"Decision     : {merged.decision.value} ({'PASS' if merged.passed else 'FAIL'})")
    click.echo(
        f"Score        : {merged.composite_score:.2f}% "
        f"(raw={merged.raw_weighted_score:.2f}%, target>={merged.target_score:.1f}%)"
    )
    click.echo(
        f"Hard-Fail    : {'TRIGGERED (capped <=85.0)' if merged.hard_fail_triggered else 'NONE'}"
    )
    click.echo(
        f"Defects      : critical={merged.defect_counts.critical}, "
        f"major={merged.defect_counts.major}, minor={merged.defect_counts.minor}"
    )
    click.echo(f"Saved Audit  : {target_out.resolve()}")


@cli.command("assemble-hypit")
@click.option(
    "--run-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Run directory containing winning shot clips and iteration_state.json.",
)
@click.option(
    "--out",
    "out_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Destination MP4 path (defaults to <run-dir>/final/assembled.mp4).",
)
@click.option("--burn-subtitles", is_flag=True, default=False, help="Burn local post-gen subtitles.")
@click.option("--cta", "cta_text", default=None, type=str, help="Optional deterministic post-gen CTA banner.")
@click.option(
    "--audio",
    "audio_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional external local audio track (MP3/WAV/AAC).",
)
@click.option(
    "--no-ffmpeg-fallback",
    is_flag=True,
    default=False,
    help="Fail instead of falling back to local FFmpeg if Hypit local build fails.",
)
def assemble_hypit_cmd(
    run_dir: Path,
    out_path: Path | None,
    burn_subtitles: bool,
    cta_text: str | None,
    audio_path: Path | None,
    no_ffmpeg_fallback: bool,
) -> None:
    """Stage 7: Assemble winning shot clips locally via Hypit (NO HypiHub!) with FFmpeg fallback."""
    try:
        cfg = HarnessConfig.load()
        res = assemble_with_hypit(
            run_dir,
            output_path=out_path,
            config=cfg,
            burn_subtitles=burn_subtitles,
            cta_overlay_text=cta_text,
            audio_path=audio_path,
            allow_ffmpeg_fallback=not no_ffmpeg_fallback,
        )

        # Update iteration_state.json assembly path cleanly when present
        state_path = run_dir / "iteration_state.json"
        if state_path.is_file():
            state = IterationState.model_validate(validate_json_file("iteration_state", state_path))
            existing_asm = state.assembly
            state.assembly = AssemblyState(
                assembled_video_path=str(res.output_path),
                final_audit_report_path=None,
                html_report_path=existing_asm.html_report_path if existing_asm else None,
                final_score=None,
                passed=False,
                assembled_at=utc_now(),
            )
            state.status = RunStatus.ESCALATED_PARTIAL
            state.metadata["assembly_engine"] = res.engine
            if res.build_id:
                state.metadata["hypit_build_id"] = res.build_id
            state.updated_at = utc_now()
            dump_validated_json(state, state_path, schema_name="iteration_state")
    except (AssemblyError, HypiHubForbiddenError, OSError, ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Engine       : {res.engine} (verified_no_hypihub={res.verified_no_hypihub})")
    if res.build_id:
        click.echo(f"Hypit Build  : {res.build_id}")
    if res.fallback_reason:
        click.echo(f"FallbackNote : {res.fallback_reason}")
    click.echo(f"Hypit Proj   : {res.hypit_project_dir}")
    click.echo(
        f"Output Video : {res.output_path} ({res.width}x{res.height}, {res.fps:.1f}fps, "
        f"{res.duration_sec:.2f}s, {res.codec})"
    )


@cli.command("resume")
@_profile_option
@click.option("--run-dir", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--live", is_flag=True, help="Authorize additional paid calls for this invocation.")
@click.option("--allow-extra-providers", is_flag=True, help="Authorize the selected external channel for this session.")
def resume_cmd(model_profile: str | None, run_dir: Path, live: bool, allow_extra_providers: bool) -> None:
    """Continue from the exact audited media after apply-verdict."""
    from consistency_harness.controller.pipeline import HarnessPipeline

    try:
        result = HarnessPipeline(config=_load_config(
            model_profile=model_profile, allow_live_apis=live, allow_extra_providers=allow_extra_providers,
        )).resume(run_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    html = generate_html_report(run_dir, iteration_state=result.iteration_state,
                                final_audit=result.final_audit_report)
    _print_run_terminal_summary(run_dir, html)


@cli.command("iterate")
@_profile_option
@click.option(
    "--run-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Existing run directory containing iteration_state.json.",
)
@click.option("--shot", "shot_id", required=True, type=str, help="Target shot_id (e.g. shot_01).")
@click.option(
    "--force-level",
    default=None,
    type=click.Choice([lvl.value for lvl in RepairLevel]),
    help="Force a specific repair escalation level (L1..L5).",
)
@click.option("--prompt-override", default=None, type=str, help="Custom prompt override text.")
@click.option(
    "--strategy-override",
    default=None,
    type=click.Choice([s.value for s in ShotStrategy]),
    help="Optional shot strategy override.",
)
@click.option(
    "--provider-override",
    default=None,
    type=str,
    help="Optional provider override (base stack: auto, autodl, local_composite, mock).",
)
@click.option("--max-extra-iterations", default=2, show_default=True, type=int)
@click.option("--live", is_flag=True, default=False, help="Authorize paid live API providers.")
@click.option("--fast", "fast_mode", is_flag=True, default=False, help="Use the selected profile’s fast video workflow.")
@click.option(
    "--allow-extra-providers",
    is_flag=True,
    default=False,
    help="Authorize non-base-stack third-party providers for this session.",
)
def iterate_cmd(
    model_profile: str | None,
    run_dir: Path,
    shot_id: str,
    force_level: str | None,
    prompt_override: str | None,
    strategy_override: str | None,
    provider_override: str | None,
    max_extra_iterations: int,
    live: bool,
    fast_mode: bool,
    allow_extra_providers: bool,
) -> None:
    """Stage 6: Surgically re-iterate a single shot and refresh audit_report.html."""
    from consistency_harness.controller.pipeline import HarnessPipeline

    config = _load_config(
        model_profile=model_profile,
        allow_live_apis=live,
        fast_mode=fast_mode,
        allow_extra_providers=allow_extra_providers,
    )
    pipeline = HarnessPipeline(config=config)

    try:
        if provider_override is not None:
            config.validate_provider_allowed(provider_override)
        resolved_provider_override = (
            None
            if (provider_override is None or provider_override.strip().lower() == "auto")
            else provider_override.strip().lower()
        )
        state = pipeline.iterate_shot(
            run_dir,
            shot_id,
            force_repair_level=RepairLevel(force_level) if force_level else None,
            prompt_override=prompt_override,
            strategy_override=ShotStrategy(strategy_override) if strategy_override else None,
            provider_override=resolved_provider_override,
            max_extra_iterations=max_extra_iterations,
        )
    except (
        KeyError,
        ValueError,
        FileNotFoundError,
        LiveApiDisabledError,
        BudgetExceededError,
        HypiHubForbiddenError,
        UnauthorizedProviderError,
        RuntimeError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc

    html_path = generate_html_report(run_dir, iteration_state=state)
    shot_state = state.get_shot_state(shot_id)
    if shot_state is not None:
        click.echo(
            f"Shot {shot_id} -> {shot_state.status.value} | "
            f"best={shot_state.best_candidate_id} ({shot_state.best_score:.2f}%) | "
            f"attempts={len(shot_state.candidates)}"
        )
    _print_run_terminal_summary(run_dir, html_path)


@cli.command("report")
@click.option(
    "--run-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Run directory to render HTML report from.",
)
@click.option(
    "--out",
    "out_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Optional custom output HTML path (defaults to <run-dir>/audit_report.html).",
)
@click.option(
    "--no-embed-images",
    is_flag=True,
    default=False,
    help="Link images by relative path instead of embedding base64 data URIs.",
)
def report_cmd(run_dir: Path, out_path: Path | None, no_embed_images: bool) -> None:
    """Stage 7: Generate or refresh audit_report.html and print terminal summary."""
    try:
        html_path = generate_html_report(
            run_dir,
            output_path=out_path,
            embed_images=not no_embed_images,
        )
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    _print_run_terminal_summary(run_dir, html_path)


@cli.command("dashboard")
@click.option("--host", default="127.0.0.1", show_default=True, type=str)
@click.option("--port", default=8765, show_default=True, type=int)
@click.option(
    "--runs-dir",
    default=None,
    type=click.Path(path_type=Path),
    help="Directory storing Harness run workspaces.",
)
def ui_cmd(host: str, port: int, runs_dir: Path | None) -> None:
    """Show the read-only dashboard for runs produced by the agent."""
    import uvicorn

    from consistency_harness.web.app import create_app

    app = create_app(runs_dir=runs_dir)
    click.echo(f"Launching read-only Consistency Dashboard at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


cli.add_command(ui_cmd, "ui")


def main() -> None:
    """Console script entrypoint registered in pyproject.toml."""
    cli()


__all__ = [
    "cli",
    "main",
    "collect_doctor_report",
    "parse_defect_scenarios",
]
