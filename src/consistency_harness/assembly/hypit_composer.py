"""Stage 7: Local-Only Hypit SVML/SVS/SVRun Timeline Assembly Adapter (ZERO HypiHub!).

Mirrors the live-verified local build in `docs/base_stack_verification.md`:
- Generates a strictly local Hypit project (`package.json`, `hypit.runtime.json`,
  `look.svs`, `main.svml`, `build.svrun`) using ONLY `media.local` (`@hypit/media-local`)
  and `html.local` (`@hypit/provider-html-local`) with `"credentials": {}` and `"bindings": {}`.
- Enforces `forbid_hypihub=True` (`HypiHubForbiddenError`) on every generated or inspected
  profile, SVML source, and `hypit plan` output — NEVER invokes or falls back to HypiHub!
- Imports externally generated local Cangyuan PNGs and AutoDL MP4s strictly via local
  `<asset:Video>` / `<asset:Image>` / `<asset:Audio>` tags.
- Provides automatic deterministic FFmpeg fallback (`assembly/composer.py`) when the
  `hypit` CLI binary is unavailable (or if local Chrome/Hypit render fails and fallback is enabled).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from consistency_harness.assembly.composer import (
    AssemblyError,
    AssemblyResult,
    ClipSpec,
    compose_video,
)
from consistency_harness.config import (
    BaseStackSpec,
    HarnessConfig,
    HypiHubForbiddenError,
    assert_no_hypihub_in_value,
)
from consistency_harness.inspector.frame_sampler import probe_video
from consistency_harness.models import IterationState, ShotPlan
from consistency_harness.providers.base import resolve_dimensions
from consistency_harness.schema_utils import validate_json_file

SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]

_BUILD_ID_RE = re.compile(r"\b(bld_[A-Za-z0-9_]+)\b")


@dataclass(frozen=True)
class HypitProjectArtifacts:
    """Generated local-only Hypit SVML/SVS/SVRun project paths."""

    project_dir: Path
    package_json_path: Path
    runtime_json_path: Path
    main_svml_path: Path
    look_svs_path: Path
    build_svrun_path: Path
    clip_count: int
    total_duration_sec: float
    width: int
    height: int
    fps: int


@dataclass(frozen=True)
class HypitAssemblyResult:
    """Verified metadata for Stage 7 assembly via local Hypit or deterministic FFmpeg fallback."""

    output_path: Path
    engine: str  # "hypit" | "ffmpeg_fallback"
    clip_count: int
    width: int
    height: int
    fps: float
    duration_sec: float
    codec: str
    has_audio: bool
    subtitles_burned: bool = False
    hypit_project_dir: Path | None = None
    build_id: str | None = None
    fallback_reason: str | None = None
    verified_no_hypihub: bool = True


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def build_local_runtime_profile(
    *,
    base_stack: BaseStackSpec | None = None,
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
    chrome_path: str | None = None,
    extra_profile_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a verified local-only `hypit.runtime.json` with ZERO HypiHub entries."""
    spec = base_stack or BaseStackSpec()
    if extra_profile_override is not None:
        assert_no_hypihub_in_value(extra_profile_override, context="hypit.runtime.json override")

    resolved_ffmpeg = ffmpeg_path or shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    resolved_ffprobe = ffprobe_path or shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
    default_chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    resolved_chrome = chrome_path or default_chrome

    profile: dict[str, Any] = {
        "format": "hypit.runtime-local@1",
        "dataRoot": ".hypit/runtimes/local",
        "credentials": {},
        "endpoints": {
            "media.local": {
                "use": "@hypit/media-local",
                "config": {
                    "defaultConcurrency": 2,
                    "ffmpegPath": resolved_ffmpeg,
                    "ffprobePath": resolved_ffprobe,
                },
            },
            "html.local": {
                "use": "@hypit/provider-html-local",
                "config": {
                    "workers": 2,
                    "defaultConcurrency": 1,
                    "chromePath": resolved_chrome,
                    "ffmpegPath": resolved_ffmpeg,
                    "ffprobePath": resolved_ffprobe,
                },
            },
        },
        "bindings": {},
    }

    if extra_profile_override:
        for k, v in extra_profile_override.items():
            profile[k] = v

    # Hard zero-HypiHub verification (also validates credentials={} and endpoints contain no hypihub)
    assert_no_hypihub_in_value(profile, context="hypit.runtime.json")
    for forbidden_ep in spec.hypit_forbidden_endpoints:
        if forbidden_ep in (profile.get("endpoints") or {}):
            raise HypiHubForbiddenError(
                f"Forbidden HypiHub endpoint '{forbidden_ep}' detected in hypit.runtime.json."
            )
    if profile.get("credentials"):
        assert_no_hypihub_in_value(profile["credentials"], context="hypit.runtime.json credentials")
    return profile


def _normalize_clip_specs(clips: Sequence[ClipSpec | Path | str]) -> list[ClipSpec]:
    normalized: list[ClipSpec] = []
    for idx, item in enumerate(clips):
        if isinstance(item, ClipSpec):
            p = Path(item.video_path).resolve()
            spec = ClipSpec(
                video_path=p,
                shot_id=item.shot_id or f"shot_{idx + 1:02d}",
                subtitle_text=item.subtitle_text,
            )
        else:
            p = Path(item).resolve()
            spec = ClipSpec(video_path=p, shot_id=f"shot_{idx + 1:02d}", subtitle_text=None)
        if not spec.video_path.is_file():
            raise AssemblyError(f"Input clip missing on disk: {spec.video_path}")
        normalized.append(spec)
    if not normalized:
        raise AssemblyError("Cannot assemble final video from zero input clips.")
    return normalized


def collect_winning_clips_from_run(run_dir: Path) -> tuple[list[ClipSpec], ShotPlan | None, IterationState | None]:
    """Read winning shot MP4s in sequence order from `run_dir/iteration_state.json` & `shot_plan.json`."""
    target = Path(run_dir).resolve()
    state_path = target / "iteration_state.json"
    plan_path = target / "shot_plan.json"

    state: IterationState | None = None
    plan: ShotPlan | None = None
    if state_path.is_file():
        state = IterationState.model_validate(validate_json_file("iteration_state", state_path))
    if plan_path.is_file():
        plan = ShotPlan.model_validate(validate_json_file("shot_plan", plan_path))

    clips: list[ClipSpec] = []
    if state and state.metadata.get("pending_review"):
        raise ValueError("Resolve the pending independent review before reassembly.")
    if state is not None and plan is not None:
        replaced = set(state.metadata.get("split_replaced_shots") or [])
        for shot in sorted(plan.shots, key=lambda s: (s.sequence_index, s.shot_id)):
            if shot.shot_id in replaced:
                continue
            s_state = state.get_shot_state(shot.shot_id)
            if s_state is None or not s_state.best_candidate_id:
                raise ValueError(f"Missing selected candidate for {shot.shot_id}.")
            cand = s_state.get_candidate(s_state.best_candidate_id)
            if cand is None or not cand.video_path or not Path(cand.video_path).is_file():
                raise ValueError(f"Missing candidate media for {shot.shot_id}.")
            vp = Path(cand.video_path)
            if vp.is_file():
                clips.append(
                    ClipSpec(
                        video_path=vp,
                        shot_id=shot.shot_id,
                        subtitle_text=shot.post_subtitle_text,
                    )
                )
    elif state is not None:
        for s_state in state.shots:
            if not s_state.best_candidate_id:
                continue
            cand = s_state.get_candidate(s_state.best_candidate_id)
            if cand is not None and cand.video_path and Path(cand.video_path).is_file():
                clips.append(ClipSpec(video_path=Path(cand.video_path), shot_id=s_state.shot_id))
    else:
        # Fallback: scan `shots/*/*.mp4`
        for mp4 in sorted((target / "shots").glob("*/*.mp4")):
            clips.append(ClipSpec(video_path=mp4, shot_id=mp4.parent.name))

    return (clips, plan, state)


def build_local_hypit_project(
    project_dir: Path | str,
    shot_clips: Sequence[ClipSpec | Path | str],
    *,
    aspect_ratio: str = "9:16",
    resolution: str = "768p",
    width: int | None = None,
    height: int | None = None,
    fps: int = 24,
    background_hex: str = "#0f1f1a",
    audio_path: Path | str | None = None,
    base_stack: BaseStackSpec | None = None,
    runtime_profile_override: dict[str, Any] | None = None,
) -> HypitProjectArtifacts:
    """Author a strictly local-only Hypit SVML/SVS/SVRun project importing local MP4/audio files."""
    normalized = _normalize_clip_specs(shot_clips)
    proj = Path(project_dir).resolve()
    assets_dir = proj / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Resolve canvas dimensions
    if width is not None and height is not None:
        canvas_w = width if width % 2 == 0 else width + 1
        canvas_h = height if height % 2 == 0 else height + 1
    else:
        first_probe = probe_video(normalized[0].video_path)
        if first_probe.valid_stream and first_probe.width >= 64 and first_probe.height >= 64:
            canvas_w = first_probe.width if first_probe.width % 2 == 0 else first_probe.width + 1
            canvas_h = first_probe.height if first_probe.height % 2 == 0 else first_probe.height + 1
        else:
            canvas_w, canvas_h = resolve_dimensions(aspect_ratio=aspect_ratio, resolution=resolution)

    target_fps = max(12, min(int(fps or 24), 60))

    # Stage local copies into `./assets/` so Hypit SVML uses purely relative local paths
    clip_entries: list[dict[str, Any]] = []
    cursor = 0.0
    for idx, clip in enumerate(normalized, start=1):
        safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", clip.shot_id).strip("_") or f"shot_{idx:02d}"
        local_name = f"{idx:02d}_{safe_id}.mp4"
        dest_clip = assets_dir / local_name
        shutil.copy2(clip.video_path, dest_clip)

        probed = probe_video(dest_clip)
        dur = round(max(0.5, probed.duration_sec if probed.valid_stream and probed.duration_sec > 0 else 3.0), 3)
        clip_entries.append(
            {
                "idx": idx,
                "asset_id": f"shot-src-{idx:02d}",
                "norm_id": f"shot-norm-{idx:02d}",
                "win_id": f"seg-{idx:02d}",
                "clip_id": f"clip-{idx:02d}",
                "rel_src": f"./assets/{local_name}",
                "start_sec": round(cursor, 3),
                "duration_sec": dur,
                "has_audio": bool(probed.has_audio),
            }
        )
        cursor += dur

    total_duration = round(max(0.5, cursor), 3)

    audio_rel: str | None = None
    if audio_path is not None:
        aud = Path(audio_path).resolve()
        if not aud.is_file():
            raise AssemblyError(f"Audio file missing on disk: {aud}")
        aud_dest = assets_dir / f"external_audio{aud.suffix.lower() or '.mp3'}"
        shutil.copy2(aud, aud_dest)
        audio_rel = f"./assets/{aud_dest.name}"

    # 1. package.json
    pkg_path = proj / "package.json"
    pkg_doc = {
        "name": "consistency-harness-hypit-assembly",
        "version": "0.0.0",
        "private": True,
        "type": "module",
        "hypit": {"project": True},
    }
    pkg_path.write_text(json.dumps(pkg_doc, indent=2) + "\n", encoding="utf-8")

    # 2. hypit.runtime.json (STRICT ZERO HYPIHUB!)
    runtime_profile = build_local_runtime_profile(
        base_stack=base_stack,
        extra_profile_override=runtime_profile_override,
    )
    runtime_path = proj / "hypit.runtime.json"
    runtime_path.write_text(json.dumps(runtime_profile, indent=2) + "\n", encoding="utf-8")

    # 3. look.svs
    look_path = proj / "look.svs"
    safe_bg = background_hex if re.match(r"^#[0-9A-Fa-f]{6}$", background_hex) else "#0f1f1a"
    look_content = (
        '<?svml using="@hypit/recipe@1"?>\n'
        "<sheet version=\"1\">\n"
        f"  film.main {{ background: {safe_bg}; }}\n"
        "</sheet>\n"
    )
    look_path.write_text(look_content, encoding="utf-8")

    # 4. main.svml (strictly local media assets + normalize + visual track + film + html video)
    svml_lines: list[str] = [
        '<?svml using="@hypit/markup@1"?>',
        "<svml>",
        '  <import as="asset" from="@hypit/media@1"/>',
        '  <import as="mediaop" from="@hypit/media-operations@1"/>',
        '  <import as="time" from="@hypit/timeline-author@1"/>',
        '  <import as="space" from="@hypit/spatial@1"/>',
        '  <import as="visual" from="@hypit/visual-track@1"/>',
        '  <import as="film" from="@hypit/film@1"/>',
        '  <import as="html" from="@hypit/html-video@1"/>',
        '  <import as="look" source="./look.svs"/>',
        "",
    ]

    for entry in clip_entries:
        svml_lines.append(
            f'  <asset:Video id="{entry["asset_id"]}" src="{_xml_escape(entry["rel_src"])}"/>'
        )
    if audio_rel:
        svml_lines.append(f'  <asset:Audio id="ext-audio" src="{_xml_escape(audio_rel)}"/>')

    svml_lines.append("")
    svml_lines.append(f'  <time:Clock id="clock" frame-rate="{target_fps}"/>')
    for entry in clip_entries:
        audio_mode = "default" if entry["has_audio"] else "none"
        svml_lines.append(
            f'  <mediaop:Normalize id="{entry["norm_id"]}" source={{{entry["asset_id"]}}} '
            f'clock={{clock}} video="primary-moving" audio="{audio_mode}" span-authority="video"/>'
        )

    svml_lines.append("")
    svml_lines.append(f'  <time:Timeline id="program" clock={{clock}} end="{total_duration:.3f}s">')
    for entry in clip_entries:
        svml_lines.append(
            f'    <time:Window id="{entry["win_id"]}" from="{entry["start_sec"]:.3f}s" '
            f'for="{entry["duration_sec"]:.3f}s"/>'
        )
    svml_lines.append("  </time:Timeline>")
    svml_lines.append("")
    svml_lines.append(f'  <space:Canvas id="canvas" width="{canvas_w}" height="{canvas_h}"/>')
    svml_lines.append(
        '  <space:Frame id="full" within={canvas.bounds} left="0%" top="0%" right="100%" bottom="100%"/>'
    )
    svml_lines.append("")
    svml_lines.append('  <visual:Track id="picture" timeline={program.timeline}>')
    for idx, entry in enumerate(clip_entries, start=1):
        svml_lines.append(
            f'    <visual:Clip id="{entry["clip_id"]}" media={{{entry["norm_id"]}.media}} '
            f'during={{program.{entry["win_id"]}}} frame={{full}} z="{idx * 10}" fit="contain"/>'
        )
    svml_lines.append("  </visual:Track>")
    svml_lines.append("")
    svml_lines.append(
        '  <film:Film id="main" canvas={canvas.canvas} timeline={program.timeline} appearance={look.film.main}>'
    )
    svml_lines.append("    <film:Track source={picture.visual}/>")
    svml_lines.append("  </film:Film>")
    svml_lines.append(
        '  <html:Video id="final" composition={main.composition} timeline={program.timeline}/>'
    )
    svml_lines.append("</svml>")

    svml_text = "\n".join(svml_lines) + "\n"
    assert_no_hypihub_in_value(svml_text, context="main.svml")
    svml_path = proj / "main.svml"
    svml_path.write_text(svml_text, encoding="utf-8")

    # 5. build.svrun
    svrun_path = proj / "build.svrun"
    svrun_path.write_text(
        '<?svml using="@hypit/markup/run@1"?>\n'
        '<svrun version="1">\n'
        '  <author source="./main.svml"/>\n'
        '  <target output="final.video"/>\n'
        "</svrun>\n",
        encoding="utf-8",
    )

    return HypitProjectArtifacts(
        project_dir=proj,
        package_json_path=pkg_path,
        runtime_json_path=runtime_path,
        main_svml_path=svml_path,
        look_svs_path=look_path,
        build_svrun_path=svrun_path,
        clip_count=len(clip_entries),
        total_duration_sec=total_duration,
        width=canvas_w,
        height=canvas_h,
        fps=target_fps,
    )


def _run_hypit_cmd(
    runner: SubprocessRunner,
    cmd: list[str],
    *,
    cwd: Path,
    timeout_sec: float = 300.0,
) -> subprocess.CompletedProcess[str]:
    return runner(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


def assemble_with_hypit(
    run_dir: Path | str,
    shot_clips: Sequence[ClipSpec | Path | str] | None = None,
    output_path: Path | str | None = None,
    *,
    config: HarnessConfig | None = None,
    aspect_ratio: str | None = None,
    resolution: str | None = None,
    fps: int | None = None,
    burn_subtitles: bool = False,
    cta_overlay_text: str | None = None,
    audio_path: Path | str | None = None,
    allow_ffmpeg_fallback: bool = True,
    runtime_profile_override: dict[str, Any] | None = None,
    runner: SubprocessRunner = subprocess.run,
) -> HypitAssemblyResult:
    """Assemble winning shot clips using local-only Hypit (NO HypiHub), with deterministic FFmpeg fallback."""
    cfg = config or HarnessConfig.load()
    cfg.check_hypihub_forbidden("hypit", runtime_config=runtime_profile_override)

    target_run_dir = Path(run_dir).resolve()
    plan: ShotPlan | None = None
    if shot_clips is None:
        collected_clips, plan, _ = collect_winning_clips_from_run(target_run_dir)
        normalized_clips = _normalize_clip_specs(collected_clips)
    else:
        normalized_clips = _normalize_clip_specs(shot_clips)

    resolved_ar = aspect_ratio or (plan.global_spec.aspect_ratio.value if plan else "9:16")
    resolved_res = resolution or (plan.global_spec.resolution.value if plan else "768p")
    resolved_fps = int(fps or (plan.global_spec.fps if plan else 24))
    out_file = (
        Path(output_path).resolve()
        if output_path is not None
        else (target_run_dir / "final" / "assembled.mp4").resolve()
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Always author the verified local-only Hypit project under `run_dir/assembly/hypit_project`
    project_dir = target_run_dir / "assembly" / "hypit_project"
    artifacts = build_local_hypit_project(
        project_dir,
        normalized_clips,
        aspect_ratio=resolved_ar,
        resolution=resolved_res,
        fps=resolved_fps,
        audio_path=audio_path,
        base_stack=cfg.base_stack,
        runtime_profile_override=runtime_profile_override,
    )

    hypit_bin = cfg.hypit.resolved_binary
    fallback_reason: str | None = None
    build_id: str | None = None

    if hypit_bin is not None:
        try:
            # Step 1: Validate SVML syntax locally
            chk = _run_hypit_cmd(runner, [hypit_bin, "check", "./main.svml"], cwd=project_dir, timeout_sec=60.0)
            if chk.returncode != 0:
                raise AssemblyError(f"hypit check failed: {(chk.stderr or chk.stdout).strip()}")

            # Step 2: Plan and assert ZERO HypiHub / remote calls!
            pln = _run_hypit_cmd(runner, [hypit_bin, "plan", "./build.svrun"], cwd=project_dir, timeout_sec=60.0)
            combined_plan = f"{pln.stdout}\n{pln.stderr}"
            assert_no_hypihub_in_value(combined_plan, context="hypit plan output")
            if pln.returncode != 0:
                raise AssemblyError(f"hypit plan failed: {combined_plan.strip()}")

            # Step 3: Build locally
            bld = _run_hypit_cmd(
                runner,
                [hypit_bin, "build", "./build.svrun", "--follow"],
                cwd=project_dir,
                timeout_sec=300.0,
            )
            combined_bld = f"{bld.stdout}\n{bld.stderr}"
            assert_no_hypihub_in_value(combined_bld, context="hypit build output")
            if bld.returncode != 0:
                raise AssemblyError(f"hypit build failed: {combined_bld.strip()}")

            m = _BUILD_ID_RE.search(combined_bld)
            if not m:
                raise AssemblyError(f"Could not parse Hypit build ID from output: {combined_bld[:300]}")
            build_id = m.group(1)

            # Step 4: Export final MP4 locally
            exp = _run_hypit_cmd(
                runner,
                [hypit_bin, "get", build_id, "--output", "final.video", "--to", str(out_file)],
                cwd=project_dir,
                timeout_sec=120.0,
            )
            if exp.returncode != 0 or not out_file.is_file() or out_file.stat().st_size == 0:
                raise AssemblyError(f"hypit get export failed: {(exp.stderr or exp.stdout).strip()}")

            # Cleanly shut down local worker when done
            _run_hypit_cmd(runner, [hypit_bin, "runtime", "down"], cwd=project_dir, timeout_sec=30.0)

            # Optional deterministic post-gen subtitles/CTA pass via FFmpeg if requested
            subtitles_burned = False
            if burn_subtitles or cta_overlay_text:
                tmp_sub = out_file.with_name(f"{out_file.stem}_post.mp4")
                post_res = compose_video(
                    [ClipSpec(video_path=out_file, shot_id="assembled", subtitle_text=None)],
                    tmp_sub,
                    width=artifacts.width,
                    height=artifacts.height,
                    fps=artifacts.fps,
                    burn_subtitles=False,
                    cta_overlay_text=cta_overlay_text,
                    audio_path=audio_path,
                )
                tmp_sub.replace(out_file)
                subtitles_burned = post_res.subtitles_burned

            probed = probe_video(out_file)
            if not probed.valid_stream:
                raise AssemblyError(f"Hypit exported MP4 failed ffprobe validation: {probed.issues}")

            return HypitAssemblyResult(
                output_path=out_file,
                engine="hypit",
                clip_count=len(normalized_clips),
                width=probed.width,
                height=probed.height,
                fps=probed.fps,
                duration_sec=probed.duration_sec,
                codec=probed.codec or "h264",
                has_audio=probed.has_audio,
                subtitles_burned=subtitles_burned,
                hypit_project_dir=project_dir,
                build_id=build_id,
                fallback_reason=None,
                verified_no_hypihub=True,
            )
        except HypiHubForbiddenError:
            raise
        except Exception as exc:
            if not allow_ffmpeg_fallback:
                raise
            fallback_reason = str(exc)
    else:
        if not allow_ffmpeg_fallback:
            raise AssemblyError("Hypit CLI binary not found on PATH and allow_ffmpeg_fallback=False.")
        fallback_reason = "hypit binary not found on PATH; used deterministic local FFmpeg fallback."

    # Deterministic local FFmpeg fallback (NEVER HypiHub!)
    ff_res: AssemblyResult = compose_video(
        normalized_clips,
        out_file,
        aspect_ratio=resolved_ar,
        resolution=resolved_res,
        fps=resolved_fps,
        burn_subtitles=burn_subtitles,
        cta_overlay_text=cta_overlay_text,
        audio_path=audio_path,
    )
    return HypitAssemblyResult(
        output_path=ff_res.output_path,
        engine="ffmpeg_fallback",
        clip_count=ff_res.clip_count,
        width=ff_res.width,
        height=ff_res.height,
        fps=ff_res.fps,
        duration_sec=ff_res.duration_sec,
        codec=ff_res.codec,
        has_audio=ff_res.has_audio,
        subtitles_burned=ff_res.subtitles_burned,
        hypit_project_dir=project_dir,
        build_id=None,
        fallback_reason=fallback_reason,
        verified_no_hypihub=True,
    )


__all__ = [
    "HypitProjectArtifacts",
    "HypitAssemblyResult",
    "build_local_runtime_profile",
    "collect_winning_clips_from_run",
    "build_local_hypit_project",
    "assemble_with_hypit",
]
