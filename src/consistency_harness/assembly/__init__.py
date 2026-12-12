"""Stage 7 deterministic local Hypit (NO HypiHub) and FFmpeg video assembly package."""

from consistency_harness.assembly.composer import (
    AssemblyError,
    AssemblyResult,
    ClipSpec,
    compose_video,
)
from consistency_harness.assembly.hypit_composer import (
    HypitAssemblyResult,
    HypitProjectArtifacts,
    assemble_with_hypit,
    build_local_hypit_project,
    build_local_runtime_profile,
    collect_winning_clips_from_run,
)

__all__ = [
    "AssemblyError",
    "AssemblyResult",
    "ClipSpec",
    "compose_video",
    "HypitAssemblyResult",
    "HypitProjectArtifacts",
    "assemble_with_hypit",
    "build_local_hypit_project",
    "build_local_runtime_profile",
    "collect_winning_clips_from_run",
]
