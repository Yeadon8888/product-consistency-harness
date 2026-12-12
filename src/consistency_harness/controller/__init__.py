"""Stage 3 & Stage 6 closed-loop self-iteration controller package."""

from consistency_harness.controller.keyframe_gate import (
    KeyframeGateResult,
    patch_keyframe_prompt_from_defects,
    resolve_reference_paths,
    run_keyframe_gate,
)
from consistency_harness.controller.loop import ShotLoopResult, run_shot_loop
from consistency_harness.controller.pipeline import HarnessPipeline, RunResult
from consistency_harness.controller.repair_playbook import (
    DEFECT_ESCALATION_LADDERS,
    REPAIR_LEVEL_ORDER,
    RepairPlan,
    build_escalation_report,
    plan_repair,
    select_next_repair_level,
)

__all__ = [
    "KeyframeGateResult",
    "resolve_reference_paths",
    "patch_keyframe_prompt_from_defects",
    "run_keyframe_gate",
    "REPAIR_LEVEL_ORDER",
    "DEFECT_ESCALATION_LADDERS",
    "RepairPlan",
    "select_next_repair_level",
    "plan_repair",
    "build_escalation_report",
    "ShotLoopResult",
    "run_shot_loop",
    "RunResult",
    "HarnessPipeline",
]
