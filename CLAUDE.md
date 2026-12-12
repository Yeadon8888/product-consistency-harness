# CLAUDE.md — Claude Code Entrypoint

This repository follows **[AGENTS.md](./AGENTS.md)** as its universal operating manual. Read `AGENTS.md` and `config/base_stack.yaml` before taking any action.

## Non-Negotiable Rules (Inherited from `AGENTS.md`)

- **Strict Base Stack**: **Hypit** (local orchestration, subtitles & export ONLY — **HypiHub is strictly forbidden**) + **沧元算力 / Cangyuan** (Images: `GPT Image 2.6` default, `Nano Banana 3` fallback; VLM fallback: Gemini video model) + **AutoDL Hosted ComfyUI** (Video: `minimax_h3_zm_u24` default, `minimax_h3_zm_u08` ONLY when user says `"高速版"`). **No unauthorized third-party providers.**
- **Video Understanding**: Prefer native multimodal reading first; fall back to Cangyuan Gemini video model (`config/base_stack.yaml`). Strictly separate Video Understanding, ASR, and Word-Level Alignment.
- **No Unapproved Paid Calls**: Never run `--live` or submit paid AutoDL/Cangyuan jobs without showing the `shot_plan.json` cost estimate and getting explicit user confirmation. Always persist `task_id` before polling.
- **Golden QA Separation**: Never grade your own generated media. In Claude Code, run **Mode 2 (Subagent Fan-Out)** from `skills/product-consistency-harness/references/subagent_serial_sop.md` (Section A): spawn isolated `producer` subagents per shot and a **fresh zero-history `auditor` subagent** paired with deterministic `consistency-harness inspect`. Deterministic hard-fail vetoes (`<= 85.0`) cannot be overridden; target `>= 99.0%` with `critical == 0` and `major == 0`.
- **Zero Secrets**: Credentials live exclusively in `~/.config/cangyuan/` and `~/.config/autodl/` (`chmod 600`). Never print, log, or commit any secret value.

## Claude Code Quick Commands

```bash
# Turnkey setup + ¥0 mock E2E smoke test
./scripts/bootstrap.sh --smoke

# Secret-free environment & base-stack check
.venv/bin/consistency-harness doctor

# Run full offline pytest suite (¥0, no external network)
.venv/bin/pytest -v

# Standalone ¥0 deterministic inspection on any clip or keyframe
.venv/bin/consistency-harness inspect \
  --bible <run_dir>/product_bible.json \
  --video <candidate.mp4> \
  --out <run_dir>/audits/audit.json

# Launch local visual diff & surgical re-iteration Studio UI
.venv/bin/consistency-harness ui --host 127.0.0.1 --port 8765
```

## Skill & Reference Map

- Installable Skill: `skills/product-consistency-harness/SKILL.md`
- Base-Stack Setup & Ego Lite Self-Healing: `skills/product-consistency-harness/references/base_stack_setup.md`
- Subagent Mode (Recommended for Claude Code) & Serial Fallback: `skills/product-consistency-harness/references/subagent_serial_sop.md`
- Gemini `/swarm` Multi-Agent QA Playbook: `skills/product-consistency-harness/references/swarm_qa_playbook.md`
- Sample Product Fixture: `examples/sample_product/README.md`
