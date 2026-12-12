# AGENTS.md — Universal Agent Operating Manual
# 产品一致性 AI 视频引擎 · 通用智能体操作手册

> **Repository Purpose**: Turn product reference photos + a video script into **≥ 99.0% product-consistent** videos via a closed-loop 7-stage engineering harness (Product Bible → Shot Plan → 2K Keyframe Gate → Video Gen → Deterministic + Independent VLM Audit → L1–L5 Per-Shot Self-Iteration → Local Hypit Assembly & HTML Diff Report).
> **Applies To**: Gemini `/swarm`, Antigravity (non-swarm), Claude Code, Codex, Cursor, OpenCode, and any terminal coding agent.

---

## 1. Single Source of Truth (SSOT · 唯一真相来源)

Before making **any** live generation or routing decision, read these files — **never guess or hardcode endpoints/model IDs**:

| File | Role |
| --- | --- |
| `config/base_stack.yaml` | **Authoritative base-stack spec**: live-verified endpoints, exact model IDs, AutoDL workflow schemas & limits, env var names, `forbid_hypihub: true`, `allow_extra_providers: false`. |
| `docs/base_stack_verification.md` | Live verification ledger (installed vs configured vs connectivity vs real generation) + honest capability diffs. |
| `docs/methodology.md` & `docs/methodology_rules.json` | 24 empirical consistency rules (`METH-01`–`METH-24`) derived from 110 TikHub-verified cases. |
| `docs/architecture.md` & `schemas/*.schema.json` | 7-stage DAG architecture & Draft 2020-12 JSON Schema contracts. |
| `skills/product-consistency-harness/SKILL.md` | Installable Agent Skill entrypoint + 3-mode QA playbooks. |

---

## 2. Hard Base-Stack Rules (团队默认底层工具栈铁律 · ZERO EXCEPTIONS)

This project operates strictly on **Hypit + 沧元算力 (Cangyuan) + AutoDL** as defined in `config/base_stack.yaml`:

1. **Orchestration, Timeline, Subtitles & Export — Hypit ONLY (`HARNESS_FORBID_HYPIHUB=true`)**
   - Use **Hypit** strictly for local timeline orchestration (SVML/SVS/SVRun), importing locally generated images/videos/audio, deterministic post-gen subtitles/CTAs, and local MP4 export (with FFmpeg deterministic assembly fallback).
   - **FORBIDDEN**: **HypiHub** / Hypit built-in hosted media relay. **NEVER** install, log into, configure, route to, or fall back to HypiHub — even if upstream Hypit skill docs suggest it!
   - **Post-Gen Text Rule (`METH-05`)**: NEVER ask image/video diffusion models to burn in subtitles, price stickers, or watermarks. Render all copy locally in Stage 7.

2. **Video Understanding (视频理解) — Host Self FIRST, Cangyuan Gemini Fallback**
   - **Primary**: Use the host agent's **native Gemini multimodal vision** (`read_file` on local MP4 / sampled frames / `contact_sheet.jpg`) directly whenever available.
   - **Fallback**: Use **沧元算力 Gemini video model** (exact model ID from `config/base_stack.yaml`) ONLY when the host agent lacks native video reading or requires API-based batch automation.
   - **Strict Capability Separation** — never conflate these three distinct tasks:
     - **Video Understanding (视频理解)**: Visual/temporal/product-consistency comprehension across frames & clips.
     - **ASR / Transcription (语音转写)**: Transcribing spoken audio into text.
     - **Word-Level Alignment (词级时间对齐)**: Precise word-level timestamps (e.g., WhisperX) for beat-synced subtitles/edits.

3. **Image Generation & Editing (生图 / 改图) — 沧元算力 (Cangyuan) ONLY**
   - **Default**: **沧元算力 GPT Image 2.6** (exact live model ID in `config/base_stack.yaml`).
   - **Fallback**: **沧元算力 Nano Banana 3** (exact live model ID in `config/base_stack.yaml`).
   - Always pass Stage 3 **Pre-Video 2K Keyframe Anchor Gate (`>= 99.0%`)** before spending video generation credits.

4. **Video Generation (生视频) — AutoDL Hosted ComfyUI ONLY**
   - **Default workflow**: **`minimax_h3_zm_u24`**.
   - **Fast edition (`高速版`)**: Switch to **`minimax_h3_zm_u08`** **ONLY** when the user explicitly asks for **"高速版"** (fast mode).
   - **Honest Capability Check (Zero Silent Drops)**: Before submitting any multi-asset job, check the live-verified parameter limits in `config/base_stack.yaml` & `docs/base_stack_verification.md` against the target spec (**up to 9 images / 3 audio clips / 1–15s / 480p & 768p portrait & landscape**). **NEVER silently drop reference images/audio or downgrade resolution/duration** — surface any schema mismatch explicitly to the user.
   - **Idempotency & Anti-Duplicate Billing**: Immediately persist `task_id` (and receipt state in `iteration_state.json`) **before** starting to poll. NEVER blindly resubmit a task whose submission state is `submission_unknown`.
   - **Paid Call Confirmation Gate**: Default mode is `--provider mock` or `--dry-run` (`HARNESS_ALLOW_LIVE_APIS=false`). **NEVER auto-trigger paid AutoDL or Cangyuan generation jobs** without first presenting the `shot_plan.json` cost estimate and obtaining explicit user confirmation + `--live`.

5. **On-Demand Extensions (TTS / Music / SFX / Upscale)**
   - When a project requires voiceover TTS, BGM, SFX, or super-resolution, inspect available models on **沧元算力** or **AutoDL** (via `ego-browser` / Ego Lite when checking consoles) first.

6. **No Unauthorized Third-Party Providers (`allow_extra_providers: false`)**
   - Do **NOT** call TokensFactory, BLTCY, Yunwu, Kling, Veo, Sora, HypiHub, or any other third-party provider unless the user explicitly authorizes a session-scoped exception.

---

## 3. 3-Mode Execution Router (多环境执行路由)

Detect your current runtime environment and follow the matching playbook immediately:

| Priority | Runtime Capability | Execution Mode | Mandatory Playbook |
| :---: | --- | --- | --- |
| **Mode 1** | Gemini `/swarm` (`swarm`, `post_message`, `read_board`) available | **5-Role Swarm QA Pipeline** (`bible-planner`, `producer-1..N`, `qa-metrology`, `qa-buyer-eyes`, `composer`) with parallel per-shot self-iteration | `skills/product-consistency-harness/references/swarm_qa_playbook.md` |
| **Mode 2** | Subagent / Workflow tool available (Antigravity non-swarm, Claude Code, Codex, Cursor, OpenCode) | **Subagent Fan-Out + Zero-History Auditor** (per-shot `producer` workers + fresh-context `auditor` subagent) | `skills/product-consistency-harness/references/subagent_serial_sop.md` (**Section A**) |
| **Mode 3** | Single agent only (no swarm / no subagent) | **Strict Serial CLI State-Machine** (`init-bible` → `plan` → `keyframe-gate` → `generate` → `inspect --vlm-mode agent-native` → `apply-verdict` → `iterate` → `assemble-hypit`) | `skills/product-consistency-harness/references/subagent_serial_sop.md` (**Section B**) |

For environment setup, credential paths, and Cangyuan Ego Lite self-healing, read:
- `skills/product-consistency-harness/references/base_stack_setup.md`

---

## 4. Golden QA Rule & 99% Pass Gate (黄金质检铁律)

1. **Generator NEVER Grades Its Own Output**:
   - In Mode 1 (`/swarm`): `producer-k` NEVER scores its own keyframe or video; `qa-metrology` + `qa-buyer-eyes` audit independently.
   - In Mode 2 (Subagent): Spawn a **fresh zero-history `auditor` subagent** with zero visibility into producer prompts/excuses.
   - In Mode 3 (Single-Agent): Always rely on deterministic CLI checks + pause-and-resume inspection (`apply-verdict`), grading solely against `product_bible.json` + `canonical_sheet.png` + actual candidate pixels.
2. **Deterministic ¥0 Checks Run First**:
   - Always run `consistency-harness inspect` (FFmpeg dense sampling + local macOS Vision/Tesseract OCR + CIEDE2000 ΔE00 color + silhouette/aspect geometry + adjacent SSIM flicker + `ffprobe` spec).
3. **Hard-Fail Veto Is Non-Overridable (`<= 85.0`)**:
   - Any `critical` defect (`LOGO_GARBLE`, `BRAND_TEXT_CORRUPTION`, `FORBIDDEN_TEXT`, `HALLUCINATED_OVERLAY_TEXT`, `SHAPE_MUTATION`, critical `COLOR_SHIFT`, `STRUCTURAL_HALLUCINATION`, `FRONT_BACK_INVERSION`, `ZONE_VIOLATION`) sets `hard_fail_triggered=true` and caps `composite_score <= 85.0`.
   - Any `major` defect caps `composite_score <= 96.5`.
   - Optimistic VLM or agent commentary can **NEVER** override a deterministic hard-fail veto!
4. **Strict Pass Criterion**:
   - `composite_score >= 99.0` **AND** `defect_counts.critical == 0` **AND** `defect_counts.major == 0`.
5. **Closed-Loop Escalation & Anti-Regression (`L1` → `L5`)**:
   - Stop blind retries after **2 consecutive failures** with identical parameters.
   - Escalate systematically: `L1 Prompt Patch` → `L2 Keyframe Re-Anchor` → `L3 Temporal Tighten (end-frame lock / 50% motion cut)` → `L4 Workflow/Strategy Switch` → `L5 Deterministic Hybrid Composite / Shot Split`.
   - Preserve already-passing shots (`Pareto-best` retention) and only surgically re-iterate failing shots.

---

## 5. Fast Verification & Turnkey Commands

```bash
# 1. One-command idempotent setup + ¥0 offline mock E2E smoke test (>=99.0% self-healing)
./scripts/bootstrap.sh --smoke

# 2. Secret-free host & base-stack readiness check
.venv/bin/consistency-harness doctor
# (Once base-stack strict flag is installed: .venv/bin/consistency-harness doctor --strict-base-stack)

# 3. Full offline automated test suite (¥0 cost, zero network calls)
.venv/bin/pytest -v

# 4. ¥0 Live Dry-Run (planning + CNY budget estimate ONLY — zero paid calls)
.venv/bin/consistency-harness run \
  --assets examples/sample_product/assets \
  --script examples/sample_product/script.md \
  --product-name "LUMIERE" --brand "FLOWFIELD" \
  --must-text "FLOWFIELD" --must-text "LUMIERE" \
  --provider auto --dry-run --max-spend-cny 20.0 \
  --out runs/dry_run_check
```

---

## 6. Security & Repository Hygiene (安全红线)

- **Zero Secrets in Repo**: NEVER write, echo, log, commit, or paste real API keys, tokens, cookies, or passwords into workspace files, git commits, audit reports, or swarm messages.
- **Private Credential Locations (`chmod 600`)**:
  - `~/.config/cangyuan/credentials.env` & `~/.config/cangyuan/image_keys.env`
  - `~/.config/autodl/credentials.env`
- **Git Hygiene**: Keep `.venv/`, `.env`, `runs/`, `outputs/`, `demo_run/`, `*.mp4`, `*.mov`, `*.wav`, `credentials.env`, `image_keys.env` strictly gitignored. Keep `examples/sample_product/assets/*.png` tracked.
