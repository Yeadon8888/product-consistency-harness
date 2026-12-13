---
name: product-consistency-harness
description: Produce, audit, and self-iterate >=99.0% consistent AI product videos using the strict Hypit + 沧元算力 (Cangyuan) + AutoDL base stack (NO HypiHub, NO unauthorized third-party models), with 3-mode QA routing (/swarm, Subagent, Single-Agent Serial) and deterministic hard-fail gates. Use when the user asks to generate product videos, enforce 99% product consistency, fix logo/color/shape drift, audit AI video clips, run consistency-harness, or bootstrap the consistency video repo. 触发词：产品一致性视频、99%一致性、商品视频防变形、产品漂移质检、consistency-harness、高速版生视频。
---

# Product Consistency Video Harness Skill (≥99% 产品一致性视频技能)

Turn raw product photos + a video script into **≥ 99.0% consistent** product videos using an evidence-backed 7-stage closed-loop engineering harness, strictly constrained to the team's base stack (**Hypit + 沧元算力 + AutoDL**).

---

## Agent-owned execution

The user provides intent, assets and a script in the conversation. The host agent owns the CLI and state transitions. Never send the user to a form, profile selector, upload page or retry button. The optional local dashboard only observes work. The host agent must be running to perform independent reviews and continue across pauses.

1. Read `consistency-harness models --json`. Use the configured default unless the brief or verified limits call for another authorized profile. Keep the same product facts and approved references across all profiles. See [model profiles](../../docs/model_profiles.md).
2. Run `run --provider auto --profile NAME --dry-run` with the supplied assets and script in a separate preview directory. Compare the estimate and limits to the brief. Resolve missing references from available approved materials. Ask in chat for genuinely missing inputs or required approvals. Never authorize a new channel or a paid generation implicitly.
3. For an authorized job, keep its plan, profile, speed and receipts together under `runs/`. Inspect `status --run-dir DIR --json` at handoffs. Use `next_action` to continue.
   - `monitor`, `track_existing_task` or `reconcile_submission` — check the running producer or its saved receipt. Never submit a second job to resolve uncertainty.
   - `independent_review` — use the pending report directory and the QA router below. Send only the evidence and rubric to a fresh reviewer. Apply the independent verdict with `apply-verdict`. Once the action is `resume`, resume the same run with the recorded profile and current authorization. Repeat through the final audit.
   - `inspect_failed_shots` or `inspect_final` — identify the blocking defects. Use targeted repair within the remaining approved budget. Preserve passing shots. A budget stop requires a new decision before further spend.
   - `verify_delivery` — run `verify-delivery` and check its result before announcing delivery. Clearly label mock video and dry runs.
4. Share the local dashboard link or report with the user. All production continues through the agent, including when the page is closed.

## Reviewed masters and pending audits

If the assets include `product_truth.json`, require a joint visual review before recording `lock-masters`. Never auto-approve or re-lock changed files. Preserve the same identity image, view ownership and functional openings across keyframe, video and review. Follow [the review guide](../../docs/reviewed_masters.md). When `AWAITING_REVIEW`, use the pending audit directory, apply an independent verdict, then use `resume`. The 99-point target is an internal gate.

## 1. First-Run Pre-Flight Checklist

Before starting any task in the repository:

1. **Bootstrap & Verify Locally (¥0)**:
   ```bash
   ./scripts/bootstrap.sh          # verifies Python>=3.11/uv, ffmpeg, ffprobe, hypit, .venv & runs doctor
   ./scripts/bootstrap.sh --smoke  # runs fast ¥0 mock E2E self-healing test on examples/sample_product/
   ```
2. **Read Single Source of Truth**:
   - Open `config/base_stack.yaml` for exact live-verified endpoints, model IDs, workflow schemas, and capability limits.
   - Check `docs/base_stack_verification.md` for live verification status and honest AutoDL / Cangyuan / Hypit capability diffs.
3. **Check Credentials (Never Print Values)**:
   - Private env files live outside Git at `~/.config/cangyuan/{credentials.env,image_keys.env}` and `~/.config/autodl/credentials.env` (`chmod 600`).
   - If any tool or credential is missing, follow [`references/base_stack_setup.md`](./references/base_stack_setup.md).

---

## 2. Hard Base-Stack Rules (ZERO VIOLATIONS)

| Layer | Mandatory Provider / Model | Hard Guardrail |
| --- | --- | --- |
| **Orchestration / Subtitles / Export** | **Hypit** (local SVML/SVS/SVRun + local export; FFmpeg deterministic fallback) | **HypiHub is STRICTLY FORBIDDEN** (`HARNESS_FORBID_HYPIHUB=true`). Never enable or fall back to HypiHub! Render all subtitles/CTAs locally in Stage 7. |
| **Video Understanding (视频理解)** | **Host native Gemini multimodal FIRST** → fallback **沧元算力 Gemini video model** (`config/base_stack.yaml`) | Strictly separate **Video Understanding (视频理解)** vs **ASR (语音转写)** vs **Word-Level Alignment (词级对齐)**. |
| **Image Gen / Edit (生图 / 改图)** | **沧元算力 GPT Image 2.6** default → fallback **Nano Banana 3** (`config/base_stack.yaml`) | Gate every 2K keyframe to `>= 99.0%` before spending video credits. |
| **Video Generation (生视频)** | **AutoDL Hosted ComfyUI**: **`minimax_h3_zm_u24`** default; **`minimax_h3_zm_u08`** ONLY when user explicitly says **"高速版"** | Check actual limits in `config/base_stack.yaml` vs target spec (up to 9 imgs / 3 audio / 1–15s / 480p & 768p) honestly — **never silently drop inputs**. Save `task_id` immediately before polling. **NEVER** submit paid jobs without cost estimate + explicit user confirmation + `--live`. |
| **Extensions (TTS / Music / SFX / Upscale)** | Inspect **沧元算力** or **AutoDL** on demand (via Ego Lite if checking consoles) | **No unauthorized third-party models/providers** (`allow_extra_providers: false`). |

---

## 3. 3-Mode Execution Router (Choose Based on Your Runtime)

Pick the highest-capability mode available in your current agent runtime:

1. **Mode 1 — Gemini `/swarm` Available**:
   - Use the 5-role parallel QA swarm (`bible-planner`, `producer-1..N`, `qa-metrology`, `qa-buyer-eyes`, `composer`).
   - Follow [`references/swarm_qa_playbook.md`](./references/swarm_qa_playbook.md).
2. **Mode 2 — Subagent / Workflow Tool Available** (Antigravity non-swarm, Claude Code, Codex, Cursor, OpenCode):
   - Fan out per-shot `producer` workers and grade EVERY output with a **fresh zero-history `auditor` subagent**.
   - Follow [`references/subagent_serial_sop.md`](./references/subagent_serial_sop.md) (**Section A**).
3. **Mode 3 — Single Agent Only (No Swarm / No Subagents)**:
   - Execute the strict serial CLI state machine (`init-bible` → `plan` → `keyframe-gate` → `generate` → `inspect --vlm-mode agent-native` → `apply-verdict` → `iterate` → `assemble-hypit`) with mandatory self-bias controls.
   - Follow [`references/subagent_serial_sop.md`](./references/subagent_serial_sop.md) (**Section B**).

---

## 4. 7-Stage Pipeline & 99% Golden QA Gate

```text
Stage 1: Product Bible + Gate G1 (OCR locks, CIELAB D65 palette, silhouette aspect, zone ownership, canonical_sheet.png)
   ↓
Stage 2: Script-to-Shot Planner (3–6s atomic shots, L1/L2/L3 risk tier, ordered refs, 24 empirical rules, CNY estimate)
   ↓  [STOP for explicit user approval before any paid --live call]
Stage 3: Pre-Video 2K Keyframe Anchor Gate (Cangyuan GPT Image 2.6 -> audit >= 99.0% before video spend)
   ↓
Stage 4: Video Generation + Idempotent Receipt Ledger (AutoDL minimax_h3_zm_u24 or "高速版" u08; save task_id first!)
   ↓
Stage 5: Independent Multi-Layer Inspection (¥0 FFmpeg/OCR/ΔE00/IoU/SSIM + independent Buyer-Eyes VLM -> Hard-Fail Veto)
   ↓  [If composite_score < 99.0 OR critical > 0 OR major > 0]
Stage 6: Per-Shot L1 -> L5 Surgical Self-Iteration (Pareto best retention; never re-run already-passing shots)
   ↓  [All shots PASS >= 99.0% or surgical escalation finalized]
Stage 7: Local Hypit Assembly + Post-Gen Subtitles/Audio + Whole-Video Audit + audit_report.html
```

### Non-Negotiable Scoring & Repair Rules
- **Generator NEVER grades its own output.**
- **Hard-Fail Veto (`<= 85.0`)**: Any `critical` defect (`LOGO_GARBLE`, `BRAND_TEXT_CORRUPTION`, `FORBIDDEN_TEXT`, `HALLUCINATED_OVERLAY_TEXT`, `SHAPE_MUTATION`, critical `COLOR_SHIFT`, `STRUCTURAL_HALLUCINATION`, `FRONT_BACK_INVERSION`, `ZONE_VIOLATION`) caps score at `<= 85.0` and CANNOT be overridden by VLM praise.
- **Pass Threshold**: `composite_score >= 99.0` **AND** `critical == 0` **AND** `major == 0`.
- **L1–L5 Repair Escalation** (max 2 retries at same level before forced escalation):
  - `L1_PROMPT_PATCH`: Lock spelling, hex/finish, zone rules, explicit negative text/watermark locks.
  - `L2_KEYFRAME_REANCHOR`: Re-generate 2K anchor straight from Product Bible (star topology, never snowball bad frames).
  - `L3_TEMPORAL_ANCHOR_TIGHTEN`: Cut motion amplitude by 50%, trim shot to 2–4s, tighten start/end visual span.
  - `L4_PROVIDER_STRATEGY_SWITCH`: Switch strategy (e.g., packshot lock / multi-ref binding) or fallback image model (`Nano Banana 3`) within authorized base stack ONLY.
  - `L5_HYBRID_COMPOSITE_OR_SPLIT`: Zero-touch deterministic RGBA alpha product composite over AI scene backdrop (`local_composite`) or split 180° turn into separate front + back shots.

---

## 5. References Included in This Skill

- [`references/base_stack_setup.md`](./references/base_stack_setup.md) — Desensitized setup & self-healing SOP for Hypit, Cangyuan (via Ego Lite), and AutoDL, plus ready-to-copy user task template.
- [`references/swarm_qa_playbook.md`](./references/swarm_qa_playbook.md) — Complete 5-role Gemini `/swarm` roster, disjoint ownership, board protocol, and parallel self-iteration loop.
- [`references/subagent_serial_sop.md`](./references/subagent_serial_sop.md) — Section A (Subagent / Workflow zero-history auditor) & Section B (Single-agent serial pause-and-resume CLI state machine).
