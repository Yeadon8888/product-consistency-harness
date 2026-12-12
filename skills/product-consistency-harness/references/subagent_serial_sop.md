# Mode 2 & Mode 3 Playbook: Subagent Fan-Out & Single-Agent Strict Serial SOP
# 模式二（Subagent/Workflow 并发）与模式三（单 Agent 严格串行状态机）作战手册

> **When to Use**: Your runtime does **NOT** have Gemini `/swarm` (e.g., Antigravity non-swarm, Claude Code, Codex, Cursor, OpenCode, or a single-session CLI agent).
> **Non-Negotiable Invariants** (identical across ALL modes):
> - Base stack ONLY: **Hypit** (local orchestration/subtitles/export — **NO HypiHub**) + **沧元算力** (`GPT Image 2.6` default / `Nano Banana 3` fallback; Gemini video understanding fallback) + **AutoDL** (`minimax_h3_zm_u24` default / `minimax_h3_zm_u08` ONLY on `"高速版"`).
> - Generator **NEVER** grades its own output.
> - Deterministic ¥0 checks (`consistency-harness inspect`) + Hard-Fail Veto (`<= 85.0`) **CANNOT** be overridden; PASS requires `composite_score >= 99.0`, `critical == 0`, `major == 0`.
> - **NEVER** trigger paid AutoDL/Cangyuan jobs without presenting the cost estimate and receiving explicit user approval + `--live`. Always persist `task_id` immediately before polling.

---

## Section A — Mode 2: Subagent / Workflow Fan-Out Mode

*(Use in Antigravity non-swarm, Claude Code `Agent`/Task tool, Codex, Cursor, OpenCode, or `run_workflow`.)*

### A.1 Orchestration Topology
The main agent acts as **Coordinator** (owns `iteration_state.json`, user budget approval, and final handoff) and delegates two cleanly separated subagent roles:

1. **Per-Shot `producer` Subagents (Parallel Fan-Out)**:
   - Spawn one `producer` subagent per `shot_id` (`shot_01`..`shot_N`), each with an exclusive write directory (`runs/<run_id>/keyframes/<shot_id>/` and `runs/<run_id>/shots/<shot_id>/`).
   - `producer` generates Stage 3 2K keyframes (Cangyuan `GPT Image 2.6`, fallback `Nano Banana 3`) and Stage 4 videos (AutoDL `minimax_h3_zm_u24` or `"高速版"` `minimax_h3_zm_u08`), persists `task_id` before polling, and returns ONLY file paths + metadata — **never a quality verdict**.
2. **Fresh-Context Zero-History `auditor` Subagent (Mandatory Separation of Duties)**:
   - For **every** keyframe and video candidate, the Coordinator FIRST runs the ¥0 deterministic check:
     ```bash
     .venv/bin/consistency-harness inspect \
       --bible runs/<run_id>/product_bible.json \
       --video <candidate_path> \
       --vlm-provider none \
       --out runs/<run_id>/audits/<shot_id>/<cand>/metrology_audit.json
     ```
   - Then the Coordinator spawns a **BRAND-NEW, ZERO-HISTORY `auditor` subagent** (never reuse a `producer` session or carry prior conversation history!).
   - **What the `auditor` subagent receives (and NOTHING ELSE)**:
     1. `runs/<run_id>/product_bible.json` + `runs/<run_id>/bible/canonical_sheet.png`
     2. `runs/<run_id>/audits/<shot_id>/<cand>/metrology_audit.json` + `contact_sheet.jpg`
     3. The candidate artifact path (`.png` keyframe or `.mp4` clip)
     4. The Buyer-Eyes JSON rubric below
   - **What the `auditor` subagent MUST NOT receive**:
     - Producer prompts, retry excuses, "I tried hard to fix it" narratives, or previous candidate rationalizations!
   - **How the `auditor` inspects**:
     - Uses **host native multimodal `read_file`** on `canonical_sheet.png` + candidate `.mp4`/`.png` + `contact_sheet.jpg` FIRST; falls back to **Cangyuan Gemini video model** (`config/base_stack.yaml`) ONLY if native video/image inspection is unavailable.
     - Emits strict JSON (`buyer_verdict.json`) containing `defects[]`, per-dimension scores, and `recommended_repair_level`.
   - **Deterministic Merge**:
     - Coordinator merges `buyer_verdict.json` with `metrology_audit.json` via the CLI/scorer (`apply-verdict` / `ConsistencyInspector`), which mathematically enforces Hard-Fail Vetoes (`critical -> <=85.0`, `major -> <=96.5`).
   - **Loop**:
     - If `FAIL` and attempts/budget remain -> spawn a fresh `producer` repair call for **ONLY the failing `shot_id`** at the escalated `L1 -> L5` level (preserving already-passing shots and Pareto-best candidates).
     - Once all shots `PASS` -> Coordinator runs Stage 7 local **Hypit** assembly (NO HypiHub!) + whole-video audit via a final zero-history `auditor` + `consistency-harness report`.

### A.2 Copy-Pasteable Subagent Prompts

#### Prompt 1: Per-Shot `producer` Subagent
```text
Role: Shot Producer for `<SHOT_ID>` (Attempt `v<K>`) in `<REPO_ROOT>`.
Write Scope (EXCLUSIVE): `runs/<RUN_ID>/keyframes/<SHOT_ID>/` and `runs/<RUN_ID>/shots/<SHOT_ID>/`.
Inputs (READ-ONLY): `config/base_stack.yaml`, `runs/<RUN_ID>/product_bible.json`, `runs/<RUN_ID>/shot_plan.json`, and (if retry) `runs/<RUN_ID>/audits/<SHOT_ID>/v<K-1>/audit_report.json`.
Rules:
1. Base stack ONLY: Cangyuan (`GPT Image 2.6` default / `Nano Banana 3` fallback) for keyframes; AutoDL (`minimax_h3_zm_u24` default; `minimax_h3_zm_u08` ONLY if `"高速版"` was explicitly approved) for video; `local_composite` for L5 escape hatch. NEVER call HypiHub or unauthorized third-party APIs.
2. Verify multi-image/audio/duration/res limits in `config/base_stack.yaml` honestly — NEVER silently drop inputs.
3. Persist `task_id` to receipt JSON immediately on AutoDL submission BEFORE polling.
4. Do NOT self-grade or claim PASS. Return ONLY the generated file path(s), `task_id`, exact model/workflow used, and actual CNY cost.
```

#### Prompt 2: Fresh Zero-History `auditor` Subagent (Buyer-Eyes Rubric)
```text
Role: Independent Zero-History Product Consistency Auditor (Buyer-Eyes).
You have ZERO knowledge of how this media was prompted. Assume defects exist until disproven by pixels.
Inspect ONLY these files:
- Ground Truth Bible: `runs/<RUN_ID>/product_bible.json`
- Ground Truth Visuals: `runs/<RUN_ID>/bible/canonical_sheet.png`
- Deterministic Metrology (¥0): `runs/<RUN_ID>/audits/<SHOT_ID>/<CAND>/metrology_audit.json`
- Candidate Visuals: `<CANDIDATE_PNG_OR_MP4>` and `runs/<RUN_ID>/audits/<SHOT_ID>/<CAND>/contact_sheet.jpg`

Method:
1. Read `metrology_audit.json` first. Any deterministic hard-fail (OCR mismatch, forbidden text/watermark, ΔE00 color breach, aspect/IoU distortion) is NON-OVERRIDABLE (`score <= 85.0`).
2. Read `canonical_sheet.png` and `<CANDIDATE_PNG_OR_MP4>` directly using native multimodal vision FIRST (only fall back to Cangyuan Gemini video model from `config/base_stack.yaml` if native reading is unavailable).
3. Audit every invariant: exact brand/model spelling, cap/pump/hardware count, silhouette proportion, finish (matte/gloss/metal), front/back zone isolation, temporal stability, hand-object contact, and zero hallucinated subtitles/watermarks.
4. Write strict JSON to `runs/<RUN_ID>/audits/<SHOT_ID>/<CAND>/buyer_verdict.json` with keys:
   `{ "vlm_provider": "agent_native|cangyuan_gemini", "frames_inspected": <int>, "summary": "<concise findings>", "dimension_overrides": { "brand_logo_text": <0-100>, "geometry_silhouette": <0-100>, "color_material": <0-100>, "detail_zone_ownership": <0-100>, "temporal_stability": <0-100> }, "defects": [ { "category": "<ENUM>", "severity": "critical|major|minor", "timestamp_sec": <float>, "expected": "...", "observed": "...", "root_cause_hypothesis": "...", "recommended_repair_level": "L1_PROMPT_PATCH|L2_KEYFRAME_REANCHOR|L3_TEMPORAL_ANCHOR_TIGHTEN|L4_PROVIDER_STRATEGY_SWITCH|L5_HYBRID_COMPOSITE_OR_SPLIT" } ] }`
Return the path to `buyer_verdict.json` and a 3-line verdict summary.
```

---

## Section B — Mode 3: Single-Agent Strict Serial State-Machine Mode

*(Use when neither `/swarm` nor subagents are available — a single terminal/IDE agent executes every stage strictly through the CLI state machine.)*

### B.1 The 8-Step Serial State Machine

```text
1. init-bible ──▶ 2. plan (STOP: user confirms budget!) ──▶ 3. keyframe-gate (Cangyuan 2K >=99%)
                                                                      │
                                                                      ▼
6. apply-verdict ◀── 5. inspect --vlm-mode agent-native ◀── 4. generate (AutoDL u24 / "高速版" u08)
        │              (CLI pauses -> agent reads MP4 natively)
        ├── FAIL (<99% or C>0 or M>0) ──▶ 7. iterate (L1->L5 per-shot repair, Pareto best) ──▶ Step 3/4
        └── ALL PASS ──▶ 8. assemble-hypit (local Hypit, NO HypiHub) + final inspect + report
```

### B.2 Concrete Step-by-Step Commands

> **CLI Compatibility Note**: Verify exact flags installed in your branch via `.venv/bin/consistency-harness --help` and `<subcommand> --help`. Core commands (`doctor`, `init-bible`, `plan`, `run`, `inspect`, `iterate`, `report`, `ui`) are always present; pause-and-resume agent hooks (`--vlm-mode agent-native`, `apply-verdict`, `assemble-hypit`) are documented below for single-agent native Gemini vision integration.

#### Step 1 — Stage 1: Lock Product Bible & Gate G1 (¥0)
```bash
.venv/bin/consistency-harness init-bible \
  --assets <ASSETS_DIR> \
  --product-name "<PRODUCT_NAME>" \
  --brand "<BRAND>" \
  --must-text "<BRAND>" --must-text "<PRODUCT_NAME>" \
  --out runs/<RUN_ID>
```
Verify `Gate G1: PASS` and visually inspect `runs/<RUN_ID>/bible/canonical_sheet.png`.

#### Step 2 — Stage 2: Compile Consistency-Aware Shot Plan & Cost Estimate (¥0)
```bash
.venv/bin/consistency-harness plan \
  --bible runs/<RUN_ID>/product_bible.json \
  --script <SCRIPT_PATH> \
  --max-spend-cny 20.0 \
  --out runs/<RUN_ID>/shot_plan.json
```
**MANDATORY PAUSE**: Show the user `runs/<RUN_ID>/shot_plan.json` (shot breakdown, AutoDL workflow `minimax_h3_zm_u24` vs `"高速版"` `minimax_h3_zm_u08`, multi-image/audio spec honesty check, and projected CNY cost). **Do NOT proceed to paid generation until the user explicitly approves.**

#### Step 3 — Stage 3: Pre-Video 2K Keyframe Anchor Gate (Cangyuan)
- Generate Start (and End, if `first_last_frame_lock`) 2K keyframes via **Cangyuan GPT Image 2.6** (fallback **Nano Banana 3** per `config/base_stack.yaml`).
- Audit each keyframe using Step 5 + Step 6 below until keyframe passes `>= 99.0%` (`critical == 0`, `major == 0`) — stopping 80%+ of drift before spending AutoDL video credits!

#### Step 4 — Stage 4: Video Generation + Immediate `task_id` Persistence (AutoDL)
- Submit each shot to AutoDL Hosted ComfyUI (`minimax_h3_zm_u24` default; `minimax_h3_zm_u08` ONLY if user requested `"高速版"`).
- **Immediately save `task_id`** in `iteration_state.json` / receipt ledger **before** polling status.
- Download finished clip to `runs/<RUN_ID>/shots/<shot_id>/v<K>.mp4`.

#### Step 5 — Stage 5a: Deterministic Inspection + Pause-and-Resume Hook (`--vlm-mode agent-native`)
Run the CLI deterministic inspection layer first (¥0):
```bash
# With agent-native pause hook (when supported by CLI):
.venv/bin/consistency-harness inspect \
  --bible runs/<RUN_ID>/product_bible.json \
  --shot-plan runs/<RUN_ID>/shot_plan.json \
  --shot-id <SHOT_ID> \
  --video runs/<RUN_ID>/shots/<SHOT_ID>/v<K>.mp4 \
  --vlm-mode agent-native \
  --out runs/<RUN_ID>/audits/<SHOT_ID>/v<K>/audit_report.json

# Baseline fallback flag (if running deterministic metrology standalone):
.venv/bin/consistency-harness inspect \
  --bible runs/<RUN_ID>/product_bible.json \
  --video runs/<RUN_ID>/shots/<SHOT_ID>/v<K>.mp4 \
  --vlm-provider none \
  --out runs/<RUN_ID>/audits/<SHOT_ID>/v<K>/metrology_audit.json
```
**How the Pause-and-Resume Hook Works**:
1. The CLI runs all ¥0 deterministic checks (`ffprobe`, FFmpeg dense frames + `contact_sheet.jpg`, macOS Vision/Tesseract OCR, CIEDE2000 ΔE00, silhouette IoU, SSIM flicker), writes the deterministic baseline + structured inspection prompt bundle, and **pauses** (exiting cleanly with pending-verdict status).
2. The host single agent now enters **Cold-Audit Mode** (see B.3 below), reads `bible/canonical_sheet.png` + the candidate `.mp4` + `contact_sheet.jpg` using **native Gemini multimodal vision** (or Cangyuan Gemini fallback if the host cannot read video), and writes `runs/<RUN_ID>/audits/<SHOT_ID>/v<K>/buyer_verdict.json`.

#### Step 6 — Stage 5b: Resume & Enforce Hard-Fail Veto (`apply-verdict`)
Feed `buyer_verdict.json` back into the incorruptible CLI scorer:
```bash
.venv/bin/consistency-harness apply-verdict \
  --report runs/<RUN_ID>/audits/<SHOT_ID>/v<K>/deterministic_report.json \
  --verdict runs/<RUN_ID>/audits/<SHOT_ID>/v<K>/buyer_verdict.json
```
The CLI validates the JSON schema, combines deterministic + VLM defects, **re-enforces non-overridable Hard-Fail Vetoes** (`critical -> score <= 85.0`, `major -> score <= 96.5`), and outputs the official `PASS` / `FAIL` decision.

For managed runs in `AWAITING_REVIEW`, use the directory of `metadata.pending_review.path` instead of the illustrative paths above. Include the exact `audit_id`, `frames_inspected`, every sampled `reviewed_frame_indices` entry in order, summary, five scores and defects. After `apply-verdict`, run `consistency-harness resume --run-dir "$RUN_DIR"`. Obtain explicit budget authorization for any further paid work and add `--live` only for that invocation. Preserve the media and the deterministic report.

#### Step 7 — Stage 6: Surgical Per-Shot Self-Iteration (`iterate`)
If `FAIL` and attempts/budget remain, surgically re-iterate ONLY the failing shot while preserving passing shots and Pareto-best candidates:
```bash
.venv/bin/consistency-harness iterate \
  --run-dir runs/<RUN_ID> \
  --shot <SHOT_ID> \
  --force-level <L1_PROMPT_PATCH|L2_KEYFRAME_REANCHOR|L3_TEMPORAL_ANCHOR_TIGHTEN|L4_PROVIDER_STRATEGY_SWITCH|L5_HYBRID_COMPOSITE_OR_SPLIT> \
  --live
```
Repeat Steps 3–6 for that shot until `PASS` (`>= 99.0%`, `C=0`, `M=0`) or `max_iterations` / budget cap triggers a surgical escalation report.

#### Step 8 — Stage 7: Local Hypit Assembly (`assemble-hypit`) + Final Audit + HTML Report
Assemble all winning local shot MP4s in **Hypit** (local files ONLY — **NEVER HypiHub**), add deterministic post-gen subtitles/CTAs & audio, run a final whole-video audit (Steps 5–6 on `final/assembled.mp4`), and generate the visual diff report:
```bash
# Local Hypit assembly (or deterministic FFmpeg assembly via Harness):
.venv/bin/consistency-harness assemble-hypit --run-dir runs/<RUN_ID>

# Refresh interactive visual diff & trajectory HTML report:
.venv/bin/consistency-harness report --run-dir runs/<RUN_ID>
```

---

### B.3 Single-Agent Anti-Self-Bias Protocol (防自评放水铁律)

When operating in Mode 3 (no separate auditor agent), you MUST enforce these 4 psychological & technical firewalls before writing `buyer_verdict.json`:

1. **Pixel-Only Evidence**: Never judge from memory of your generation prompt ("I wrote FLOWFIELD in the prompt so it's probably fine"). Open `canonical_sheet.png` and the actual candidate MP4/frames side-by-side and read every letter/pixel.
2. **Deterministic Failures Win Automatically**: If `metrology_audit.json` reports ANY OCR mismatch, forbidden text, ΔE00 breach, or aspect distortion, **immediately copy it as a `critical` defect** — never rationalize it away as "slight lighting variation".
3. **Checklist Sweep**: Explicitly verify all 6 failure axes on EVERY frame in `contact_sheet.jpg`:
   - Brand/packaging exact spelling & crispness
   - Silhouette aspect ratio & cap/neck/body geometry
   - Signature Pantone/Lab color & surface finish (matte vs glossy vs metallic)
   - Front/back/side zone isolation (zero cross-view bleed)
   - Temporal stability (no boiling micro-text, morphing edges, or frame-to-frame jump)
   - Zero hallucinated subtitles, prices, watermarks, or duplicated product instances
4. **Let `apply-verdict` Decide**: Never manually edit `passed: true` or hand-type `composite_score: 99.5` into `audit_report.json`; always let the CLI scorer compute the final score and pass/fail badge.
