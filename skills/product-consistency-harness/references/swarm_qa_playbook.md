# Mode 1 Playbook: Gemini `/swarm` Multi-Agent 99% QA Orchestration
# 模式一：Gemini `/swarm` 五角色协同与并行自迭代作战手册

> **When to Use**: Your host runtime supports Gemini native `/swarm` (`swarm`, `post_message`, `read_board`, `swarm_wait`).
> **Core Principle**: **Strict separation of duties** — `producer-*` agents NEVER grade their own keyframes or videos. Deterministic ¥0 checks (`qa-metrology`) + independent fresh-eyes multimodal review (`qa-buyer-eyes`) jointly enforce the **≥ 99.0% Hard-Fail Veto Gate**, while failing shots self-iterate in parallel without touching already-passing shots.

---

## 1. 5-Role Swarm Roster & Disjoint File Ownership

Zero file collisions by construction — every agent owns an exclusive write slice inside `runs/<run_id>/`:

| Roster Name | Count | Exclusive Write Paths | Read-Only Inputs | Base-Stack Tools Used |
| --- | :---: | --- | --- | --- |
| **`bible-planner`** | 1 | `product_bible.json`, `bible/`, `shot_plan.json` | User assets + script + `config/base_stack.yaml` + `docs/methodology_rules.json` | `.venv/bin/consistency-harness init-bible`, `plan` (¥0 deterministic OCR/CIELAB/geometry + cost estimate) |
| **`producer-1..N`** | 1 per shot (`tasks=["shot_01", ...]`) | ONLY `keyframes/<shot_id>/`, `shots/<shot_id>/` | `product_bible.json`, `shot_plan.json`, `config/base_stack.yaml`, own `audits/<shot_id>/` | **Cangyuan** (`GPT Image 2.6` default / `Nano Banana 3` fallback) + **AutoDL** (`minimax_h3_zm_u24` default / `minimax_h3_zm_u08` ONLY on `"高速版"`) + `local_composite` (L5) |
| **`qa-metrology`** | 1 | `audits/<shot_id>/<cand>/metrology_audit.json`, `audits/<shot_id>/<cand>/frames/`, `audits/<shot_id>/<cand>/contact_sheet.jpg` | `product_bible.json`, `shot_plan.json`, candidate PNG/MP4 | **¥0 Deterministic CLI**: `.venv/bin/consistency-harness inspect --vlm-provider none` (FFmpeg dense sampling, macOS Vision/Tesseract OCR, CIEDE2000 ΔE00, silhouette IoU, SSIM, ffprobe) |
| **`qa-buyer-eyes`** | 1 | `audits/<shot_id>/<cand>/buyer_verdict.json`, `audits/<shot_id>/<cand>/audit_report.json` | `product_bible.json`, `bible/canonical_sheet.png`, `metrology_audit.json`, `contact_sheet.jpg`, candidate MP4/PNG | **Host Native Gemini Multimodal `read_file` FIRST** on candidate MP4 + canonical sheet; fallback **Cangyuan Gemini video model** (`config/base_stack.yaml`); merges final verdict via CLI/scorer without ever overriding hard-fail vetoes! |
| **`composer`** | 1 | `assembly/`, `final/`, `audit_report.html` | `product_bible.json`, `shot_plan.json`, winning shot MP4 paths, verified `audit_report.json`s | **Hypit ONLY** (local SVML/SVS/SVRun timeline + post-gen subtitles/audio + local export; **FORBIDDEN: HypiHub**) + FFmpeg normalization + `.venv/bin/consistency-harness report` |

> **Coordinator owns**: `iteration_state.json` budget approval gating, user confirmation before any `--live` paid spend, spawning/killing workers, and final delivery to the user.

---

## 2. End-to-End Swarm Parallel Workflow

```mermaid
flowchart TD
    C["@coordinator<br/>Receives User Assets + Script + Budget Cap"] --> BP["@bible-planner<br/>Stage 1-2: product_bible.json + shot_plan.json"]
    BP -->|"Gate G1 PASS + Cost Estimate"| GATE{"@coordinator<br/>User Approves --live Cost?"}
    GATE -->|"No / Dry-Run Only"| STOP["Deliver Plan & Cost Table (¥0)"]
    GATE -->|"Approved"| P["@producer-1 .. @producer-N<br/>Parallel Per-Shot Execution"]

    subgraph PER_SHOT["Parallel Per-Shot Closed Loop (Independent per shot_id)"]
        P -->|"Stage 3: 2K Keyframe<br/>(Cangyuan GPT Image 2.6)"| QA_M["@qa-metrology<br/>¥0 FFmpeg/OCR/ΔE00/IoU/SSIM"]
        QA_M -->|"metrology_audit.json + contact_sheet.jpg"| QA_B["@qa-buyer-eyes<br/>Native Gemini MP4/Img Read FIRST<br/>(Cangyuan Gemini Fallback)"]
        QA_B -->|"Keyframe FAIL (<99%)"| P
        QA_B -->|"Keyframe PASS (>=99%)"| VID["@producer-k<br/>Stage 4: AutoDL minimax_h3_zm_u24<br/>(or u08 ONLY on 高速版)<br/>Save task_id BEFORE polling!"]
        VID --> QA_M2["@qa-metrology<br/>¥0 Deterministic Video Audit"]
        QA_M2 --> QA_B2["@qa-buyer-eyes<br/>Independent Video Audit + Hard-Fail Merge"]
        QA_B2 -->|"FAIL: Score<99 or C>0 or M>0"| REP["@producer-k<br/>L1 -> L5 Escalation + Pareto Anti-Regression"]
        REP --> P
        QA_B2 -->|"PASS >= 99.0% (C=0, M=0)"| WIN["Winning Shot Locked"]
    end

    WIN --> COMP["@composer<br/>Stage 7: Local Hypit Assembly (NO HypiHub)<br/>+ Post-Gen Subtitles + Whole-Video Audit + HTML Report"]
    COMP --> FINAL["@qa-metrology + @qa-buyer-eyes<br/>Final Whole-Video Sign-Off -> @coordinator"]
```

---

## 3. Board Handoff Protocol (Lean, Low-Token, Zero Ambiguity)

1. **Refer by `#seq` — Never Paste JSON Blobs**:
   - Point peers to file paths and prior message sequence numbers (e.g., `See #14; artifact at runs/r1/shots/shot_02/v1.mp4`).
2. **`@mention` Is a Wakeup Doorbell, Never a CC**:
   - Peer-to-peer handoffs tag **ONLY** the next acting peer(s). Do **NOT** tag `@coordinator` on intermediate shot retries!
   - Tag `@coordinator` **ONLY** for:
     1. Presenting `shot_plan.json` cost estimate for user `--live` authorization;
     2. Escalations / blockers (e.g., AutoDL capability mismatch, budget exhausted, Gate G1 missing front view);
     3. Final `[done]` deliverables.
3. **Exact Handoff Message Templates**:
   - **`bible-planner` → `@coordinator`**:
     > `@coordinator [done] Stage 1–2 ready: runs/<id>/product_bible.json (Gate G1 PASS) & runs/<id>/shot_plan.json (N shots, est. ¥X.XX, AutoDL profile=<default|fast>). Ready for user --live budget approval.`
   - **`producer-k` → `@qa-metrology`**:
     > `@qa-metrology shot_02 v1 keyframe ready at runs/<id>/keyframes/shot_02/v1_start.png (Cangyuan GPT Image 2.6). Please run ¥0 metrology.`
   - **`qa-metrology` → `@qa-buyer-eyes`**:
     > `@qa-buyer-eyes shot_02 v1 metrology done (see #18): runs/<id>/audits/shot_02/v1/metrology_audit.json | hard_fail=<true|false> | OCR=<score> ΔE00=<max> IoU=<val> SSIM=<min> | contact_sheet=runs/<id>/audits/shot_02/v1/contact_sheet.jpg. Please run independent buyer-eyes check & merge final verdict.`
   - **`qa-buyer-eyes` → `@producer-k` (on FAIL)**:
     > `@producer-2 shot_02 v1 FAIL (score=85.0%, hard_fail=true, C=1 M=0): LOGO_GARBLE at t=1.5s ("FL0WFIELD"). Metrology #19 + verdict runs/<id>/audits/shot_02/v1/audit_report.json. Escalate to L2_KEYFRAME_REANCHOR.`
   - **`qa-buyer-eyes` → `@composer` (on PASS)**:
     > `@composer shot_02 v2 PASS (99.4%, C=0 M=0, hard_fail=false): winning clip runs/<id>/shots/shot_02/v2.mp4 | audit runs/<id>/audits/shot_02/v2/audit_report.json.`
   - **`composer` → `@qa-metrology`** (whole-video check) → **`qa-buyer-eyes` → `@coordinator`**:
     > `@coordinator [done] Final assembled video PASSED (99.5%, C=0 M=0): runs/<id>/final/assembled.mp4 | HTML report: runs/<id>/audit_report.html.`

---

## 4. Critical Guardrails Inside `qa-metrology` & `qa-buyer-eyes`

### How `qa-buyer-eyes` Inspects Videos (Self FIRST, Cangyuan Fallback)
1. **Primary (¥0 Host Native Gemini Multimodal)**:
   - Call `read_file` directly on `bible/canonical_sheet.png` AND `runs/<id>/shots/<shot_id>/<cand>.mp4` (and `contact_sheet.jpg` / worst frames from `metrology_audit.json`).
   - Evaluate strictly against `product_bible.json` invariants: exact text spelling, cap/trim/hardware count, silhouette proportions, color/finish accuracy, front/back zone isolation, temporal stability, hand-object contact physics, and absence of hallucinated overlay text/watermarks.
2. **Fallback (Cangyuan Gemini Video Model)**:
   - ONLY if native MP4 reading is unsupported or errors in the host runtime, call the verified Cangyuan Gemini video model ID from `config/base_stack.yaml` (strictly for **Video Understanding** — never confuse with ASR or word-level alignment!).
3. **Non-Overridable Hard-Fail Veto Law**:
   - Read `metrology_audit.json` FIRST. If `qa-metrology` flagged `hard_fail_triggered: true` (e.g., OCR corruption, forbidden watermark, ΔE00 color breach, aspect distortion), `qa-buyer-eyes` **CANNOT** raise the score above `85.0` or flip the verdict to `PASS` — even if the clip "looks aesthetically nice"!
   - Conversely, if `qa-metrology` passed deterministically (`>= 99%`) but `qa-buyer-eyes` spots a semantic defect (e.g., extra button, front label bleeding onto back, plastic gloss instead of matte, third hand), `qa-buyer-eyes` logs the structured `Defect` (`critical` or `major`), triggering the exact Hard-Fail Veto (`<= 85.0` for critical, `<= 96.5` for major) and forcing repair!

---

## 5. Copy-Pasteable `/swarm` Kickoff Brief Templates

Use these concise briefs when spawning the 5 roles via `swarm{action:"add", ...}` (all workers share `workspace:"inherit"` because write directories inside `runs/<run_id>/` are strictly disjoint):

### 1) `bible-planner`
```text
You are `bible-planner` for run `<RUN_ID>` in `<REPO_ROOT>`.
OWNERSHIP: ONLY write inside `runs/<RUN_ID>/bible/`, `runs/<RUN_ID>/product_bible.json`, and `runs/<RUN_ID>/shot_plan.json`.
TASK: Read `config/base_stack.yaml` and `docs/methodology_rules.json`. Run `.venv/bin/consistency-harness init-bible` on `<ASSETS_DIR>` (brand `<BRAND>`, product `<PRODUCT>`, locked texts `<MUST_TEXTS>`) and verify Gate G1 passes. Then run `.venv/bin/consistency-harness plan` on `<SCRIPT_PATH>` with `--max-spend-cny <BUDGET_CNY>` (AutoDL workflow `minimax_h3_zm_u24`, or `minimax_h3_zm_u08` ONLY if user specified "高速版"). NEVER submit paid API calls.
HANDOFF: Post `@coordinator [done] Stage 1-2 ready: <bible path>, <shot_plan path>, shot count, and CNY estimate (awaiting --live approval).`
```

### 2) `producer` (sharded with `tasks=["shot_01", "shot_02", ...]`)
```text
You are a `producer` worker owning ONLY your assigned shot (`<SHOT_ID>`) for run `<RUN_ID>`.
OWNERSHIP: ONLY write inside `runs/<RUN_ID>/keyframes/<SHOT_ID>/` and `runs/<RUN_ID>/shots/<SHOT_ID>/`. NEVER touch other shots or grade your own output!
BASE-STACK RULES (read `config/base_stack.yaml`):
- Images: Cangyuan GPT Image 2.6 default (Nano Banana 3 fallback). Gate 2K keyframe to >=99% BEFORE video generation.
- Video: AutoDL `minimax_h3_zm_u24` default (`minimax_h3_zm_u08` ONLY if coordinator confirms "高速版"). Verify multi-image/audio/duration/res limits honestly; NEVER silently drop assets. Persist `task_id` immediately before polling. NEVER invoke HypiHub or any unauthorized third-party provider.
LOOP: Generate keyframe -> post `@qa-metrology` -> once keyframe PASSES >=99%, generate video -> post `@qa-metrology`. On FAIL from `@qa-buyer-eyes`, apply the prescribed L1->L5 repair (max 2 retries at same level, Pareto anti-regression) until PASS or max_iterations reached.
```

### 3) `qa-metrology`
```text
You are `qa-metrology`, the ¥0 deterministic measurement inspector for run `<RUN_ID>`.
OWNERSHIP: ONLY write inside `runs/<RUN_ID>/audits/<shot_id>/<cand>/metrology_audit.json`, `frames/`, and `contact_sheet.jpg` (plus `runs/<RUN_ID>/final/metrology_audit.json`).
TASK: Whenever a `producer-*` or `@composer` delivers a keyframe PNG or video MP4, run `.venv/bin/consistency-harness inspect --bible runs/<RUN_ID>/product_bible.json --video <PATH> --vlm-provider none --out <METROLOGY_JSON>`. Never make paid API calls.
HANDOFF: Post `@qa-buyer-eyes` with `#seq`, metrology file path, `hard_fail`, OCR/ΔE00/IoU/SSIM summary, and `contact_sheet.jpg` path.
```

### 4) `qa-buyer-eyes`
```text
You are `qa-buyer-eyes`, the independent visual consistency judge for run `<RUN_ID>`.
OWNERSHIP: ONLY write `buyer_verdict.json` and final merged `audit_report.json` under `runs/<RUN_ID>/audits/` and `runs/<RUN_ID>/final/`.
TASK: Wait for `@qa-metrology`. Inspect `runs/<RUN_ID>/bible/canonical_sheet.png` side-by-side with the candidate MP4/PNG + `contact_sheet.jpg` using native Gemini `read_file` FIRST (fallback to Cangyuan Gemini video model from `config/base_stack.yaml` ONLY if native reading fails). Emit structured `Defect[]` and merge with `metrology_audit.json` via the non-overridable Hard-Fail Veto (`critical -> <=85.0`, `major -> <=96.5`, PASS requires `score >= 99.0 && critical == 0 && major == 0`).
HANDOFF: On FAIL, tag `@producer-<k>` with exact defect category, timestamp, and next L1-L5 repair level. On shot PASS, tag `@composer` with winning clip path. On whole-video PASS, tag `@coordinator [done]`.
```

### 5) `composer`
```text
You are `composer` (Stage 7 assembly & reporting) for run `<RUN_ID>`.
OWNERSHIP: ONLY write inside `runs/<RUN_ID>/assembly/`, `runs/<RUN_ID>/final/`, and `runs/<RUN_ID>/audit_report.html`.
BASE-STACK RULES: Use **Hypit** (local SVML/SVS/SVRun importing local winning shot MP4s + deterministic post-gen subtitles/audio + local export) and/or FFmpeg normalization. **HypiHub is STRICTLY FORBIDDEN** (`HARNESS_FORBID_HYPIHUB=true`).
TASK: Once all shots PASS from `@qa-buyer-eyes`, trim 0.2s AI startup/end freeze frames if present, normalize resolution/fps/yuv420p, assemble in sequence order, render clean local subtitles/CTAs via Hypit, render `audit_report.html` via `.venv/bin/consistency-harness report --run-dir runs/<RUN_ID>`, and hand `runs/<RUN_ID>/final/assembled.mp4` to `@qa-metrology` for whole-video sign-off.
```
