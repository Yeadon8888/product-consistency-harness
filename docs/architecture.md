# Product Consistency Video Harness — System Architecture

> **Target**: **>= 99.0% Product Consistency** for AI-generated product videos via a closed-loop, evidence-driven generation, multi-layer inspection, and automated self-iteration Harness.
> **Companion Contracts**:
> - [local_capabilities.md](./local_capabilities.md)
> - [product_bible.schema.json](../schemas/product_bible.schema.json)
> - [shot_plan.schema.json](../schemas/shot_plan.schema.json)
> - [audit_report.schema.json](../schemas/audit_report.schema.json)
> - [iteration_state.schema.json](../schemas/iteration_state.schema.json)

---

## 1. Acceptance and audit scope

The 99-point threshold is an internal release gate. A measured business acceptance rate requires a separate labeled evaluation set. [Reviewed masters and handoff checks](reviewed_masters.md) describe source verification, the AWAITING_REVIEW state, resume behavior and delivery checks. The active provider contracts in config/base_stack.yaml take precedence over historical strategy examples below. Both supported AutoDL workflows use an opening reference and have no separate last-frame input.

1. **Single-Source Immutable Product Bible**: Extract and freeze every non-negotiable visual invariant (exact brand/packaging OCR strings, CIELAB color palette, silhouette aspect ratios, mandatory structural parts, front/back zone ownership, forbidden drifts) into `product_bible.json` with SHA-256 asset manifests BEFORE any generation runs.
2. **Pre-Video Zero-Waste Keyframe Anchor Gate**: Never send unverified keyframes or weak text prompts straight into expensive video diffusion. Synthesize multi-reference Start (and End) keyframes first, audit them to `>= 99%`, and only then animate them.
3. **Risk-Tiered Generation Strategy Routing**: Match each shot's motion complexity (`L1_LOW`, `L2_MEDIUM`, `L3_HIGH`) to the strongest consistency mechanism — ranging from zero-drift `static_packshot_motion` and `first_last_frame_lock` sandwiches to `multi_ref_r2v` and deterministic `hybrid_composite` overlays.
4. **Hybrid Deterministic + VLM Inspection with Hard-Fail Vetoes**: Combine zero-cost deterministic checks (`ffmpeg` dense sampling, macOS Vision/Tesseract OCR, CIELAB $\Delta E_{00}$, silhouette/aspect ratio, SSIM flicker) with structured side-by-side VLM auditing. Any critical logo garble, shape mutation, color shift, or structural hallucination **vetoes** the shot regardless of average aesthetics.
5. **Closed-Loop Surgical Self-Iteration with Anti-Regression**: Iterate **per shot** (preserving already-passing shots), map exact `Defect[]` records to a 5-level repair ladder (`L1` prompt patch -> `L2` keyframe re-anchor -> `L3` end-frame sandwich / lower motion -> `L4` model/strategy switch -> `L5` hybrid composite / shot split), retain the Pareto-best candidate to prevent regression, and produce a surgical escalation package if the iteration or budget cap is hit.

---

## 2. End-to-End 7-Stage Pipeline DAG

```mermaid
flowchart TD
    IN["User Inputs<br/>Product Photos + Constraints + Video Script"] --> S1

    subgraph S1["Stage 1: Product Bible & Canonical Asset Pack"]
        B1["Ingest & Tag Views<br/>(front/back/side/detail/logo/packaging)"] --> B2["Extract Invariants<br/>OCR + CIELAB Palette + Geometry + Zones"]
        B2 --> B3["Generate Canonical Pack<br/>Multi-View Sheet + Alpha Cutout + SHA-256"]
        B3 --> G1{"Gate G1: Bible Lock"}
    end

    G1 -->|"Missing Views / Contradictions"| ESC1["Block & Request Clarification"]
    G1 -->|"G1 PASS"| S2

    subgraph S2["Stage 2: Consistency-Aware Script-to-Shot Planner"]
        P1["Parse Script Beats + Methodology Rules"] --> P2["Assign Risk Tier (L1/L2/L3)<br/>& Shot Strategy + Motion Budget"]
        P2 --> P3["Bind Exact Ref Slots & Compile<br/>Invariant-Locked Prompts -> shot_plan.json"]
    end

    P3 --> LOOP

    subgraph LOOP["Per-Shot Closed-Loop Production (Stages 3–6, Independent per shot_id)"]
        S3["Stage 3: Pre-Video Keyframe Anchor Gate<br/>Multi-Ref Image Gen -> Image Audit >= 99%"]
        S3 -->|"Keyframe FAIL (<=3 tries)"| S3
        S3 -->|"Keyframe PASS"| S4["Stage 4: Multi-Provider Video Engine<br/>(H3 First-Last / Seedance / Veo / Local Composite / Mock)"]
        S4 --> S5["Stage 5: Multi-Layer Consistency Inspector<br/>FFmpeg Frames -> Deterministic CV/OCR -> Side-by-Side VLM -> Score + Defect[]"]
        S5 --> G99{"Score >= 99.0<br/>& 0 Critical & 0 Major?"}
        G99 -->|"NO & Budget/Rounds Left"| S6["Stage 6: Self-Iteration Controller<br/>Pareto Best Guard + L1->L5 Repair Playbook"]
        S6 -->|"L1/L3/L4/L5 Patch"| S4
        S6 -->|"L2 Re-Anchor"| S3
        G99 -->|"Budget/Rounds Exhausted"| ESC2["Select Best Candidate +<br/>Surgical Escalation Package"]
        G99 -->|"PASS >= 99%"| WIN["Lock Winning Shot Candidate"]
    end

    WIN --> S7
    ESC2 --> S7

    subgraph S7["Stage 7: Assembly, Visual Report, CLI & Local Web UI"]
        A1["FFmpeg / Hypit Assembly<br/>Uniform FPS/Res + Post-Gen Subtitles/Audio"] --> A2["Final Whole-Video Audit"]
        A2 --> A3["Generate audit_report.html + audit_report.json"]
        A3 --> A4["Interactive Local Web UI Diff Inspector<br/>& Manual/Auto Re-Iterate Controls"]
    end
```

---

## 3. Detailed Stage Specifications

### Stage 1: Product Bible & Canonical Asset Pack (`bible`)

- **Inputs**: Folder of raw product images, optional role manifest, user constraints/brand rules, script context.
- **Outputs**: `product_bible.json` (validated against `schemas/product_bible.schema.json`), `canonical_sheet.png`, `alpha_cutout.png`, SHA-256 asset manifest.
- **Operations**:
  1. **View Classification & Verification**: Classifies each input image into a `view_role` (`front`, `back`, `side_left`, `side_right`, `three_quarter`, `top`, `bottom`, `detail`, `logo_closeup`, `packaging`, `in_use`), validates resolution/aspect ratio, computes SHA-256 digests.
  2. **Deterministic Invariant Extraction (¥0)**:
     - **OCR**: Runs macOS Vision OCR (Tesseract fallback) on `front`, `back`, `logo_closeup`, and `packaging` assets to extract candidate exact brand/model strings (`must_preserve_text[]`).
     - **Color Truth**: Samples foreground ROI pixels (via alpha mask or border-background subtraction) in sRGB and converts to **CIELAB** (`[L*, a*, b*]`) to lock primary body, secondary accent, and trim/hardware hex + Lab values with $\Delta E_{00}$ tolerance thresholds.
     - **Geometry**: Computes canonical foreground bounding-box aspect ratios (`width / height`) per view and silhouette baseline masks.
  3. **Semantic Structural & Zone-Ownership Extraction (VLM or User Spec)**:
     - Identifies `structural_features[]` (caps, pumps, zippers, seams, buttons, ports, lens rings, logos with exact counts and locations), `zone_ownership` (`front_only`, `back_only`, `side_only` rules preventing cross-view bleed), and `prohibited_drifts[]`.
  4. **Canonical Asset Pack Synthesis**:
     - If user only supplies loose photos, builds a deterministic **Canonical Multi-View Reference Sheet** (labeled grid of `front | back | side | logo`) and a clean **Alpha Cutout** (`alpha_cutout.png`) for downstream CV IoU metrics and Stage L5 hybrid compositing.
     - Optionally synthesizes a missing standardized view via Yunwu multi-ref (`gemini-3.1-flash-image-preview`) and flags `is_canonical_generated: true` for verification.
  5. **Gate `G1_BIBLE_LOCK`**: Blocks pipeline if no `front` reference exists, if any referenced file is missing on disk, or if unresolved user/asset contradictions exist.

---

### Stage 2: Consistency-Aware Script-to-Shot Planner (`planner`)

- **Inputs**: User video script, `product_bible.json`, target aspect ratio/duration, empirical rules from `methodology.py` (populated from the 50-post corpus in Phase 2).
- **Outputs**: `shot_plan.json` (validated against `schemas/shot_plan.schema.json`).
- **Key Planning Rules**:
  1. **Atomic Shot Slicing**: Decompose scripts into short **3–6 second atomic shots** whenever product fidelity is critical (longer unbroken diffusion clips accumulate exponential geometry and typography drift).
  2. **Risk-Tier Classification & Strategy Selection**:

| Risk Tier | Typical Shot Types | Default Strategy | Default Provider / Model | Motion Budget |
| --- | --- | --- | --- | --- |
| **`L1_LOW`** | Hero packshot, logo close-up, tabletop studio reveal, lighting sweep | `static_packshot_motion` (if ultra-tiny micro-text) OR `first_last_frame_lock` | `local_composite` (`ffmpeg`/`hypit`) OR TokensFactory `minimax-H3-first-last` | `static` / `micro_push` (`<= 0.25`) |
| **`L2_MEDIUM`** | Slow orbit (<=45 deg), gentle single-hand hold, unboxing reveal, ingredient pour near product | `first_last_frame_lock` OR `multi_ref_r2v` | TokensFactory `minimax-H3-first-last` OR `minimax-H3-cinema` (960p) / BLTCY `veo3.1-components` | `slow_pan` / `controlled_orbit` (`<= 0.50`) |
| **`L3_HIGH`** | Handheld UGC demo, active two-hand operation, 180°/360° rotation, try-on/wearable | `multi_ref_r2v` (all views bound) with auto-escalation to `hybrid_composite` or shot split | TokensFactory `seedance2.5` / `seedance2.0-full` (fallback `wan3`) | `handheld_mild` (`<= 0.70`) |

  3. **Ordered Reference Binding**: Explicitly binds `ref_bindings[]` (`slot_index`, `asset_id`, `role_in_prompt`) so prompts reference exact slots (e.g. `"Image 1 is the exact front view of <Brand>; Image 2 is the logo close-up; Image 3 is the side profile..."`).
  4. **Invariant-Locked Prompt Compilation**: Automatically appends immutable clauses from `product_bible.json` (`exact text spelling`, `color/finish lock`, `zone isolation`, and strict negative constraints: `"no subtitles, no captions, no watermark, no extra logos, no deformed geometry"`). Text/subtitles/CTAs are ALWAYS deferred to Stage 7 local post-rendering.
  5. **Upfront Cost & Budget Estimation**: Computes projected keyframe + video + VLM audit cost in CNY against `budget_cap_cny` before any paid API executes.

---

### Stage 3: Pre-Video Keyframe Anchor Gate (`keyframe_gate`) — Zero-Waste Filter

- **Purpose**: Stop 80%+ of product-consistency failures at **¥0.20–0.30/image** before spending **¥1.30–16.50/video**.
- **Execution**:
  1. For shots where `keyframe_spec.required == true`, generates `start_keyframe` (and `end_keyframe` for `first_last_frame_lock`) via multi-ref image generation (default: Yunwu `gemini-3.1-flash-image-preview` with up to 14 refs from `product_bible.json`; fallback: TokensFactory `nano-banana-2.1` / `gpt-image-2` / `mock`).
  2. Immediately invokes the **Inspector in `keyframe` mode** (OCR + CIELAB $\Delta E_{00}$ + aspect ratio + side-by-side VLM diff vs canonical product refs).
  3. If keyframe fails (`score < min_keyframe_score` [default `99.0`] or any `critical` defect), mutates the keyframe prompt using exact defect diagnostics and retries up to `max_keyframe_attempts` (default `3`).
  4. Only a verified passing keyframe (or best-available with explicit warning if capped) is promoted into Stage 4 video generation.

---

### Stage 4: Multi-Provider Video Generation Engine (`providers`)

- **Pluggable Protocol Architecture** (`src/consistency_harness/providers/base.py`):
  - `ImageProvider`: `generate_keyframe(request) -> ImageResult`
  - `VideoProvider`: `generate_video(request) -> VideoResult` (supports submit + idempotent receipt + poll + download)
  - `VLMProvider`: `audit_visual(request) -> VLMAuditRaw`
  - `AssetHost`: `stage_file(local_path) -> StagedAsset(url, cleanup_token)` & `cleanup(cleanup_token)`
- **Adapters Included**:
  - `mock`: 100% deterministic, offline, ¥0 provider that renders real synthetic MP4/PNG test artifacts (using `Pillow` + `ffmpeg` with crisp rendered product geometry, hex color blocks, and legible brand text!) AND supports configurable defect injection (e.g., garbled text on `v1`, color shift on `v1`, aspect stretch on `v1`, temporal flicker on `v1`) that deterministically heals when the Controller applies the appropriate repair action! This guarantees true end-to-end verification of `ffmpeg`, OCR, $\Delta E_{00}$, SSIM, scoring, repair routing, and HTML reporting without spending money.
  - `tokensfactory`: Supports `minimax-H3-first-last`, `seedance2.5`, `seedance2.0-full`, `seedance2.0-933`, `minimax-H3-cinema`, `minimax-H3-fast`, `wan3`, `muse-video`, `wan2.2-motion`; image `nano-banana-2.1` / `gpt-image-2`; VLM `gemini-3.8-flash` / `gemini-4-hydrogen`. Enforces >=20s poll interval & idempotency receipt ledger.
  - `yunwu`: Multi-ref `gemini-3.1-flash-image-preview` (up to 14 refs, 1K/2K/4K) + `gemini-3.1-pro-preview` VLM.
  - `bltcy`: `veo3.1-fast`, `veo3.1-components`, `veo3.1-pro-4k`, `sora` (explicit `watermark=False`) paired with Cloudflare R2 `AssetHost` with MD5 caching and optional post-download cleanup.
  - `minimax_cli`: Wraps installed `/opt/homebrew/bin/mmx` (`MiniMax-Hailuo-2.3`, `image-01`, `speech-2.8-hd`, `music-2.6-free`).
  - `local_composite`: Deterministic `ffmpeg` / `hypit` renderer for `static_packshot_motion` (smooth Ken Burns / micro-zoom / clean drop shadow on verified 2K packshot) and `hybrid_composite` (alpha-masked canonical product / logo overlay composited cleanly over an AI-generated scene backdrop — guarantees 99.5%+ consistency on rigid packshots!).
- **Safety & Spend Controls**:
  - Paid API calls require explicit `allow_live_apis=True` (`--live` CLI flag); default mode is `--dry-run` or `--provider mock`.
  - Every paid call writes an atomic pre-submit receipt (`state="pending"`) to `iteration_state.json`, checks remaining `max_total_spend_cny`, and NEVER silently resubmits `state="submission_unknown"` tasks.

---

### Stage 5: Multi-Layer Video Consistency Inspector (`inspector`) — The 99% Audit Gate

The Inspector evaluates every keyframe and video candidate through four sequential layers, producing a schema-validated `audit_report.json`:

#### Layer A — Dense Adaptive Frame Extraction (`frame_sampler.py`)
- Uses `ffprobe` to verify technical spec (resolution, fps, duration, codec, stream integrity).
- Uses `ffmpeg` to extract:
  1. **Uniform dense frames** (default `2.0 fps`, configurable per shot).
  2. **Mandatory boundary frames**: exact first frame (`t=0.0s`), 25%, 50%, 75%, and exact final frame (`t=duration`).
  3. **Scene-change / high-motion peak frames** (`select='gt(scene,0.20)'`, capped to avoid explosion).
- Generates a numbered **Audit Contact Sheet** (`contact_sheet.jpg`) with timestamp watermarks in a separate header bar (never over the video pixels) for rapid human & VLM overview.

#### Layer B — Deterministic Pixel / CV / OCR Checks (`cv_checks.py`, `ocr_checks.py`) — ¥0 Cost
Runs on every sampled frame before calling paid VLMs:
1. **OCR Fidelity & Forbidden-Text Gate**:
   - Primary engine: macOS native Vision (`swift` calling `VNRecognizeTextRequest` `.accurate` with English + Simplified/Traditional Chinese), returning text strings, confidence, and normalized bounding boxes. Fallback: `tesseract 5.5.1`.
   - Checks every active `must_preserve_text[]` entry from `product_bible.json` (normalized Levenshtein similarity >= `min_ocr_similarity`, default `0.95` for brand names). Any corrupted/garbled brand spelling -> `LOGO_GARBLE` or `BRAND_TEXT_CORRUPTION` (`critical`, hard-fail).
   - Scans for `forbidden_text[]` (competitor names, watermarks like "Veo"/"Sora"/"AI") -> `FORBIDDEN_TEXT` (`critical`, hard-fail).
   - Detects unwanted AI-generated subtitles/captions (bottom/top text bands absent from `must_preserve_text[]`) -> `HALLUCINATED_OVERLAY_TEXT` (`critical`, hard-fail).
2. **Color Fidelity (CIELAB $\Delta E_{00}$)**:
   - Computes perceptual CIEDE2000 ($\Delta E_{00}$) color distance (implemented cleanly in pure `numpy`) between each tracked product region / dominant foreground cluster and the Product Bible `color_palette[]`.
   - Flags `COLOR_SHIFT` (`critical` if $\Delta E_{00} > \text{max\_delta\_e\_00}$, `major` if within warning band).
3. **Geometry & Silhouette Integrity**:
   - Measures foreground object bounding-box aspect ratio (`W/H`) and silhouette IoU / contour solidity against canonical `product_bible.json` bounds.
   - Flags `ASPECT_DISTORTION` / `SHAPE_MUTATION` if aspect error exceeds `aspect_tolerance_pct` (default `8%`) or silhouette IoU drops below `silhouette_iou_min` (default `0.90` for static/packshot, `0.82` for rotated views).
4. **Temporal Stability / Flicker Metric**:
   - Computes frame-to-frame luminance/structural similarity (SSIM in pure `numpy` or `ffmpeg ssim` filter) and normalized ROI pixel delta across consecutive sampled frames.
   - Flags sharp frame-to-frame discontinuities (`TEMPORAL_FLICKER`, `major` or `critical` on severe morphing spikes).

#### Layer C — Structured Side-by-Side VLM Audit (`vlm_auditor.py`)
- Skipped if a deterministic pre-check already proves unrecoverable technical corruption (saves VLM cost!), OR runs for full diagnostic root-cause analysis when enabled.
- Sends **Canonical Reference Sheet + individual close-up refs** side-by-side with **sampled video frames** (plus optional inline MP4 <= 20 MiB to `gemini-3.8-flash` / `gemini-4-hydrogen`) under a strict **Zero-Context Buyer-Eyes JSON Rubric**:
  - Forces explicit check of each `structural_features[]` item, `zone_ownership` rule, logo typography, material finish (matte vs glossy vs metallic), trim/hardware color, and scale relative to hands/scene.
  - Emits structured `Defect[]` records with `timestamp_sec`, `frame_index`, `bbox_norm`, `category`, `severity`, `expected`, `observed`, `root_cause_hypothesis`, and `recommended_repair_level`.

#### Layer D — 99% Scoring Formula & Hard-Fail Veto (`scorer.py`)

$$\text{raw\_weighted\_score} = 0.25 S_{\text{logo/text}} + 0.25 S_{\text{geometry}} + 0.20 S_{\text{color/material}} + 0.15 S_{\text{detail/zone}} + 0.15 S_{\text{temporal}}$$

- **Deterministic-First Cross-Check**: Deterministic failures (e.g., OCR mismatch on a clear frame, $\Delta E_{00}$ breach, forbidden text hit) CANNOT be overridden by an optimistic VLM score.
- **Hard-Fail Veto Cap**:
  - Any `critical` defect (e.g., `LOGO_GARBLE`, `BRAND_TEXT_CORRUPTION`, `FORBIDDEN_TEXT`, `HALLUCINATED_OVERLAY_TEXT`, `SHAPE_MUTATION`, `COLOR_SHIFT` [critical], `STRUCTURAL_HALLUCINATION`, `FRONT_BACK_INVERSION`, `ZONE_VIOLATION`) sets `hard_fail_triggered = true` and caps `composite_score = min(raw_weighted_score, 85.0)`.
  - Any `major` defect caps `composite_score = min(raw_weighted_score, 96.5)` so a shot with a visible major defect cannot slip past the 99% gate.
- **99% PASS Criterion**:
  ```python
  passed = (
      not hard_fail_triggered
      and defect_counts.critical == 0
      and defect_counts.major == 0
      and composite_score >= target_score  # default 99.0
  )
  ```

---

### Stage 6: Closed-Loop Self-Iteration Controller (`controller`)

Executes an autonomous, budget-bounded feedback loop per shot (`v1 -> v2 -> ... -> vK`):

#### 6.1 Defect-to-Repair Playbook Mapping (`repair_playbook.py`)

| Observed Defect Category / Pattern | Root-Cause Pattern | Escalation Path (`L1` -> `L5`) |
| --- | --- | --- |
| `HALLUCINATED_OVERLAY_TEXT`, `FORBIDDEN_TEXT` | Weak negative constraints or provider watermark flag | `L1_PROMPT_PATCH` (explicit negative text/watermark lock + verify `watermark=False`) -> `L4_PROVIDER_STRATEGY_SWITCH` |
| `COLOR_SHIFT`, `MATERIAL_DRIFT` | Scene lighting overpowering product albedo or keyframe tint | `L1_PROMPT_PATCH` (neutral studio light + exact hex/finish lock) -> `L2_KEYFRAME_REANCHOR` (re-gen keyframe w/ tighter color ref) -> `L5_HYBRID_COMPOSITE_OR_SPLIT` |
| `LOGO_GARBLE`, `BRAND_TEXT_CORRUPTION` | Small logo resolution in frame, motion blur, or diffusion text hallucination | `L2_KEYFRAME_REANCHOR` (larger product coverage + logo closeup ref) -> `L3_TEMPORAL_ANCHOR_TIGHTEN` (`first_last_frame_lock` + `micro_push`) -> `L4_PROVIDER_STRATEGY_SWITCH` (`minimax-H3-cinema` 960p / `seedance2.5`) -> `L5_HYBRID_COMPOSITE_OR_SPLIT` (`static_packshot_motion` or deterministic alpha/logo composite!) |
| `SHAPE_MUTATION`, `ASPECT_DISTORTION`, `TEMPORAL_FLICKER` | Excess camera motion amplitude or long clip drift | `L3_TEMPORAL_ANCHOR_TIGHTEN` (add verified end-frame sandwich, cut motion amplitude by 50%, trim shot duration) -> `L4_PROVIDER_STRATEGY_SWITCH` (`minimax-H3-first-last` or `seedance2.5`) -> `L5_HYBRID_COMPOSITE_OR_SPLIT` |
| `STRUCTURAL_HALLUCINATION`, `MISSING_COMPONENT`, `TRIM_HARDWARE_MISMATCH` | Model lacks multi-angle structural conditioning | `L2_KEYFRAME_REANCHOR` (multi-ref 2K keyframe) -> `L4_PROVIDER_STRATEGY_SWITCH` (`multi_ref_r2v` binding front+back+detail refs) -> `L5_HYBRID_COMPOSITE_OR_SPLIT` |
| `FRONT_BACK_INVERSION`, `ZONE_VIOLATION` | Unconstrained rotation or missing back-view anchor | `L1_PROMPT_PATCH` (explicit zone lock + forbid 180° flip) -> `L3_TEMPORAL_ANCHOR_TIGHTEN` (lock camera angle <= 30°) -> `L5_HYBRID_COMPOSITE_OR_SPLIT` (split into separate front shot + back shot!) |

#### 6.2 Anti-Regression & Monotonic/Pareto Candidate Selection (`loop.py`)
- Every candidate is ranked lexicographically by:
  ```python
  rank_key = (
      1 if passed else 0,
      -critical_count,
      -major_count,
      round(composite_score, 3),
      -minor_count,
  )
  ```
- **Monotonic Best-Candidate Retention**: `best_candidate_id` only updates when `candidate.rank_key > best.rank_key`.
- **Anti-Regression Rollback**: If attempt `v_k` scores strictly worse than `best_candidate`, `v_k` is flagged `is_regression: true`, the next repair branches from `best_candidate`'s configuration (not the regressed attempt), and the repair level **strictly escalates** so the loop never thrashes repeating the same failed fix.
- **Stop Conditions**:
  1. `PASS`: `composite_score >= target_score` (default `99.0`), `critical == 0`, `major == 0`.
  2. `ESCALATED`: `current_attempt >= max_iterations_per_shot` (default `5`) OR remaining budget insufficient for next repair -> retains `best_candidate_id` and writes a structured `escalation_report` with worst-frame visual crops and concrete studio/human fix recommendations.

---

### Stage 7: Final Assembly, Visual Audit Report, CLI & Local Web UI

1. **Final Assembly (`assembly/composer.py`)**:
   - Normalizes all winning shot clips to unified target resolution, fps, pixel format (`yuv420p`), and color metadata via `ffmpeg`.
   - Concatenates clips in `sequence_index` order, optionally mixes post-generated TTS (`mmx` / `gemini-3.8-flash-tts`) and BGM (`mmx music-2.6-free`), and renders clean subtitles/CTAs locally via `hypit` or `ffmpeg drawtext` so AI video models NEVER corrupt copy.
   - Runs a final lightweight cross-shot continuity & technical check on the assembled MP4.
2. **Visual Audit Report (`reporting/html_report.py`)**:
   - Self-contained HTML report (`audit_report.html`) alongside `audit_report.json` & `iteration_state.json`:
     - Executive 99% consistency dashboard (pass/fail badge, per-dimension gauges, total spend, iteration count).
     - Interactive per-shot iteration history (`v1 -> v2 -> v3` score trajectory, strategy/model badges, prompt diffs, repair rationale).
     - Frame-by-frame side-by-side comparison strip (Canonical Product Reference vs Extracted Video Frame) with SVG defect bounding-box overlays, CIELAB $\Delta E_{00}$ color comparison chips, and OCR expected-vs-actual diffs.
3. **CLI (`cli.py`)**:
   - Entrypoint `consistency-harness` (and `python -m consistency_harness`):
     - `doctor` — verify local tools (`ffmpeg`, `ffprobe`, `swift` Vision, `tesseract`, `hypit`, `mmx`) and configured env var names (never printing keys).
     - `init-bible --assets <dir> --product-name <name> --brand <brand> --out <run_dir>`
     - `plan --bible <bible.json> --script <script.txt> --out <shot_plan.json>`
     - `run --assets <dir> --script <script.txt> --provider mock|auto|tokensfactory|... [--live] [--dry-run] [--target-score 99.0] [--max-iterations 5] [--max-spend-cny 30]`
     - `inspect --bible <bible.json> --video <clip.mp4> --out <audit.json>`
     - `iterate --run-dir <dir> --shot <shot_id> [--force-level L3_TEMPORAL_ANCHOR_TIGHTEN]`
     - `report --run-dir <dir>`
     - `ui --host 127.0.0.1 --port 8765`
4. **Interactive Local Web UI (`web/app.py` + `web/static/`)**:
   - FastAPI server with clean zero-build vanilla HTML/CSS/JS frontend:
     - **Project Setup View**: Drag-and-drop product images with role tags, define brand text/color constraints, paste script, choose Mock vs Live + budget cap.
     - **Live Execution Monitor**: Displays 7-stage DAG status, per-shot iteration progress, and cost meter.
     - **Visual Diff & Audit Inspector**: Side-by-side canonical ref vs sampled video frames, toggleable defect bounding boxes, OCR/color metrics, and iteration-to-iteration comparison slider.
     - **Surgical Re-Iterate Controls**: Click any shot -> inspect its defects -> override prompt/strategy/model or trigger one-click auto self-iteration -> live-update the assembled video & report.

---

## 4. Empirical Methodology Integration Hook (Phase 2 -> Code)

Once Phase 2 synthesizes the 50-post empirical corpus into `research/corpus_50.json` and `docs/methodology.md`, structured rules will be exported to `docs/methodology_rules.json` and loaded by `src/consistency_harness/methodology.py`. Each rule carries:
- `rule_id` (e.g., `METH-01`), `phase` (`bible`|`planner`|`keyframe`|`video`|`inspector`|`repair`), `trigger_condition`, `prescription`, and `evidence_post_ids[]` (linking directly to verified X/Douyin/Xiaohongshu posts).
- Every `shot_plan.json` records `methodology_refs[]` so users can trace *why* a shot chose `first_last_frame_lock`, why motion was capped, or why a specific repair fired.

---

## 5. Exact Python Package Layout & Parallel Builder Boundaries

To allow **up to 5 builders to work concurrently with zero file collisions**, module boundaries and ownership are strictly partitioned:

```text
pyproject.toml
schemas/                                   # [Owned by architect — READ-ONLY for builders]
  product_bible.schema.json
  shot_plan.schema.json
  audit_report.schema.json
  iteration_state.schema.json
src/consistency_harness/
  __init__.py                              # [Builder A]
  models.py                                # [Builder A] Pydantic v2 models 1:1 with schemas/*.schema.json
  config.py                                # [Builder A] Env/provider config, budget guards, path helpers
  schema_utils.py                          # [Builder A] Draft 2020-12 JSON Schema validation helpers
  methodology.py                           # [Builder A] Methodology rule loader & query API
  bible/                                   # [Builder A]
    __init__.py
    extractor.py                           # Deterministic OCR/Lab/geometry + optional VLM extraction
    reference_pack.py                      # Canonical multi-view sheet + alpha cutout + SHA-256 manifest
  planner/                                 # [Builder A]
    __init__.py
    script_parser.py                       # Script -> atomic beats
    shot_planner.py                        # Risk tier L1/L2/L3, strategy router, ref binder, prompt compiler
  providers/                               # [Builder B]
    __init__.py
    base.py                                # Protocols (ImageProvider, VideoProvider, VLMProvider, AssetHost) + ReceiptLedger
    mock.py                                # Deterministic offline synthetic PNG/MP4 generator + defect simulator
    tokensfactory.py                       # TokensFactory video/image/VLM/TTS client
    yunwu.py                               # Yunwu multi-ref image (<=14 refs) + Gemini Pro VLM client
    bltcy.py                               # BLTCY Veo/Sora + Cloudflare R2 AssetHost client
    minimax_cli.py                         # mmx CLI adapter
    local_composite.py                     # FFmpeg/Hypit packshot motion & L5 hybrid alpha composite
    registry.py                            # Provider factory & health/doctor checks
  inspector/                               # [Builder C]
    __init__.py
    frame_sampler.py                       # FFmpeg adaptive frame sampling + contact sheet builder
    cv_checks.py                           # Pure numpy/PIL CIEDE2000 Delta-E, aspect/silhouette IoU, SSIM flicker, ffprobe
    ocr_checks.py                          # macOS Swift Vision OCR primary + Tesseract fallback + text matcher
    vlm_auditor.py                         # Side-by-side VLM rubric prompt + structured Defect[] parser
    scorer.py                              # Weighted composite scorer + Hard-Fail veto engine -> AuditReport
  controller/                              # [Builder D]
    __init__.py
    keyframe_gate.py                       # Stage 3 pre-video keyframe gen & audit loop
    repair_playbook.py                     # Defect[] -> L1..L5 RepairAction mapper & prompt/config patcher
    loop.py                                # Per-shot closed-loop self-iteration engine + Pareto best selector
    pipeline.py                            # End-to-end 7-stage DAG orchestrator
  assembly/                                # [Builder D]
    __init__.py
    composer.py                            # FFmpeg normalization, concat, audio mix, post-gen overlay hooks
  reporting/                               # [Builder E]
    __init__.py
    html_report.py                         # Self-contained visual HTML audit & diff report generator
  cli.py                                   # [Builder E] Click CLI (`consistency-harness`)
  web/                                     # [Builder E]
    __init__.py
    app.py                                 # FastAPI local web server + REST/SSE endpoints
    static/
      index.html                           # Single-page visual Harness studio UI
      app.js
      styles.css
tests/
  conftest.py                              # [Builder A] Shared sample product image & script fixtures
  test_schemas_and_planning.py             # [Builder A]
  test_providers.py                        # [Builder B]
  test_inspector.py                        # [Builder C]
  test_controller_e2e.py                   # [Builder D]
  test_reporting_cli_web.py                # [Builder E]
```

### Interface Contract Rule Between Parallel Builders
- **Foundation-First Handshake**: All builders code strictly against the 4 JSON Schemas (`schemas/*.schema.json`) and the typed contracts in `models.py` and `providers/base.py`.
- **Zero Cross-Directory Edits**: Each builder writes ONLY inside its assigned package directories and test file.
- **Deterministic Offline Verification Gate**: Every module MUST pass full `pytest` verification using `provider="mock"` with **real** `ffmpeg` frame extraction, **real** `PIL`/`numpy` CIEDE2000 & SSIM math, **real** macOS Vision / Tesseract OCR, and **real** JSON Schema validation — zero network calls or API spend required to verify 100% of the loop!
