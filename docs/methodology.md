# Product consistency rules

The source archives are excluded. Use [the current review workflow](reviewed_masters.md) for implementation details.

## METH-01 · Single-Source Immutable Product Bible & Gate G1

Lock a 7-section Product Bible (overview, 5-8 canonical views, logo/texture close-ups, HEX/CIELAB palette, foreground aspect ratios, structural feature counts, front/back zone ownership, SHA-256 digests, and explicit DO NOT CHANGE locks) and block execution at Gate G1 if hero views or invariants are missing.

## METH-02 · Atomic 3-6s Shot Slicing & Exponential Drift Cutoff

Diffusion stability decays linearly up to ~10s and collapses exponentially over 10-30s. Slice scripts into independent 3-6 second single-action atomic shots (or exact integer-second slices when cloning 45s+ templates) so cuts occur before cumulative morphing or typography drift manifests.

## METH-03 · Risk-Tiered Strategy & Multi-Model Specialist Routing

Never rely on a single video model for every shot. Route L1 hero/packshots to static_packshot_motion or first_last_frame_lock, L2 controlled reveals/orbits/hand-holds to first_last_frame_lock or 960p multi_ref_r2v, and L3 active UGC/rotations to specialist multi_ref_r2v (Seedance 2.5 / Kling / Wan 3) with L5 hybrid/split fallback.

## METH-04 · Strict Slot Role Decoupling, Provider-Aware Binding & Anti-Overload

Assign each reference one non-overlapping duty (@Image1 hero product, @Image2 logo/angle, @Image3+ texture/scene, @Video1 motion); avoid 6+ redundant refs that trigger attention collapse; never feed a stitched 3-view collage to Kling Elements (split into single-subject 3:4 files); re-inject canonical refs on every cut.

## METH-05 · Post-Generation Text Isolation, Verbatim Label Lock & Anti-Pollution Prompts

Strictly forbid AI video models from rendering subtitles, badges, prices, or watermarks (defer all copy to Stage 7 FFmpeg/Hypit). Open with ALREADY FULLY FORMED, spell every packaging word verbatim alongside visual refs, include 4-6 visually checkable invariants plus per-shot risk-targeted negative footers, and strip bloated 8K cliché pollution.

## METH-06 · Pre-Video Zero-Waste Keyframe Anchor Gate

Synthesize 2K multi-ref start (and end) keyframes first and audit them to >=99% consistency (logo OCR, brand hex, silhouette, structural parts) before animating. Catching defects at ~0.25 CNY/image eliminates 80%+ of wasted video spend; if Frame 1 fails realism or SKU fidelity, no video model can rescue it.

## METH-07 · Micro-Text & Rigid Packshot Motion Budget

Packaging text fidelity drops from ~100% in static frames to <=90% under video motion. Lock micro-text and hero logo shots to static_packshot_motion, fixed tripod, slow dolly push, or <=15 deg orbit with motion_amplitude <=0.25, product coverage >=35%, and a ~1s static packshot tail; keep motion off text zones or cut <=1-2s.

## METH-08 · Deterministic-First Audit with Zero-Tolerance Hard-Fail Vetoes

Decouple photorealism from SKU accuracy. Run zero-cost dense ffmpeg frame extraction (0.25-0.5s intervals + contact sheet), independent character-by-character OCR (never trust prompt self-checks), CIEDE2000 Delta-E, silhouette/bbox IoU, and adjacent SSIM before side-by-side VLM audit; hard-fail any critical logo, color, shape, or part defect.

## METH-09 · 5-Level Defect-to-Repair Escalation Ladder & Blind-Reroll Stop-Loss

Halt blind rerolling after 2 failed attempts on identical settings. Escalate defects strictly up 5 levels: L1 single-variable prompt/negative patch -> L2 keyframe/ref clean-up & re-anchor -> L3 end-frame sandwich & 50% motion cut -> L4 cross-provider specialist switch -> L5 deterministic hybrid alpha composite or front/back shot split.

## METH-10 · Monotonic Pareto Best-Candidate Retention & Single-Variable Delta Debugging

Mutate only one control variable per iteration so root causes remain attributable. Archive every version (v1..vK) immutably, rank lexicographically by (passed, -critical, -major, composite_score, -minor), branch repairs strictly from the Pareto-best candidate, escalate on regression, and regenerate only the failing shot.

## METH-11 · Six Hard Input Asset Specs & Clean RGBA/White-BG Isolation

Enforce 6 pre-ingest quality gates: (1) pure white/solid/transparent RGBA background to prevent lighting and color bleed, (2) product area >=60% of frame to avoid pixel-area attention collapse, (3) even lighting with zero blown specular highlights, (4) crisp edge contours on glass/metal, (5) resolution >=1000px, and (6) zero detail-page UI or watermarks.

## METH-12 · Physical Scale-Anchor & Multi-State Asset Coverage Rule

Include at least one scale-anchored reference photo (SKU held in hand or beside a familiar household object) to eliminate size drift and platform mismatch flags, plus explicit opened/interior/worn state photos. If a script demands an angle or physical state absent from the Bible, adapt the script instead of inviting hallucination.

## METH-13 · Two-Stage Multi-View Mediation & Disable Direct Reference Pixel Injection

When deriving 4-view/9-view turnaround cards from a front photo, disable direct reference pixel injection so front labels never bleed onto rear/side views (double front label). Treat AI-generated multi-view cards strictly as an intermediate storyboard scaffold and drop them before final video generation, feeding real photos + verified scene keyframes instead.

## METH-14 · Ref-Wins Conflict Check, Spoken Demo Ref2VA Split & +-2s Motion Video Window

Verify prompt text never contradicts uploaded reference images (references silently override conflicting text in Seedance 2.0). Route spoken product demos >3s to Ref2VA with verbatim [Dialogue] transcripts instead of closed-lip I2V (prevents mouth-lock and audio speedup), and keep reference motion video duration within +-2s of target clip length.

## METH-15 · Star-Topology Canonical Re-Anchoring & Turn 3-4 Context Reset

Sequential image-to-image chains collapse by frames 5-6 and conversational edits drift after 3-4 turns. Anchor every shot keyframe directly back to the original Product Bible (star topology), perform single-purpose edits with a clean Context Reset, and pair [Good-Lighting Reject Frame + Canonical White-BG SKU] when fixing placement without losing lighting.

## METH-16 · Cutout-Cover-Blend Relighting & Regional Red-Mask Effect Anchoring

Lock spatial scale and silhouette 100% by placing the real RGBA product cutout on a white-masked target canvas and prompting physical relighting, fringe removal, and contact shadows; use surround-only red masks for splash/emulsion effects so transparent bottles remain unobstructed, plus 2nd-pass img2img to remove plastic CGI sheen.

## METH-17 · Optical >=50mm Framing, Spatial Dispatch Map & 2x2 4K Tile Resolution Budget

Lock >=50mm focal length and a top-down spatial dispatch map (fixed light vector + A/B/C/D anchors) to eliminate wide-angle barrel distortion and lighting flip across cuts. When rendering 4K storyboard grids, prefer 2x2 (2K per tile, reserving one tile for macro texture) over 3x3 whenever fine print or fabric fidelity is critical.

## METH-18 · First-Last Frame Proximity Law & Provider-Specific FLF Discipline

Start and end keyframes must share identical dimensions, aligned lighting direction, low visual delta, and short 1-3s transition windows; large deltas cause 90% static freeze + snap-cut or mid-clip mush. Respect provider quirks: MiniMax H3 / Seedance / Kling excel with tight start+end sandwiches, whereas Veo 3.1 FLF mode is more stable with start-frame only.

## METH-19 · RGB-Free Grayscale Depth Motion Transfer & Causal 5-Step Contact Physics

Strip RGB appearance bleed by converting reference motion videos into grayscale depth videos before motion transfer. Decompose every hand-product contact action into explicit causal steps (grasp -> lift -> carry -> surface contact -> release) backed by a dedicated hand reference to prevent clipping, teleporting, or product duplication.

## METH-20 · Draft-Low / Render-High Tiered Compute & Pin-Frame Continuity

Run exploration and early consistency iterations at 360p/480p or Flash tiers (e.g. 480p draft / Seedance 2.5 Flash / Kling 4.5 Draft) and upscale or final-render to 1080p only after consistency gates pass. For multi-segment continuations, enforce pin-frame or trailing-frame motion+audio context anchoring to prevent cross-segment drift.

## METH-21 · Zoomed ROI Micro-Detail, Functional Port, Target-Box IoU & Warmup-Trim Audit

Zoom into product ROIs to verify structural part counts (beads, grooves, nozzles, dispensers) and automated Target-Box IoU / size deviation. At Stage 7 assembly, detect and trim stiff 0.2-0.5s AI warmup freeze frames, verify zero black frames, and cross-check audio/transcript alignment.

## METH-22 · Rear-Orbit Loop-Closure & Look-Away-Return Stress Audit

Front-only frames can fake fidelity. Explicitly run Loop-Closure checks (comparing start-front vs post-orbit-front silhouette/logo) and Look-Away-Return checks (comparing product appearance before leaving frame vs upon re-entry, or Appearance #1 vs Appearance #2 across non-adjacent cuts).

## METH-23 · Surgical Local ROI 2K Repair with Mandatory Color & Seam Matching

Do not blind-reroll the entire frame. Crop the failing product ROI plus a buffer margin, repair at full 2K using multi-angle detail refs (Seedream / Nano Banana / Smart Object Arch Warp), and apply mandatory color-matching plus soft-edge seam blending before compositing back onto the lossless canvas.

## METH-24 · L5 Zero-Touch Deterministic Compositing, 3D Proxy & Decoupled Actor Escape Hatches

Bypass generative redraw of the SKU entirely: (1) generate pure AI backdrop/lighting motion and composite the untouched RGBA product cutout + contact shadow via local_composite (FFmpeg/Hypit), (2) use Blender 3D whitebox/Cycles or real 1-cam footage for hero product frames mixed with AI hooks, (3) run 1fps frame-swap + Omni rebuild, or (4) decouple spokesperson swaps from locked product clips.
