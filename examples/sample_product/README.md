# Sample Product Fixture (`FLOWFIELD LUMIERE`)

This directory contains a lightweight, zero-copyright synthetic product fixture so **any agent or teammate** can validate the full 7-stage Product Consistency Video Harness in under 30 seconds at **¥0 cost**, and then test dry-run planning or authorized live generation on the team's base stack (**Hypit + 沧元算力 + AutoDL**).

## Included Assets (`assets/`)

| File | View Role | Purpose in Product Bible |
| --- | --- | --- |
| `assets/front.png` | `front` | Emerald bottle (`#1B4D3E`), gold cap (`#D4AF37`), ivory label (`FLOWFIELD`, `LUMIERE`, `50ml`) |
| `assets/back.png` | `back` | Back-only label (`INGREDIENTS`, `AQUA GLYCERIN`, `BATCH 2026`) + vertical barcode (tests zone isolation) |
| `assets/side_left.png` | `side_left` | Narrower side silhouette with zero front label bleed |
| `assets/logo_closeup.png` | `logo_closeup` | High-contrast macro reference for `FLOWFIELD` / `LUMIERE` OCR lock |

All 4 PNGs are generated deterministically from the exact synthetic design in `tests/conftest.py` (`render_synthetic_product_assets`).

---

## 1. Fast ¥0 Offline Mock Smoke Test (Recommended First Run)

Injects real defects (`logo_garble`, `color_shift`, `aspect_stretch`) on `v1`, runs real `ffmpeg` frame sampling + local OCR + CIEDE2000 ΔE00 + silhouette geometry + SSIM inspection, triggers automatic self-iteration, and outputs a verified `>=99.0%` assembled video + interactive HTML report:

```bash
.venv/bin/consistency-harness run \
  --assets examples/sample_product/assets \
  --script examples/sample_product/script.md \
  --product-name "LUMIERE" \
  --brand "FLOWFIELD" \
  --must-text "FLOWFIELD" \
  --must-text "LUMIERE" \
  --provider mock \
  --defect-scenario shot_01=logo_garble \
  --defect-scenario shot_02=color_shift \
  --defect-scenario shot_03=aspect_stretch \
  --target-score 99.0 \
  --max-iterations 5 \
  --out runs/sample_mock_smoke
```

Inspect outputs:
- `runs/sample_mock_smoke/audit_report.html` (visual diff & score trajectory)
- `runs/sample_mock_smoke/final/assembled.mp4`
- `runs/sample_mock_smoke/final/audit_report.json`

Or run via the bootstrap wrapper:
```bash
./scripts/bootstrap.sh --smoke
```

---

## 2. ¥0 Live Dry-Run (Planning + Cost Estimate Only)

Compiles `product_bible.json` and `shot_plan.json` against `config/base_stack.yaml` **without spending any money or submitting any AutoDL/Cangyuan job**:

```bash
.venv/bin/consistency-harness run \
  --assets examples/sample_product/assets \
  --script examples/sample_product/script.md \
  --product-name "LUMIERE" \
  --brand "FLOWFIELD" \
  --must-text "FLOWFIELD" \
  --must-text "LUMIERE" \
  --provider auto \
  --dry-run \
  --max-spend-cny 20.0 \
  --out runs/sample_live_dryrun
```

---

## 3. Authorized Live Run (Base Stack: Hypit + 沧元算力 + AutoDL)

> **STRICT COST & BASE-STACK GUARD**:
> 1. Run `.venv/bin/consistency-harness doctor` first and verify credentials exist in `~/.config/cangyuan/` and `~/.config/autodl/`.
> 2. Review `runs/sample_live_dryrun/shot_plan.json` cost estimate and obtain explicit user approval before passing `--live`.
> 3. Default video workflow uses AutoDL `minimax_h3_zm_u24` (`config/base_stack.yaml`). Only switch to `"高速版"` (`minimax_h3_zm_u08`) when the user explicitly requests `"高速版"`.
> 4. **HypiHub is strictly forbidden** (`HARNESS_FORBID_HYPIHUB=true`); Hypit is used exclusively for local orchestration, post-gen subtitles, and final export.

```bash
# Default quality profile (AutoDL minimax_h3_zm_u24 + Cangyuan GPT Image 2.6 + Hypit local assembly)
.venv/bin/consistency-harness run \
  --assets examples/sample_product/assets \
  --script examples/sample_product/script.md \
  --product-name "LUMIERE" \
  --brand "FLOWFIELD" \
  --must-text "FLOWFIELD" \
  --must-text "LUMIERE" \
  --provider auto \
  --live \
  --target-score 99.0 \
  --max-iterations 5 \
  --max-spend-cny 20.0 \
  --out runs/sample_live_run
```

To use the fast AutoDL profile (`minimax_h3_zm_u08`, only when user explicitly asks for `"高速版"`), set `AUTODL_VIDEO_PROFILE=fast` (or the corresponding CLI flag documented in `consistency-harness run --help` & `config/base_stack.yaml`).
