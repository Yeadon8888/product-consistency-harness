#!/usr/bin/env bash
# ==============================================================================
# Product Consistency Video Harness — Turnkey Agent & Developer Bootstrap
# Idempotent macOS/Linux setup for the 99% Product Consistency Harness
# Base Stack: Hypit (local orchestration ONLY, NO HypiHub) + 沧元算力 + AutoDL
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

RUN_SMOKE=0
CHECK_ONLY=0
FORCE_REINSTALL=0

usage() {
  cat <<'EOF'
Usage: ./scripts/bootstrap.sh [OPTIONS]

Options:
  --smoke        Run a fast ¥0 offline mock E2E smoke test against examples/sample_product/
  --check-only   Verify host tools & run doctor without creating/updating .venv
  --reinstall    Force editable reinstall of consistency-harness inside .venv
  -h, --help     Show this help message

Examples:
  ./scripts/bootstrap.sh
  ./scripts/bootstrap.sh --smoke
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke)
      RUN_SMOKE=1
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --reinstall)
      FORCE_REINSTALL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[bootstrap] ERROR: Unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

log() {
  printf '[bootstrap] %s\n' "$*"
}

warn() {
  printf '[bootstrap] WARN: %s\n' "$*" >&2
}

fail() {
  printf '[bootstrap] ERROR: %s\n' "$*" >&2
  exit 1
}

log "Repository root: ${REPO_ROOT}"

# ------------------------------------------------------------------------------
# 1. Check Python >= 3.11 and/or uv
# ------------------------------------------------------------------------------
HAS_UV=0
if command -v uv >/dev/null 2>&1; then
  HAS_UV=1
  log "Found uv: $(uv --version)"
fi

PYTHON_BIN=""
for candidate in python3.13 python3.12 python3.11 python3; do
  if command -v "${candidate}" >/dev/null 2>&1; then
    if "${candidate}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      PYTHON_BIN="$(command -v "${candidate}")"
      break
    fi
  fi
done

if [[ -n "${PYTHON_BIN}" ]]; then
  log "Found Python >= 3.11: $("${PYTHON_BIN}" --version) (${PYTHON_BIN})"
elif [[ "${HAS_UV}" -eq 1 ]]; then
  log "No system python3 >= 3.11 found; will let uv provision Python 3.11+ for .venv"
else
  fail "Python >= 3.11 (or uv) is required. Install Python 3.11+ or uv (https://docs.astral.sh/uv/)."
fi

# ------------------------------------------------------------------------------
# 2. Check Media & Orchestration Binaries (ffmpeg, ffprobe, hypit)
# ------------------------------------------------------------------------------
MISSING_REQUIRED=0

if command -v ffmpeg >/dev/null 2>&1; then
  log "Found ffmpeg: $(ffmpeg -version | head -n 1)"
else
  warn "ffmpeg not found on PATH. Install via 'brew install ffmpeg' (macOS) or 'sudo apt install ffmpeg' (Linux)."
  MISSING_REQUIRED=1
fi

if command -v ffprobe >/dev/null 2>&1; then
  log "Found ffprobe: $(ffprobe -version | head -n 1)"
else
  warn "ffprobe not found on PATH (normally installed alongside ffmpeg)."
  MISSING_REQUIRED=1
fi

if command -v hypit >/dev/null 2>&1; then
  log "Found hypit: $(hypit --version 2>/dev/null || echo 'installed') (local orchestration ONLY; HypiHub FORBIDDEN)"
else
  warn "hypit CLI not found on PATH."
  warn "  Install Hypit Agent Skill:  npx skills add hypit-ai/hypit -g"
  warn "  Note: Use Hypit strictly for local orchestration/subtitles/export. NEVER enable HypiHub!"
fi

if [[ "${MISSING_REQUIRED}" -ne 0 ]]; then
  fail "Missing required media tools (ffmpeg / ffprobe). Install them and re-run ./scripts/bootstrap.sh."
fi

# ------------------------------------------------------------------------------
# 3. Create / Sync .venv and Editable-Install consistency-harness
# ------------------------------------------------------------------------------
VENV_DIR="${REPO_ROOT}/.venv"
VENV_PYTHON="${VENV_DIR}/bin/python"
HARNESS_BIN="${VENV_DIR}/bin/consistency-harness"

if [[ "${CHECK_ONLY}" -eq 0 ]]; then
  if [[ ! -x "${VENV_PYTHON}" ]]; then
    log "Creating virtual environment at ${VENV_DIR}..."
    if [[ "${HAS_UV}" -eq 1 ]]; then
      if [[ -n "${PYTHON_BIN}" ]]; then
        uv venv "${VENV_DIR}" --python "${PYTHON_BIN}"
      else
        uv venv "${VENV_DIR}" --python 3.11
      fi
    else
      "${PYTHON_BIN}" -m venv "${VENV_DIR}"
    fi
  else
    log "Reusing existing virtual environment: ${VENV_DIR}"
  fi

  NEED_INSTALL=0
  if [[ "${FORCE_REINSTALL}" -eq 1 ]]; then
    NEED_INSTALL=1
  elif [[ ! -x "${HARNESS_BIN}" ]]; then
    NEED_INSTALL=1
  elif ! "${VENV_PYTHON}" -c "import consistency_harness, pydantic, PIL, numpy, httpx, click, fastapi, yaml" 2>/dev/null; then
    # Check core imports (yaml optional until pyyaml added by pyproject)
    if ! "${VENV_PYTHON}" -c "import consistency_harness, pydantic, PIL, numpy, httpx, click, fastapi" 2>/dev/null; then
      NEED_INSTALL=1
    fi
  fi

  if [[ "${NEED_INSTALL}" -eq 1 ]]; then
    log "Installing consistency-harness in editable mode into ${VENV_DIR}..."
    if [[ "${HAS_UV}" -eq 1 ]]; then
      uv pip install --python "${VENV_PYTHON}" -e "${REPO_ROOT}"
    else
      "${VENV_PYTHON}" -m pip install --upgrade pip
      "${VENV_PYTHON}" -m pip install -e "${REPO_ROOT}"
    fi
  else
    log "consistency-harness already installed in ${VENV_DIR} (pass --reinstall to refresh)."
  fi
fi

if [[ ! -x "${HARNESS_BIN}" ]]; then
  fail "${HARNESS_BIN} not found. Run ./scripts/bootstrap.sh without --check-only."
fi

# ------------------------------------------------------------------------------
# 4. Run Secret-Free Offline Doctor Check
# ------------------------------------------------------------------------------
log "Running secret-free offline doctor check..."
"${HARNESS_BIN}" doctor

# Check local credential files (existence ONLY — NEVER print contents!)
log "Checking private base-stack credential files (paths only; values are never read or echoed):"
for cred_path in \
  "${HOME}/.config/cangyuan/credentials.env" \
  "${HOME}/.config/cangyuan/image_keys.env" \
  "${HOME}/.config/autodl/credentials.env"; do
  if [[ -f "${cred_path}" ]]; then
    log "  [PRESENT] ${cred_path}"
  else
    log "  [MISSING] ${cred_path} (only needed for --live runs; see skills/product-consistency-harness/references/base_stack_setup.md)"
  fi
done

if [[ -f "${REPO_ROOT}/config/base_stack.yaml" ]]; then
  log "Base-stack config detected: config/base_stack.yaml (Single Source of Truth)"
fi

# ------------------------------------------------------------------------------
# 5. Optional Fast ¥0 Mock Smoke Test (--smoke)
# ------------------------------------------------------------------------------
if [[ "${RUN_SMOKE}" -eq 1 ]]; then
  SMOKE_OUT="${REPO_ROOT}/runs/bootstrap_smoke"
  SAMPLE_ASSETS="${REPO_ROOT}/examples/sample_product/assets"
  SAMPLE_SCRIPT="${REPO_ROOT}/examples/sample_product/script.md"

  [[ -d "${SAMPLE_ASSETS}" ]] || fail "Missing sample assets at ${SAMPLE_ASSETS}"
  [[ -f "${SAMPLE_SCRIPT}" ]] || fail "Missing sample script at ${SAMPLE_SCRIPT}"

  rm -rf "${SMOKE_OUT}"
  log "Running ¥0 offline mock E2E smoke test -> ${SMOKE_OUT}..."
  "${HARNESS_BIN}" run \
    --assets "${SAMPLE_ASSETS}" \
    --script "${SAMPLE_SCRIPT}" \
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
    --out "${SMOKE_OUT}"

  [[ -f "${SMOKE_OUT}/audit_report.html" ]] || fail "Smoke test did not produce audit_report.html"
  [[ -f "${SMOKE_OUT}/final/assembled.mp4" ]] || fail "Smoke test did not produce final/assembled.mp4"
  [[ -f "${SMOKE_OUT}/final/audit_report.json" ]] || fail "Smoke test did not produce final/audit_report.json"

  "${VENV_PYTHON}" - "${SMOKE_OUT}/final/audit_report.json" <<'PYEOF'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
passed = bool(report.get("passed"))
score = float(report.get("composite_score", 0.0))
critical = int(report.get("defect_counts", {}).get("critical", -1))
major = int(report.get("defect_counts", {}).get("major", -1))
print(f"[bootstrap] Smoke audit verdict: passed={passed} score={score:.2f}% critical={critical} major={major}")
if not passed or score < 99.0 or critical != 0 or major != 0:
    raise SystemExit(1)
PYEOF

  log "Smoke test PASSED (>=99.0% self-healed). Visual report: ${SMOKE_OUT}/audit_report.html"
fi

log "Bootstrap complete."
log "Next steps:"
log "  - Offline smoke test:  ./scripts/bootstrap.sh --smoke"
log "  - Full test suite:     .venv/bin/pytest -v"
log "  - Agent manual:        AGENTS.md (and skills/product-consistency-harness/SKILL.md)"
