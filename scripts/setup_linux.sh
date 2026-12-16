#!/usr/bin/env bash
set -euo pipefail

PROFILE="cpu"
VENV_DIR=".venv-py311"
CUDA_INDEX="cu124"
SKIP_LICENSE_CHECK=0
SKIP_OPENCV_FIX=0
INSTALL_PLAYWRIGHT=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/setup_linux.sh [options]

Options:
  --profile cpu|gpu|dev   Dependency profile to install (default: cpu)
  --venv-dir DIR          Target virtual environment directory (default: .venv-py311)
  --cuda-index TAG        PyTorch CUDA wheel tag for --profile gpu (default: cu124)
  --skip-license-check    Skip running scripts/check_licenses.py
  --skip-opencv-fix       Skip running scripts/use_headless_opencv.py
  --install-playwright    Install Playwright chromium-headless-shell (dev profile)
  --dry-run               Print planned commands and verify manifests without modifying files
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="${2:-}"
      shift 2
      ;;
    --venv-dir)
      VENV_DIR="${2:-}"
      shift 2
      ;;
    --cuda-index)
      CUDA_INDEX="${2:-}"
      shift 2
      ;;
    --skip-license-check)
      SKIP_LICENSE_CHECK=1
      shift
      ;;
    --skip-opencv-fix)
      SKIP_OPENCV_FIX=1
      shift
      ;;
    --install-playwright)
      INSTALL_PLAYWRIGHT=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$PROFILE" in
  cpu|gpu|dev) ;;
  *)
    echo "Invalid --profile '$PROFILE' (expected cpu, gpu, or dev)" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [[ "$VENV_DIR" = /* ]]; then
  VENV_PATH="$VENV_DIR"
else
  VENV_PATH="$REPO_ROOT/$VENV_DIR"
fi
VENV_PY="$VENV_PATH/bin/python"

REQ_BASE="$REPO_ROOT/requirements.txt"
REQ_GPU="$REPO_ROOT/requirements-gpu.txt"
REQ_DEV="$REPO_ROOT/requirements-dev.txt"
HEADLESS_SCRIPT="$REPO_ROOT/scripts/use_headless_opencv.py"
LICENSE_SCRIPT="$REPO_ROOT/scripts/check_licenses.py"

for req in "$REQ_BASE" "$HEADLESS_SCRIPT" "$LICENSE_SCRIPT"; do
  if [[ ! -f "$req" ]]; then
    echo "Required file missing: $req" >&2
    exit 1
  fi
done
if [[ "$PROFILE" == "gpu" && ! -f "$REQ_GPU" ]]; then
  echo "Required GPU requirements missing: $REQ_GPU" >&2
  exit 1
fi
if [[ "$PROFILE" == "dev" && ! -f "$REQ_DEV" ]]; then
  echo "Required dev requirements missing: $REQ_DEV" >&2
  exit 1
fi

HAS_UV=0
if command -v uv >/dev/null 2>&1; then
  HAS_UV=1
fi

if [[ "$PROFILE" == "gpu" ]]; then
  TORCH_INDEX="https://download.pytorch.org/whl/${CUDA_INDEX}"
else
  TORCH_INDEX="https://download.pytorch.org/whl/cpu"
fi

run_step() {
  local desc="$1"
  shift
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] ${desc} :: $*"
    return 0
  fi
  echo "[SETUP] ${desc}"
  "$@"
}

echo "Traffic Conflict Analysis Linux Setup (profile=${PROFILE}, venv=${VENV_PATH}, uv=${HAS_UV}, dry_run=${DRY_RUN})"

if [[ "$HAS_UV" -eq 1 ]]; then
  if [[ ! -x "$VENV_PY" ]]; then
    run_step "Create Python 3.11 venv with uv" uv venv "$VENV_PATH" --python 3.11 --seed
  fi
  run_step "Install PyTorch (${PROFILE})" uv pip install --python "$VENV_PY" torch torchvision --index-url "$TORCH_INDEX"
  if [[ "$PROFILE" == "cpu" ]]; then
    run_step "Install runtime requirements" uv pip install --python "$VENV_PY" -r "$REQ_BASE"
  elif [[ "$PROFILE" == "gpu" ]]; then
    run_step "Install runtime and GPU requirements" uv pip install --python "$VENV_PY" -r "$REQ_BASE" -r "$REQ_GPU"
    run_step "Remove CPU onnxruntime shadow package" uv pip uninstall --python "$VENV_PY" onnxruntime
    run_step "Ensure onnxruntime-gpu is active" uv pip install --python "$VENV_PY" --no-deps --reinstall "onnxruntime-gpu>=1.19"
  else
    run_step "Install dev/test/sim requirements" uv pip install --python "$VENV_PY" -r "$REQ_DEV"
  fi
else
  PY_BIN="${PYTHON_BIN:-python3.11}"
  if ! command -v "$PY_BIN" >/dev/null 2>&1; then
    PY_BIN="python3"
  fi
  if [[ ! -x "$VENV_PY" ]]; then
    run_step "Create Python 3.11 venv" "$PY_BIN" -m venv "$VENV_PATH"
  fi
  run_step "Upgrade pip" "$VENV_PY" -m pip install --upgrade pip
  run_step "Install PyTorch (${PROFILE})" "$VENV_PY" -m pip install torch torchvision --index-url "$TORCH_INDEX"
  if [[ "$PROFILE" == "cpu" ]]; then
    run_step "Install runtime requirements" "$VENV_PY" -m pip install -r "$REQ_BASE"
  elif [[ "$PROFILE" == "gpu" ]]; then
    run_step "Install runtime and GPU requirements" "$VENV_PY" -m pip install -r "$REQ_BASE" -r "$REQ_GPU"
    run_step "Remove CPU onnxruntime shadow package" "$VENV_PY" -m pip uninstall -y onnxruntime
    run_step "Ensure onnxruntime-gpu is active" "$VENV_PY" -m pip install --no-deps --force-reinstall "onnxruntime-gpu>=1.19"
  else
    run_step "Install dev/test/sim requirements" "$VENV_PY" -m pip install -r "$REQ_DEV"
  fi
fi

if [[ "$SKIP_OPENCV_FIX" -eq 0 ]]; then
  run_step "Enforce headless OpenCV" "$VENV_PY" "$HEADLESS_SCRIPT"
fi

if [[ "$PROFILE" == "dev" && "$INSTALL_PLAYWRIGHT" -eq 1 ]]; then
  run_step "Install Playwright headless Chromium" "$VENV_PY" -m playwright install --with-deps chromium-headless-shell
fi

if [[ "$SKIP_LICENSE_CHECK" -eq 0 ]]; then
  run_step "Run AGPL-3.0 license compliance audit" "$VENV_PY" "$LICENSE_SCRIPT"
fi

echo "Setup complete for profile '${PROFILE}'."
