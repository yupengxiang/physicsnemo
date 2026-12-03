#!/usr/bin/env bash
# Extend the existing PhysicsNeMo environment without editing root dependency files.
# Afterwards use `.venv/bin/python` or `uv run --no-sync python ...`.
# A plain `uv run` / `uv sync` may remove these separately installed GNN extras.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON="${REPO_ROOT}/.venv/bin/python"
UV_BIN="${UV_BIN:-uv}"
REPORT_PATH="${HVI_ENV_REPORT:-${REPO_ROOT}/outputs/hvi3d/gns/env/dependency_report.json}"

if [[ ! -x "${PYTHON}" ]]; then
    printf '%s\n' "Missing ${PYTHON}; create the base PhysicsNeMo Python 3.12 / cu13 environment first." >&2
    exit 1
fi
if ! command -v "${UV_BIN}" >/dev/null 2>&1; then
    printf '%s\n' "uv is not on PATH; set UV_BIN to its executable path." >&2
    exit 1
fi

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export MAX_JOBS="${MAX_JOBS:-4}"
export FORCE_CUDA=1
# Compile GPU kernels without using a GPU, and keep all validation on the CPU.
export CUDA_VISIBLE_DEVICES=''
export PHYSICSNEMO_FORCE_TE=False

if [[ ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
    printf '%s\n' "Missing CUDA compiler: ${CUDA_HOME}/bin/nvcc" >&2
    exit 1
fi
cd -- "${REPO_ROOT}"
"${PYTHON}" - <<'PY'
import sys
import torch

if sys.version_info[:2] != (3, 12):
    raise SystemExit(f"Expected Python 3.12, found {sys.version.split()[0]}")
if torch.__version__ != "2.13.0+cu130" or torch.version.cuda != "13.0":
    raise SystemExit(f"Expected torch 2.13.0+cu130 / CUDA 13.0, found {torch.__version__} / {torch.version.cuda}")
print(f"Preserving Python {sys.version.split()[0]}, torch {torch.__version__}")
PY

# --no-deps guarantees this operation cannot replace the installed torch build.
# PyG's other dependencies are present in the base PhysicsNeMo environment.
"${UV_BIN}" pip install --python "${PYTHON}" --no-deps --no-build-isolation \
    --no-binary torch-scatter -r "${SCRIPT_DIR}/../requirements.txt"
"${UV_BIN}" pip check --python "${PYTHON}"

"${PYTHON}" -m lagrangian_baselines.hvi3d.diagnostics check-env --output "${REPORT_PATH}"
