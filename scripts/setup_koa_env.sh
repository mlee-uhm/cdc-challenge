#!/bin/bash
# Create (or recreate) the project's virtual environment on Koa.
# Run from the repository root on a Koa login node:   bash scripts/setup_koa_env.sh
#
# If `python3 --version` on Koa is older than 3.10, load a newer Python first,
# e.g. `module avail python` then `module load <name>`, and rerun this script.
# The rfdetr pin lives in pyproject.toml; change it there, not here.

set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
# Koa: the venv's Python comes from an environment module; load it before activating.
PYTHON_MODULE="${PYTHON_MODULE-lang/Python/3.11.5-GCCcore-13.2.0}"
if [[ -n "${PYTHON_MODULE}" ]]; then
  module load "${PYTHON_MODULE}"
fi
PYTHON="${PYTHON:-python3}"

"${PYTHON}" -c 'import sys; assert sys.version_info >= (3, 10), sys.version' \
  || { echo "ERROR: need Python >= 3.10 (found $(${PYTHON} --version))" >&2; exit 2; }

if [[ -d "${VENV_DIR}" ]]; then
  echo "Using existing venv at ${VENV_DIR}"
else
  "${PYTHON}" -m venv "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip
python -m pip install -e "${REPO_DIR}"
python - <<'PY'
from importlib import metadata
for package in ("rfdetr", "torch", "torchvision", "pytorch_lightning"):
    print(f"{package}: {metadata.version(package)}")
import torch
print("CUDA available here:", torch.cuda.is_available(), "(login nodes usually have no GPU; that is fine)")
PY
echo
echo "Activate later with:  source ${VENV_DIR}/bin/activate"
