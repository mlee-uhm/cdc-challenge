#!/bin/bash
#SBATCH --job-name=cdc-rfdetr-large
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=full_image-%j.out
#SBATCH --error=full_image-%j.err

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR}}"
else
  SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  REPO_DIR="${REPO_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
fi
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
DATASET_DIR="${DATASET_DIR:-${HOME}/koa_scratch/cdc_fish/training_bundle}"
OUTPUT_DIR="${OUTPUT_DIR:-${HOME}/koa_scratch/cdc_fish/outputs/full_image_rfdetr_large_compmetric}"

if [[ ! -f "${REPO_DIR}/pyproject.toml" || ! -f "${REPO_DIR}/src/fishdet/methods/full_image.py" ]]; then
  echo "ERROR: CDC fish-detector project files not found in ${REPO_DIR}" >&2
  echo "Sync the project to Koa and submit from its repository root." >&2
  exit 2
fi
if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
  echo "ERROR: virtual environment not found at ${VENV_DIR}" >&2
  echo "Create it and install the project before submitting this job." >&2
  exit 2
fi
if [[ ! -f "${DATASET_DIR}/train/_annotations.coco.json" || ! -f "${DATASET_DIR}/valid/_annotations.coco.json" ]]; then
  echo "ERROR: RF-DETR train/valid COCO splits not found under ${DATASET_DIR}" >&2
  exit 2
fi

cd "${REPO_DIR}"
source "${VENV_DIR}/bin/activate"
mkdir -p "${OUTPUT_DIR}"

echo "Host: $(hostname)"
echo "Dataset: ${DATASET_DIR}"
echo "Output: ${OUTPUT_DIR}"
date
nvidia-smi
python -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA:", torch.cuda.is_available()); print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'

python -m fishdet.methods.full_image \
  --dataset "${DATASET_DIR}" \
  --output "${OUTPUT_DIR}" \
  --epochs 100 \
  --batch-size auto \
  --grad-accum-steps 2 \
  --learning-rate 1e-4 \
  --seed 42
