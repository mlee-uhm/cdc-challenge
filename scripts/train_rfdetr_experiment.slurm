#!/bin/bash
#SBATCH --job-name=cdc-rfdetr-exp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=rfdetr-exp-%j.out
#SBATCH --error=rfdetr-exp-%j.err

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR}}"
else
  SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  REPO_DIR="${REPO_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
fi
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
DATASET_DIR="${DATASET_DIR:-${HOME}/koa_scratch/cdc_fish/training_bundle}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-full_image_rfdetr_large_896}"
OUTPUT_DIR="${OUTPUT_DIR:-${HOME}/koa_scratch/cdc_fish/outputs/${EXPERIMENT_NAME}}"
TRAIN_MODULE="${TRAIN_MODULE:-fishdet.methods.full_image_highres}"
RESOLUTION="${RESOLUTION:-896}"
EPOCHS="${EPOCHS:-100}"

if [[ ! -f "${REPO_DIR}/pyproject.toml" ]]; then
  echo "ERROR: CDC fish-detector project files not found in ${REPO_DIR}" >&2
  exit 2
fi
if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
  echo "ERROR: virtual environment not found at ${VENV_DIR}" >&2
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
echo "Method: ${TRAIN_MODULE}"
echo "Dataset: ${DATASET_DIR}"
echo "Output: ${OUTPUT_DIR}"
date
nvidia-smi

python -m "${TRAIN_MODULE}" \
  --dataset "${DATASET_DIR}" \
  --output "${OUTPUT_DIR}" \
  --epochs "${EPOCHS}" \
  --batch-size auto \
  --grad-accum-steps 2 \
  --learning-rate 1e-4 \
  --resolution "${RESOLUTION}" \
  --seed 42
