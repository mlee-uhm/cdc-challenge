#!/bin/bash
#SBATCH --job-name=fishdet-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=train-%x-%j.out
#SBATCH --error=train-%x-%j.err
#
# One launcher for every training method and dataset version.
# Submit from the repository root on a Koa login node, for example:
#
#   sbatch --export=ALL,DATASET_DIR=$HOME/koa_scratch/cdc_fish/bundles/cdc_v2 scripts/train.slurm
#   sbatch --export=ALL,DATASET_DIR=...,METHOD=full_image_highres,RESOLUTION=896 scripts/train.slurm
#
# Outputs go to OUTPUT_ROOT/<method>_<dataset>_r<resolution>_s<seed>[_<tag>] unless OUTPUT_DIR is set.
# The job refuses to start if that folder already holds a checkpoint, so a retrain never
# overwrites earlier results. Set TAG=rerun2 (or similar) to train the same combination again.

set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
DATASET_DIR="${DATASET_DIR:?Set DATASET_DIR to a bundle containing train/ and valid/}"
METHOD="${METHOD:-full_image}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-auto}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-2}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${HOME}/koa_scratch/cdc_fish/outputs}"

case "${METHOD}" in
  full_image) DEFAULT_RES=704 ;;
  full_image_highres|tiled) DEFAULT_RES=896 ;;
  cnn_downsample|cnn_downsample_two_layer) DEFAULT_RES=1408 ;;
  *) echo "ERROR: unknown METHOD=${METHOD}" >&2; exit 2 ;;
esac
RESOLUTION="${RESOLUTION:-${DEFAULT_RES}}"
DATASET_TAG="$(basename -- "${DATASET_DIR%/}")"
RUN_NAME="${METHOD}_${DATASET_TAG}_r${RESOLUTION}_s${SEED}${TAG:+_${TAG}}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${RUN_NAME}}"

if [[ ! -f "${REPO_DIR}/pyproject.toml" || ! -f "${REPO_DIR}/src/fishdet/methods/${METHOD}.py" ]]; then
  echo "ERROR: project files not found in ${REPO_DIR}; submit from the repository root" >&2
  exit 2
fi
if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
  echo "ERROR: virtual environment not found at ${VENV_DIR}; run scripts/setup_koa_env.sh first" >&2
  exit 2
fi
for split in train valid; do
  if [[ ! -f "${DATASET_DIR}/${split}/_annotations.coco.json" ]]; then
    echo "ERROR: ${DATASET_DIR}/${split}/_annotations.coco.json not found" >&2
    exit 2
  fi
done
if compgen -G "${OUTPUT_DIR}/*.ckpt" > /dev/null || compgen -G "${OUTPUT_DIR}/*.pth" > /dev/null; then
  echo "ERROR: ${OUTPUT_DIR} already has checkpoints. Set TAG=... or OUTPUT_DIR=... for a new run." >&2
  exit 2
fi

# Koa: the venv's Python comes from an environment module; load it before activating.
PYTHON_MODULE="${PYTHON_MODULE-lang/Python/3.11.5-GCCcore-13.2.0}"
if [[ -n "${PYTHON_MODULE}" ]]; then
  module load "${PYTHON_MODULE}"
fi
cd "${REPO_DIR}"
source "${VENV_DIR}/bin/activate"
mkdir -p "${OUTPUT_DIR}"

echo "Host: $(hostname)  Job: ${SLURM_JOB_ID:-none}"
echo "Run: ${RUN_NAME}"
echo "Dataset: ${DATASET_DIR}"
echo "Output: ${OUTPUT_DIR}"
git -C "${REPO_DIR}" rev-parse --short HEAD 2>/dev/null | sed 's/^/Commit: /' || true
date
nvidia-smi || true

python -m fishdet.data.check_bundle "${DATASET_DIR}" --splits train valid

python -m "fishdet.methods.${METHOD}" \
  --dataset "${DATASET_DIR}" \
  --output "${OUTPUT_DIR}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum-steps "${GRAD_ACCUM_STEPS}" \
  --learning-rate "${LEARNING_RATE}" \
  --resolution "${RESOLUTION}" \
  --seed "${SEED}" \
  --early-stopping-patience "${EARLY_STOPPING_PATIENCE}"

echo "Finished: $(date)"
cat "${OUTPUT_DIR}/competition_best.json" 2>/dev/null || true
