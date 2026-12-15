#!/bin/bash
#SBATCH --job-name=cdc-holdout
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=evaluate-final-holdout-%j.out
#SBATCH --error=evaluate-final-holdout-%j.err

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR}}"
else
  SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  REPO_DIR="${REPO_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
fi
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
DATA_ROOT="${DATA_ROOT:-${HOME}/koa_scratch/cdc_fish}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_ROOT}/outputs}"
CDC_DATASET="${CDC_DATASET:-${DATA_ROOT}/training_bundle}"
MIX50_DATASET="${MIX50_DATASET:-${DATA_ROOT}/training_bundle_50_50}"
MIX33_DATASET="${MIX33_DATASET:-${DATA_ROOT}/training_bundle_33_33_33}"

if [[ ! -f "${REPO_DIR}/pyproject.toml" || ! -f "${REPO_DIR}/src/fishdet/cli/evaluate.py" ]]; then
  echo "ERROR: project files not found under ${REPO_DIR}" >&2
  exit 2
fi
if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
  echo "ERROR: virtual environment not found at ${VENV_DIR}" >&2
  exit 2
fi
for dataset in "${CDC_DATASET}" "${MIX50_DATASET}" "${MIX33_DATASET}"; do
  if [[ ! -f "${dataset}/final_holdout/_annotations.coco.json" ]]; then
    echo "ERROR: final_holdout COCO annotations not found under ${dataset}" >&2
    exit 2
  fi
done

cd "${REPO_DIR}"
source "${VENV_DIR}/bin/activate"

models=(
  full_image_rfdetr_large_compmetric
  full_image_rfdetr_large_896
  tiled_rfdetr_large_896
  cnn_downsample_rfdetr_large
  full_image_rfdetr_large_50_50
  full_image_rfdetr_large_50_50_matched
  full_image_rfdetr_large_896_50_50
  cnn_downsample_rfdetr_large_50_50
  tiled_rfdetr_large_896_50_50
  cnn_downsample_two_layer_rfdetr_large
  cnn_downsample_two_layer_rfdetr_large_50_50_rerun1
  full_image_rfdetr_large_33_33_33
)
for model_name in "${models[@]}"; do
  checkpoint="${OUTPUT_ROOT}/${model_name}/checkpoint_best_competition.ckpt"
  if [[ ! -s "${checkpoint}" ]]; then
    echo "ERROR: required checkpoint not found: ${checkpoint}" >&2
    exit 2
  fi
done

outputs=(
  "${OUTPUT_ROOT}/full_image_rfdetr_large_compmetric/final_holdout.json"
  "${OUTPUT_ROOT}/full_image_rfdetr_large_compmetric/final_holdout_tiled.json"
  "${OUTPUT_ROOT}/full_image_rfdetr_large_896/final_holdout.json"
  "${OUTPUT_ROOT}/tiled_rfdetr_large_896/final_holdout_full_frame.json"
  "${OUTPUT_ROOT}/tiled_rfdetr_large_896/final_holdout_tiled.json"
  "${OUTPUT_ROOT}/cnn_downsample_rfdetr_large/final_holdout.json"
  "${OUTPUT_ROOT}/full_image_rfdetr_large_50_50/final_holdout.json"
  "${OUTPUT_ROOT}/full_image_rfdetr_large_50_50_matched/final_holdout.json"
  "${OUTPUT_ROOT}/full_image_rfdetr_large_896_50_50/final_holdout.json"
  "${OUTPUT_ROOT}/cnn_downsample_rfdetr_large_50_50/final_holdout.json"
  "${OUTPUT_ROOT}/tiled_rfdetr_large_896_50_50/final_holdout_full_frame.json"
  "${OUTPUT_ROOT}/tiled_rfdetr_large_896_50_50/final_holdout_tiled.json"
  "${OUTPUT_ROOT}/cnn_downsample_two_layer_rfdetr_large/final_holdout.json"
  "${OUTPUT_ROOT}/cnn_downsample_two_layer_rfdetr_large_50_50_rerun1/final_holdout.json"
  "${OUTPUT_ROOT}/full_image_rfdetr_large_33_33_33/final_holdout.json"
)
for result_file in "${outputs[@]}"; do
  if [[ -e "${result_file}" ]]; then
    echo "ERROR: refusing to overwrite existing holdout result: ${result_file}" >&2
    exit 2
  fi
done

run_full_frame() {
  local model_name="$1" dataset="$2" confidence="$3" filename="${4:-final_holdout.json}"
  local model_dir="${OUTPUT_ROOT}/${model_name}"
  local holdout="${dataset}/final_holdout"
  python -m fishdet.cli.evaluate \
    --checkpoint "${model_dir}/checkpoint_best_competition.ckpt" \
    --images "${holdout}" \
    --annotations "${holdout}/_annotations.coco.json" \
    --confidence-threshold "${confidence}" \
    --output "${model_dir}/${filename}"
}

run_tiled() {
  local model_name="$1" dataset="$2" confidence="$3" filename="$4"
  local model_dir="${OUTPUT_ROOT}/${model_name}"
  local holdout="${dataset}/final_holdout"
  python -m fishdet.cli.evaluate_tiled \
    --checkpoint "${model_dir}/checkpoint_best_competition.ckpt" \
    --images "${holdout}" \
    --annotations "${holdout}/_annotations.coco.json" \
    --tile-size 896 --overlap 224 --nms-iou 0.50 \
    --confidence-threshold "${confidence}" \
    --output "${model_dir}/${filename}"
}

run_cnn() {
  local module="$1" model_name="$2" dataset="$3" confidence="$4"
  local model_dir="${OUTPUT_ROOT}/${model_name}"
  python -m "${module}" \
    --checkpoint "${model_dir}/checkpoint_best_competition.ckpt" \
    --dataset "${dataset}" --split final_holdout \
    --confidence-threshold "${confidence}" \
    --output "${model_dir}/final_holdout.json"
}

echo "Host: $(hostname)"
echo "Kicking off fixed-threshold final-holdout evaluations on 340 CDC images."
echo "Do not use these results to tune thresholds or select checkpoints."
date

# CDC-only models and inference variants.
run_full_frame full_image_rfdetr_large_compmetric "${CDC_DATASET}" 0.50
run_tiled full_image_rfdetr_large_compmetric "${CDC_DATASET}" 0.70 final_holdout_tiled.json
run_full_frame full_image_rfdetr_large_896 "${CDC_DATASET}" 0.40
run_full_frame tiled_rfdetr_large_896 "${CDC_DATASET}" 0.20 final_holdout_full_frame.json
run_tiled tiled_rfdetr_large_896 "${CDC_DATASET}" 0.40 final_holdout_tiled.json
run_cnn fishdet.cli.evaluate_cnn_downsample cnn_downsample_rfdetr_large "${CDC_DATASET}" 0.35

# 50/50 CDC--FishTrack23 mixture.
run_full_frame full_image_rfdetr_large_50_50 "${MIX50_DATASET}" 0.50
run_full_frame full_image_rfdetr_large_50_50_matched "${MIX50_DATASET}" 0.50
run_full_frame full_image_rfdetr_large_896_50_50 "${MIX50_DATASET}" 0.40
run_cnn fishdet.cli.evaluate_cnn_downsample cnn_downsample_rfdetr_large_50_50 "${MIX50_DATASET}" 0.35
run_full_frame tiled_rfdetr_large_896_50_50 "${MIX50_DATASET}" 0.10 final_holdout_full_frame.json
run_tiled tiled_rfdetr_large_896_50_50 "${MIX50_DATASET}" 0.30 final_holdout_tiled.json
run_cnn fishdet.cli.evaluate_cnn_downsample_two_layer cnn_downsample_two_layer_rfdetr_large "${CDC_DATASET}" 0.40
run_cnn fishdet.cli.evaluate_cnn_downsample_two_layer cnn_downsample_two_layer_rfdetr_large_50_50_rerun1 "${MIX50_DATASET}" 0.45

# Three-source mixture, using its internal-validation-selected threshold.
run_full_frame full_image_rfdetr_large_33_33_33 "${MIX33_DATASET}" 0.50

echo "All fixed-threshold final-holdout evaluations completed."
date
