#!/bin/bash
#SBATCH --job-name=fishdet-holdout
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --output=holdout-%j.out
#SBATCH --error=holdout-%j.err
#
# Evaluate ONE chosen full-frame model once on the final holdout, at the confidence
# threshold it picked on internal validation (competition_best.json).
#
#   sbatch --export=ALL,RUN_DIR=$HOME/koa_scratch/cdc_fish/outputs/full_image_cdc_v2_r704_s42,DATASET_DIR=$HOME/koa_scratch/cdc_fish/bundles/cdc_v2 scripts/evaluate_holdout.slurm
#
# Choose the model on internal validation first. Holdout scores must not feed back into
# model or threshold choices.
#
# METHOD picks the inference path and defaults from the run folder name:
#   full_image, full_image_highres, tiled  -> full-frame RF-DETR inference (fishdet.cli.evaluate).
#       A tiled run was validated on full frames, so it is scored the same way here; point
#       DATASET_DIR at the original (untiled) bundle, which holds final_holdout/.
#   cnn_downsample, cnn_downsample_two_layer -> 1408 input through the learned downsampler.

set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
RUN_DIR="${RUN_DIR:?Set RUN_DIR to the training output folder}"
DATASET_DIR="${DATASET_DIR:?Set DATASET_DIR to the bundle the model was trained on}"
CHECKPOINT="${RUN_DIR}/checkpoint_best_competition.ckpt"
SELECTION="${RUN_DIR}/competition_best.json"
RESULT="${RUN_DIR}/final_holdout.json"

for path in "${CHECKPOINT}" "${SELECTION}" "${DATASET_DIR}/final_holdout/_annotations.coco.json"; do
  [[ -s "${path}" ]] || { echo "ERROR: missing ${path}" >&2; exit 2; }
done
if [[ -e "${RESULT}" ]]; then
  echo "ERROR: ${RESULT} already exists; the holdout is evaluated once per model" >&2
  exit 2
fi

# Koa: the venv's Python comes from an environment module; load it before activating.
PYTHON_MODULE="${PYTHON_MODULE-lang/Python/3.11.5-GCCcore-13.2.0}"
if [[ -n "${PYTHON_MODULE}" ]]; then
  module load "${PYTHON_MODULE}"
fi
cd "${REPO_DIR}"
source "${VENV_DIR}/bin/activate"
CONFIDENCE="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["confidence_threshold"])' "${SELECTION}")"
echo "Checkpoint: ${CHECKPOINT}"
echo "Confidence threshold from internal validation: ${CONFIDENCE}"

RUN_BASENAME="$(basename "${RUN_DIR}")"
if [[ -z "${METHOD:-}" ]]; then
  case "${RUN_BASENAME}" in
    cnn_downsample_two_layer_*) METHOD=cnn_downsample_two_layer ;;
    cnn_downsample_*) METHOD=cnn_downsample ;;
    full_image_highres_*) METHOD=full_image_highres ;;
    full_image_*) METHOD=full_image ;;
    tiled_*) METHOD=tiled ;;
    *) echo "ERROR: cannot tell the method from ${RUN_BASENAME}; set METHOD" >&2; exit 2 ;;
  esac
fi
echo "Method: ${METHOD}"

case "${METHOD}" in
  full_image|full_image_highres|tiled)
    python -m fishdet.cli.evaluate \
      --checkpoint "${CHECKPOINT}" \
      --images "${DATASET_DIR}/final_holdout" \
      --annotations "${DATASET_DIR}/final_holdout/_annotations.coco.json" \
      --confidence-threshold "${CONFIDENCE}" \
      --output "${RESULT}"
    cat "${RESULT}"
    ;;
  cnn_downsample|cnn_downsample_two_layer)
    python -m "fishdet.cli.evaluate_${METHOD}" \
      --checkpoint "${CHECKPOINT}" \
      --dataset "${DATASET_DIR}" \
      --split final_holdout \
      --confidence-threshold "${CONFIDENCE}" \
      --output "${RESULT}"
    cat "${RESULT}"
    ;;
  *)
    echo "ERROR: unknown METHOD ${METHOD}" >&2; exit 2 ;;
esac
