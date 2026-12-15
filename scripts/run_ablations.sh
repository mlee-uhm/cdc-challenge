#!/bin/bash
# Submit the full ablation set with identical training settings.
# Only the architecture / input pipeline differs between runs; every job uses
# the same official-data bundle, seed, epochs, learning rate, batch size (4),
# gradient accumulation (4, effective batch 16), no EMA, no multi-scale and no
# early stopping (see fishdet/methods/common.py).
#
# Run from the repository root on a Koa login node:
#   bash scripts/run_ablations.sh $HOME/koa_scratch/cdc_fish/training_bundle
#
# Optional environment variables:
#   TAG=shp1           suffix for output folders (default shp1, "shared hyperparameters")
#   GRES=gpu:1         pass e.g. GRES=gpu:NV-V100-SXM2:1 to put every job on the same GPU model
#   DRY_RUN=1          print the sbatch commands without submitting

set -euo pipefail
DATASET_DIR="${1:?usage: bash scripts/run_ablations.sh /path/to/official_bundle}"
DATASET_DIR="${DATASET_DIR%/}"
TILED_DIR="${TILED_DIR:-${DATASET_DIR}_tiled}"
TAG="${TAG:-shp1}"
GRES="${GRES:-gpu:1}"

if [[ ! -f "${DATASET_DIR}/train/_annotations.coco.json" ]]; then
  echo "ERROR: ${DATASET_DIR} is not a bundle (no train/_annotations.coco.json)" >&2
  exit 2
fi
if [[ ! -f "${TILED_DIR}/train/_annotations.coco.json" ]]; then
  echo "ERROR: tiled bundle ${TILED_DIR} not found. Build it first (CPU, a few minutes):" >&2
  echo "  python -m fishdet.data.tile_dataset --dataset ${DATASET_DIR} --output ${TILED_DIR} --tile-size 896 --overlap 224" >&2
  exit 2
fi

submit() {
  local method="$1" dataset="$2"
  local cmd=(sbatch --gres="${GRES}" --job-name="abl-${method}"
             --export="ALL,METHOD=${method},DATASET_DIR=${dataset},TAG=${TAG}"
             scripts/train.slurm)
  echo "${cmd[*]}"
  [[ -n "${DRY_RUN:-}" ]] || "${cmd[@]}"
}

submit full_image               "${DATASET_DIR}"
submit full_image_highres       "${DATASET_DIR}"
submit tiled                    "${TILED_DIR}"
submit cnn_downsample           "${DATASET_DIR}"
submit cnn_downsample_two_layer "${DATASET_DIR}"
