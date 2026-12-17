#!/bin/bash
#SBATCH --job-name=fishdet-viz
#SBATCH --partition=kill-shared
#SBATCH --gres=gpu:1
#SBATCH --exclude=gn-16-14-00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=viz-%j.out
#SBATCH --error=viz-%j.err
#
# Draw a full-frame model's boxes on a few holdout images, for viewing only.
#
#   sbatch --export=ALL,RUN_DIR=$HOME/koa_scratch/cdc_fish/outputs/full_image_highres_training_bundle_r896_s42_shp1 scripts/visualize_holdout.slurm
#
# Optional: DATASET_DIR (default training_bundle), COUNT (default 8), IMAGES="a.jpg b.jpg",
# OUT_DIR (default RUN_DIR/holdout_viz). Never writes final_holdout.json.

set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
RUN_DIR="${RUN_DIR:?Set RUN_DIR to the training output folder}"
DATASET_DIR="${DATASET_DIR:-${HOME}/koa_scratch/cdc_fish/training_bundle}"
OUT_DIR="${OUT_DIR:-${RUN_DIR}/holdout_viz}"
COUNT="${COUNT:-8}"

case "$(basename "${RUN_DIR}")" in
  cnn_downsample_*) echo "ERROR: downsampler runs are not supported by this viewer yet" >&2; exit 2 ;;
esac

PYTHON_MODULE="${PYTHON_MODULE-lang/Python/3.11.5-GCCcore-13.2.0}"
if [[ -n "${PYTHON_MODULE}" ]]; then
  module load "${PYTHON_MODULE}"
fi
cd "${REPO_DIR}"
source "${VENV_DIR}/bin/activate"

extra=()
if [[ -n "${IMAGES:-}" ]]; then
  read -r -a names <<< "${IMAGES}"
  extra=(--images "${names[@]}")
fi
python -m fishdet.cli.visualize \
  --run-dir "${RUN_DIR}" \
  --split-dir "${DATASET_DIR}/final_holdout" \
  --output "${OUT_DIR}" \
  --count "${COUNT}" \
  ${extra[@]+"${extra[@]}"}
