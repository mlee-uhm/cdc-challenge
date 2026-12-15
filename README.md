# CDC Fish Detector

Modular RF-DETR Large experiments for the CDC fish detection challenge. Each
training method belongs in its own module under `src/fishdet/methods/`.

## Retraining with new data (start here)

The steps below are the standard path for every retrain. The sections further
down describe the data split, methods and evaluators.

### 1. Build a new bundle version on your Mac

Each data source is a folder of CDC-style chunks (`<chunk>/images/*.jpg` and
`<chunk>/annotations.json`). A folder whose chunks live under `public/` (the
supplement layout) is detected automatically. Add a new data wave as one more
`--source`:

```bash
PYTHONPATH=src python -m fishdet.data.build_bundle \
  --source official_train="/path/to/CDC Challenge/data/train" \
  --source supplement="/path/to/CDC Challenge/detection_tracking supplement" \
  --source wave4="/path/to/new_wave" \
  --holdout official_validate="/path/to/CDC Challenge/data/validate" \
  --previous-bundle training_bundle \
  --output bundles/cdc_v2 --dry-run
```

`--dry-run` prints which chunks land in `valid/` without copying anything; drop
it to build. Rules:

- With `--previous-bundle`, every chunk that bundle already placed stays in the
  same split, so the old internal validation set is unchanged and scores stay
  comparable. Only new chunks are assigned, by a stable hash of the seed and
  chunk name.
- `--min-valid-chunks SOURCE=N` adds unlocked chunks of SOURCE to `valid/`
  until it has N. Use it when a new source should be represented in
  validation (for example `--min-valid-chunks wave4=2`). To rebalance
  validation from scratch (e.g. more official chunks), omit
  `--previous-bundle`; scores are then not comparable with older runs.
- The build stops if a chunk name appears in both training sources and the
  holdout, if file names repeat across sources, or if labels use more than one
  `class_id` (override with `--allow-multiclass`, which maps all to `fish`).
- `--link-mode hardlink` saves local disk; uploads still send full files.
- `dataset_manifest.json` records sources, the split of every chunk, and which
  chunks are new.

### 2. Check it

```bash
PYTHONPATH=src python -m fishdet.data.check_bundle bundles/cdc_v2 --check-image-sizes
```

This checks for a single `fish` category, valid boxes, every listed image on
disk with the recorded size, and no chunk shared between splits. It must print
`OK`. Then upload the bundle to its own Koa folder, e.g.
`~/koa_scratch/cdc_fish/bundles/cdc_v2/`.

### 3. Environment on Koa (once, or after a scratch purge)

The venv uses a Python from a Koa environment module. Without that module
loaded, activating it fails with `libpython3.11.so.1.0: cannot open shared
object file`. The Slurm scripts load the module set in `PYTHON_MODULE`.

```bash
cd ~/cdc-challenge-2026        # repo root on Koa (has pyproject.toml)
module load lang/Python/3.11.5-GCCcore-13.2.0   # the Python the venv was built with
source .venv/bin/activate          # use it interactively
# or recreate it: bash scripts/setup_koa_env.sh
```

### 4. Train

```bash
sbatch --export=ALL,DATASET_DIR=$HOME/koa_scratch/cdc_fish/bundles/cdc_v2 scripts/train.slurm
```

Defaults: `METHOD=full_image`, 704 px, 100 epochs, seed 42, early stopping off
(`EARLY_STOPPING_PATIENCE=0`), micro-batch 4 with gradient accumulation 4
(effective batch 16), no EMA, no multi-scale. These shared settings live in
`src/fishdet/methods/common.py` and apply to every method, so ablations differ
only in architecture.

To submit the whole ablation set (all five training methods) at once:

```bash
bash scripts/run_ablations.sh $HOME/koa_scratch/cdc_fish/training_bundle
```

It needs the tiled bundle next to it (`<bundle>_tiled`, built with
`fishdet.data.tile_dataset`) and tags outputs `_shp1`. `DRY_RUN=1` prints
the jobs; `GRES=gpu:<type>:1` puts every job on the same GPU model. Other methods: `METHOD=full_image_highres`,
`tiled`, `cnn_downsample`, `cnn_downsample_two_layer` (resolution defaults to
896, 896, 1408, 1408). Output goes to
`outputs/<method>_<dataset>_r<res>_s<seed>[_<TAG>]`, and the job refuses to
overwrite a folder that already has checkpoints. Each run's
`experiment_config.json` records the package versions and the dataset manifest
it trained on.

The competition callback scores the base (non-EMA) weights, and
`checkpoint_best_competition.ckpt` loads those same weights in
`fishdet.cli.evaluate`, so the saved confidence threshold matches the
checkpoint.

### 5. Final holdout, once per chosen model

```bash
sbatch --export=ALL,RUN_DIR=$HOME/koa_scratch/cdc_fish/outputs/full_image_cdc_v2_r704_s42,DATASET_DIR=$HOME/koa_scratch/cdc_fish/bundles/cdc_v2 scripts/evaluate_holdout.slurm
```

It uses the threshold from `competition_best.json` and will not overwrite an
existing `final_holdout.json`.

## Data split

- Official CDC training chunks plus the official public supplement form the
  training pool. Only official competition data is used.
- A deterministic chunk-level portion of that pool becomes `valid/` for
  checkpoint and threshold selection.
- The official `validate` split is the final holdout (`final_holdout/`). It is
  never used for training or tuning.

Image paths and metadata keep source and chunk names, so provenance survives
transfer.

## Repository layout

```text
src/fishdet/data/        Bundle building (build_bundle), checks (check_bundle), tiling
src/fishdet/metrics/     Competition detection metric
src/fishdet/models/      RF-DETR Large construction and the learned downsamplers
src/fishdet/methods/     One file per training method, shared settings, callbacks
src/fishdet/cli/         Evaluators (full frame, tiled, CNN downsampler)
scripts/                 Koa setup, train.slurm, run_ablations.sh, evaluate_holdout.slurm
report/main.tex          Methods report
```

Bundles contain image data and are excluded from Git; upload them separately.
`training_bundle/` was originally built with
`fishdet.data.merge_official_supplement`, whose helpers `build_bundle` reuses.

## Transfer to Koa

Use Koa's Globus collection, **UH Koa Collection**, or `rsync` through the data
transfer node:

```bash
rsync -avP --checksum training_bundle/ \
  YOUR_USERNAME@koa-dtn.its.hawaii.edu:~/koa_scratch/cdc_fish/training_bundle/
```

Koa home is limited to 50 GB, and scratch files may be purged after 90 days
without modification, so keep a persistent copy of the raw data and bundles
elsewhere. See the Koa
[storage guide](https://uhawaii.atlassian.net/wiki/spaces/HPC/pages/1112604696/Storage%2BSystems)
and [transfer guide](https://uhawaii.atlassian.net/wiki/spaces/HPC/pages/9339424/Transferring%2BData).

## Training methods

All methods share the training settings in `src/fishdet/methods/common.py`
and are launched with `scripts/train.slurm` (`METHOD=...`), or all at once with
`scripts/run_ablations.sh`. The competition-metric callback sweeps confidence
thresholds 0.05 to 0.95 each epoch, computes pooled F1 at IoU 0.50 to 0.85,
and saves `checkpoint_best_competition.ckpt` and `competition_best.json` (score,
threshold, epoch) for the best mean score. RF-DETR's COCO mAP stays in the
logs for reference only.

| `METHOD` | Input | Notes |
|---|---|---|
| `full_image` | 704 px full frame | Baseline |
| `full_image_highres` | 896 px full frame | Less downsampling, same frames |
| `tiled` | 896 px overlapping crops | Needs a tiled bundle (below) |
| `cnn_downsample` | 1408 px → learned stride-2 conv → 704 | Conv initialized as 2×2 average |
| `cnn_downsample_two_layer` | 1408 px → 3→16→3 residual conv → 704 | Final conv zero-initialized |

Build the tiled bundle on Koa (its validation images link to the original
bundle, so keep both folders):

```bash
python -m fishdet.data.tile_dataset \
  --dataset ~/koa_scratch/cdc_fish/training_bundle \
  --output ~/koa_scratch/cdc_fish/training_bundle_tiled \
  --tile-size 896 --overlap 224
```

## Evaluation

Choose checkpoints and thresholds on internal validation only.

- Full-frame models: `fishdet.cli.evaluate` (holdout: `scripts/evaluate_holdout.slurm`).
- Tiled inference: `fishdet.cli.evaluate_tiled`, which maps tile detections
  back to the full frame and applies NMS. Tune confidence with
  `--sweep-thresholds` on `valid/`, then use it unchanged on the holdout:

  ```bash
  python -m fishdet.cli.evaluate_tiled \
    --checkpoint RUN_DIR/checkpoint_best_competition.ckpt \
    --images BUNDLE/valid --annotations BUNDLE/valid/_annotations.coco.json \
    --tile-size 896 --overlap 224 --sweep-thresholds \
    --output RUN_DIR/tiled_validation.json
  ```

  The tiled trainer's callback scores full-frame validation inputs, so measure
  the tiled inference path this way before choosing a checkpoint.
- CNN downsamplers: their checkpoints need `fishdet.cli.evaluate_cnn_downsample`
  or `fishdet.cli.evaluate_cnn_downsample_two_layer`
  (`--checkpoint ... --dataset BUNDLE --output ...`, add
  `--split final_holdout --confidence-threshold T` for the holdout).

The metric follows the competition rule: one-to-one matching per frame at IoU
0.50 to 0.85, TP/FP/FN pooled across frames, and the mean of the eight F1
values. Confidence only controls which boxes are submitted.

## Licensing

RF-DETR Large code and detection weights are Apache-2.0 according to the
upstream project. Preserve its license and attribution notices when
redistributing. Dataset terms are separate; keep the original supplement
metadata with the bundle and cite the source datasets in publications.
