# CDC Fish Detector

Modular RF-DETR Large experiments for the CDC fish detection challenge. Each
training method belongs in its own module under `src/fishdet/methods/`.

## Retraining with new data (start here)

The steps below are the standard path for every retrain. Older sections further
down describe how the earlier bundles and experiments were made.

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

- `data/train/` plus the public detection/tracking supplement are the training
  pool.
- A deterministic chunk-level portion of those sources becomes
  `training_bundle/valid/` for checkpoint and threshold selection.
- `data/validate/` is the final competition holdout. It is packaged separately
  at `training_bundle/final_holdout/` and must not be used for training or
  tuning.

The bundle also preserves source and chunk names in image paths and metadata.
This allows source-specific mixture experiments later without losing
provenance.

## Repository layout

```text
configs/                 Example paths
src/fishdet/data/        Data conversion and bundle preparation
src/fishdet/metrics/     Competition detection metric
src/fishdet/models/      RF-DETR Large model construction
src/fishdet/methods/     One file per training method and its callbacks
src/fishdet/cli/         Command-line tools
```

The generated `training_bundle/` is excluded from Git. It contains image data;
upload that folder separately to Koa.

## Build the portable dataset bundle

From the repository root:

```bash
PYTHONPATH=src python -m fishdet.data.merge_official_supplement \
  --official-data "/path/to/CDC Challenge/data" \
  --supplement "/path/to/CDC Challenge/detection_tracking supplement" \
  --output training_bundle \
  --validation-fraction 0.1 \
  --seed 42
```

The resulting bundle is self-contained: it copies images and writes COCO
annotations, so the paths remain valid after transfer. Its layout is:

```text
training_bundle/
  train/                 official training + supplemental chunks for training
  valid/                 internal validation, held out by chunk
  final_holdout/         official competition validate split; never train on it
  dataset_manifest.json  exact source groups and split counts
  DATA_SOURCES.md        split and provenance notes
  source_metadata/       original supplement README and manifest
```

The script refuses to overwrite a non-empty output folder. Use a new output
path when creating a changed split or dataset version.

## Build a 50/50 FishTrack23 mixture

To compare auxiliary data fairly, first build the CDC bundle above. Then use
FishTrack23's existing `train/` partition only. This creates a separate bundle
with the same number of FishTrack23 images as CDC training images, sampled
round-robin across FishTrack23 sequences. The CDC `valid/` and `final_holdout/`
splits are copied unchanged; FishTrack23 `valid/` and `test/` are not read.

```bash
PYTHONPATH=src python -m fishdet.data.mix_fishtrack23 \
  --cdc-bundle training_bundle \
  --fishtrack-train "/path/to/fishtrack23/fishtrack23_split/train" \
  --output training_bundle_50_50 \
  --seed 42
```

The output's `mixture_manifest.json` records the source counts and sampling
seed. Upload `training_bundle_50_50/` to a separate Koa path and use that as
`DATASET_DIR` for the mixture run. Keep using the original `training_bundle/`
for the baseline. Both runs therefore use the same CDC validation and final
holdout. The mixture is a fixed sampled subset of FishTrack23; it does not
claim to train on all FishTrack23 frames.

## Build an equal-count CDC + FishTrack23 + MFT25 mixture

The MFT25 strict release can be supplied as its downloaded ZIP directory or
as an extracted shard. The builder keeps all CDC training images, samples an
equal number of images from FishTrack23 and MFT25, and copies the CDC `valid/`
and `final_holdout/` splits unchanged. It samples FishTrack23 and MFT25 across
their source sequences. For MFT25 it selects one canonical 30 FPS timeline
entry per original source frame within each chunk, to avoid sampling duplicate
copies created by 25-to-30 FPS resampling. Interpolated MFT25 boxes are retained
and counted in the manifest.

```bash
PYTHONPATH=src python -m fishdet.data.mix_three_sources \
  --cdc-bundle training_bundle \
  --fishtrack-train "/path/to/fishtrack23/fishtrack23_split/train" \
  --mft25-strict "/path/to/MFT25/strict" \
  --output training_bundle_33_33_33 \
  --seed 42
```

The resulting `mixture_manifest.json` records the actual counts, sources,
sampling rules, and number of interpolated MFT25 annotations. The MFT25 strict
release README and license should be preserved with the source files; the
builder copies the Apache-2.0 license into `source_metadata/` if it is next to
the strict directory or inside it. This builder uses MFT25's strict image
chunks, not the label-only `per_fish/` trajectory-forecasting release.
Upload the new output bundle to a distinct Koa path and train with that path as
`DATASET_DIR`; do not overwrite the CDC-only or 50/50 bundles.

## Transfer to Koa

Use Koa's Globus collection, **UH Koa Collection**, for the transfer when
available. Copy `training_bundle/` to a clearly named directory such as
`~/koa_scratch/cdc_fish/training_bundle/`. You can also use `rsync` through
Koa's data transfer node if SSH/MFA is configured:

```bash
rsync -avP --checksum training_bundle/ \
  YOUR_USERNAME@koa-dtn.its.hawaii.edu:~/koa_scratch/cdc_fish/training_bundle/
```

Koa home is limited to 50 GB. Scratch is intended for active work and files may
be purged after 90 days without modification, so keep a persistent copy of the
raw data and bundle elsewhere. See the Koa
[storage guide](https://uhawaii.atlassian.net/wiki/spaces/HPC/pages/1112604696/Storage%2BSystems)
and [transfer guide](https://uhawaii.atlassian.net/wiki/spaces/HPC/pages/9339424/Transferring%2BData).

## Install on Koa

Install a PyTorch build compatible with the available CUDA driver, then:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Train the full-image baseline

```bash
python -m fishdet.methods.full_image \
  --dataset ~/koa_scratch/cdc_fish/training_bundle \
  --output ~/koa_scratch/cdc_fish/outputs/full_image_rfdetr_large_compmetric \
  --epochs 100 \
  --batch-size auto
```

RF-DETR will use `train/` and internal `valid/`. `final_holdout/` is outside
those split names and is not passed to the trainer. The custom validation
callback sweeps confidence thresholds from 0.05 to 0.95, computes pooled F1 at
IoU 0.50 through 0.85, and saves `checkpoint_best_competition.ckpt` based on
the best mean score. Early stopping on this score is off by default (`--early-stopping-patience N` turns it on). RF-DETR's normal
COCO mAP metrics remain in the logs for reference; they do not control
competition checkpoint selection or early stopping.

The Koa batch file `scripts/train_full_image.slurm` requests one GPU, runs the
baseline for up to 100 epochs, and writes checkpoints and logs under Koa
scratch. Before submitting it, make sure the repository, `pyproject.toml`,
`src/fishdet/`, and the Slurm file are on Koa, and that `.venv` in the
repository contains the installed project. Submit and monitor with:

```bash
sbatch scripts/train_full_image.slurm
squeue --me
tail -f full_image-JOBID.out
```

## Evaluate the official holdout

Choose the checkpoint and confidence threshold using internal validation
first. Then run the final evaluation once:

```bash
python -m fishdet.cli.evaluate \
  --checkpoint ~/koa_scratch/cdc_fish/outputs/full_image_rfdetr_large_compmetric/checkpoint_best_competition.ckpt \
  --images ~/koa_scratch/cdc_fish/training_bundle/final_holdout \
  --annotations ~/koa_scratch/cdc_fish/training_bundle/final_holdout/_annotations.coco.json \
  --confidence-threshold 0.25
```

The metric follows the supplied competition rule: one-to-one matching per
frame at IoU thresholds 0.50 through 0.85, pool TP/FP/FN across frames, then
average the eight F1 values. Confidence controls which boxes are submitted;
the score itself does not use confidence values.

The checkpoint's confidence threshold is recorded in
`competition_best.json`. Use that threshold for final-holdout evaluation; do
not sweep confidence or NMS settings on the holdout.

For a fixed-threshold comparison of the current candidate table, sync the
project updates to Koa and submit the batch evaluator after the candidate list
and all internal-validation thresholds are frozen:

```bash
sbatch scripts/evaluate_final_holdout.slurm
```

This evaluates the listed checkpoints once on the 340-image CDC holdout and
writes one JSON result per model or inference path under its output directory.
It refuses to start if a listed checkpoint is missing or if a result file
already exists. The CNN evaluators accept `--split final_holdout` and require a
fixed confidence threshold; the tiled evaluator also receives fixed tile and
NMS settings. Do not use these results to tune or select checkpoints.

## Small-fish experiments

Run the standard 704-pixel full-image baseline first. Then compare the
896-pixel full-image method, which reduces downsampling while keeping the same
frames, and the tiled method, which trains on overlapping 896-pixel crops.
The tiled dataset keeps the original full-frame `valid/` split so checkpoint
selection still uses the competition metric on complete images.

Build the tiled training set on Koa (the validation images remain linked to the
original bundle, so keep both folders in place):

```bash
python -m fishdet.data.tile_dataset \
  --dataset ~/koa_scratch/cdc_fish/training_bundle \
  --output ~/koa_scratch/cdc_fish/training_bundle_tiled \
  --tile-size 896 --overlap 224
```

Train the higher-resolution full-frame variant:

```bash
python -m fishdet.methods.full_image_highres \
  --dataset ~/koa_scratch/cdc_fish/training_bundle \
  --output ~/koa_scratch/cdc_fish/outputs/full_image_rfdetr_large_896 \
  --resolution 896 --batch-size auto
```

From a login node, submit it with the reusable Slurm script:

```bash
sbatch --export=ALL,TRAIN_MODULE=fishdet.methods.full_image_highres,EXPERIMENT_NAME=full_image_rfdetr_large_896,DATASET_DIR=$HOME/koa_scratch/cdc_fish/training_bundle scripts/train_rfdetr_experiment.slurm
```

Train on tiles:

```bash
python -m fishdet.methods.tiled \
  --dataset ~/koa_scratch/cdc_fish/training_bundle_tiled \
  --output ~/koa_scratch/cdc_fish/outputs/tiled_rfdetr_large_896 \
  --resolution 896 --batch-size auto
```

Submit the tiled method after building its dataset:

```bash
sbatch --export=ALL,TRAIN_MODULE=fishdet.methods.tiled,EXPERIMENT_NAME=tiled_rfdetr_large_896,DATASET_DIR=$HOME/koa_scratch/cdc_fish/training_bundle_tiled scripts/train_rfdetr_experiment.slurm
```

Evaluate tiled inference on internal validation and tune both confidence and
NMS through validation only:

```bash
python -m fishdet.cli.evaluate_tiled \
  --checkpoint ~/koa_scratch/cdc_fish/outputs/tiled_rfdetr_large_896/checkpoint_best_competition.ckpt \
  --images ~/koa_scratch/cdc_fish/training_bundle/valid \
  --annotations ~/koa_scratch/cdc_fish/training_bundle/valid/_annotations.coco.json \
  --tile-size 896 --overlap 224 --sweep-thresholds \
  --output ~/koa_scratch/cdc_fish/outputs/tiled_rfdetr_large_896/tiled_validation.json
```

`evaluate_tiled` maps tile detections to full-frame coordinates and suppresses
overlap duplicates before scoring. The selected confidence threshold is tuned
on internal validation; use it without further tuning on the final holdout.
The tiled trainer's checkpoint callback currently evaluates full-frame
validation inputs. Use `evaluate_tiled --sweep-thresholds` on internal
validation to measure the actual tiled inference path before deciding which
checkpoint to carry forward.
Upscaling an entire image with a generic CNN is not the first experiment here:
it cannot restore fine details removed by downsampling and can add artificial
texture. Tiling preserves the recorded detail, while the 896-pixel model tests
whether a larger input alone is enough.

## Learned convolutional downsampling experiment

This method is an input front end, not a detection head. It loads full images
at 1408×1408, applies a trainable stride-2 convolution initialized as a simple
2×2 average, and feeds the resulting 704×704 tensor into RF-DETR Large. The
convolution is trained jointly with RF-DETR using the competition metric for
validation checkpoint selection.

Train it on the original full-image bundle:

```bash
python -m fishdet.methods.cnn_downsample \
  --dataset ~/koa_scratch/cdc_fish/training_bundle \
  --output ~/koa_scratch/cdc_fish/outputs/cnn_downsample_rfdetr_large \
  --resolution 1408 --batch-size auto
```

With the reusable Slurm script (or your renamed copy):

```bash
sbatch --export=ALL,TRAIN_MODULE=fishdet.methods.cnn_downsample,EXPERIMENT_NAME=cnn_downsample_rfdetr_large,DATASET_DIR=/home/mlee31/koa_scratch/cdc_fish/training_bundle,OUTPUT_DIR=/home/mlee31/koa_scratch/cdc_fish/outputs/cnn_downsample_rfdetr_large,RESOLUTION=1408 scripts/train_rfdetr_experiment.slurm
```

Evaluate its special `.ckpt` on full-frame internal validation with the
matching learned downsampler:

```bash
python -m fishdet.cli.evaluate_cnn_downsample \
  --checkpoint ~/koa_scratch/cdc_fish/outputs/cnn_downsample_rfdetr_large/checkpoint_best_competition.ckpt \
  --dataset ~/koa_scratch/cdc_fish/training_bundle \
  --output ~/koa_scratch/cdc_fish/outputs/cnn_downsample_rfdetr_large/competition_validation.json
```

The convolutional checkpoint requires this custom evaluator; use the
`evaluate_cnn_downsample` command rather than the regular RF-DETR evaluator.

## Two-layer residual convolutional downsampling experiment

This variant uses a 3-to-16 channel, stride-2 convolution, GELU, and a
16-to-3 channel convolution to predict a correction to 2×2 average-pooled RGB.
The final convolution starts at zero, so the preprocessing output initially
matches the average-pooled image. RF-DETR Large still receives a 704×704,
three-channel tensor. Train on the same `training_bundle/` used for the
single-layer downsampler so the architecture is the main experimental change.

From the repository root on Koa:

```bash
sbatch --export=ALL,TRAIN_MODULE=fishdet.methods.cnn_downsample_two_layer,EXPERIMENT_NAME=cnn_downsample_two_layer_rfdetr_large,DATASET_DIR=/home/mlee31/koa_scratch/cdc_fish/training_bundle,OUTPUT_DIR=/home/mlee31/koa_scratch/cdc_fish/outputs/cnn_downsample_two_layer_rfdetr_large,RESOLUTION=1408 scripts/train_rfdetr_experiment.slurm
```

If the script was renamed on Koa, use that filename in place of
`train_rfdetr_experiment.slurm`. The reusable script sets the seed to 42, the
learning rate to `1e-4`, and gradient accumulation to 2; it currently requests
automatic batch sizing. Its best competition checkpoint and
`experiment_config.json` will be saved in the output directory.

Evaluate the best checkpoint on the unchanged CDC internal validation split:

```bash
python -m fishdet.cli.evaluate_cnn_downsample_two_layer \
  --checkpoint /home/mlee31/koa_scratch/cdc_fish/outputs/cnn_downsample_two_layer_rfdetr_large/checkpoint_best_competition.ckpt \
  --dataset /home/mlee31/koa_scratch/cdc_fish/training_bundle \
  --output /home/mlee31/koa_scratch/cdc_fish/outputs/cnn_downsample_two_layer_rfdetr_large/competition_validation.json
```

## Licensing

RF-DETR Large code and detection weights are Apache-2.0 according to the
upstream project. Preserve its license and attribution notices when
redistributing. Dataset terms are separate; keep the original supplement
metadata with the bundle and cite the source datasets in publications.
