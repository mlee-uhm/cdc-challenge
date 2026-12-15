"""Shared helpers for the training methods."""

from __future__ import annotations

import json
import platform
from importlib import metadata
from pathlib import Path

from pytorch_lightning.callbacks import Callback, EarlyStopping


# Training settings shared by every ablation so that only the architecture /
# input pipeline differs between runs. Methods apply these on top of their
# own TrainConfig parameters.
SHARED_TRAIN_SETTINGS = {
    "use_ema": False,           # the CNN-downsampler methods train without EMA
    "multi_scale": "off",       # fixed input size per method
    "augmentation_backend": "cpu",
    # rfdetr's default "auto" picks bf16 on Ampere+ GPUs and fp16 on older ones,
    # so precision silently varied with the GPU a job landed on. fp16 works on
    # every Koa GPU and matches what the pre-Ampere runs already used.
    "amp_dtype": "fp16",
}
DEFAULT_BATCH_SIZE = 4          # micro-batch; fixed, not "auto", so it does not vary by GPU
DEFAULT_GRAD_ACCUM_STEPS = 4    # effective batch 16 for every method


def early_stopping_callbacks(patience: int) -> list[Callback]:
    """Early stopping on the competition score; ``patience <= 0`` disables it."""
    if patience <= 0:
        return []
    return [EarlyStopping(monitor="val/cdc_score", mode="max", patience=patience,
                          min_delta=0.001, check_on_train_epoch_end=False)]


def software_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("rfdetr", "torch", "torchvision", "pytorch_lightning", "numpy"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def dataset_manifest_summary(dataset: Path) -> dict | None:
    """Record which bundle a run trained on, so retrains on new data stay traceable."""
    manifest_path = Path(dataset).expanduser() / "dataset_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    return {
        "path": str(manifest_path.resolve()),
        "created_utc": manifest.get("created_utc"),
        "sources": manifest.get("sources"),
        "splits": {name: {k: v for k, v in split.items() if k in ("images", "annotations")}
                   for name, split in manifest.get("splits", {}).items()},
    }
