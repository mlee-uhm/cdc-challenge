"""Train RF-DETR Large behind a residual two-convolution 1408-to-704 front end."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from rfdetr.training import build_trainer

from fishdet.methods.cnn_downsample import build_components as _build_components
from fishdet.methods.common import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_GRAD_ACCUM_STEPS,
    dataset_manifest_summary,
    early_stopping_callbacks,
    software_versions,
)
from fishdet.methods.competition_metric_callback import CompetitionMetricCallback
from fishdet.models.conv_downsampler import TwoLayerConvDownsampler


def build_components(dataset: Path, output: Path, *, epochs: int = 100,
                     batch_size: int | str = DEFAULT_BATCH_SIZE, grad_accum_steps: int = DEFAULT_GRAD_ACCUM_STEPS,
                     learning_rate: float = 1e-4, seed: int = 42,
                     high_resolution: int = 1408, gradient_checkpointing: bool = False):
    return _build_components(
        dataset, output, epochs=epochs, batch_size=batch_size,
        grad_accum_steps=grad_accum_steps, learning_rate=learning_rate,
        seed=seed, high_resolution=high_resolution,
        gradient_checkpointing=gradient_checkpointing,
        downsampler=TwoLayerConvDownsampler(),
    )


def train(dataset: Path, output: Path, *, epochs: int = 100,
          batch_size: int | str = DEFAULT_BATCH_SIZE, grad_accum_steps: int = DEFAULT_GRAD_ACCUM_STEPS,
          learning_rate: float = 1e-4, seed: int = 42,
          high_resolution: int = 1408, gradient_checkpointing: bool = False,
          early_stopping_patience: int = 0) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("RF-DETR Large training requires a CUDA GPU")
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    _, train_config, module, datamodule, params = build_components(
        dataset, output, epochs=epochs, batch_size=batch_size,
        grad_accum_steps=grad_accum_steps, learning_rate=learning_rate,
        seed=seed, high_resolution=high_resolution,
        gradient_checkpointing=gradient_checkpointing,
    )
    (output / "experiment_config.json").write_text(json.dumps({
        "method": "cnn_downsample_two_layer",
        "model": "RF-DETR Large with residual two-convolution 1408-to-704 input downsampler",
        "gpu": torch.cuda.get_device_name(0),
        "train_parameters": params,
        "input_resolution": high_resolution,
        "detector_resolution": 704,
        "downsampler": {
            "conv1": "Conv2d 3->16, kernel=3, stride=2, padding=1",
            "activation": "GELU",
            "conv2": "Conv2d 16->3, kernel=3, stride=1, padding=1",
            "residual_base": "2x2 average-pooled input",
            "initialization": "zero-initialized final convolution; starts as average pooling",
        },
        "early_stopping_patience": early_stopping_patience,
        "software": software_versions(),
        "dataset_manifest": dataset_manifest_summary(dataset),
        "competition_metric": "mean pooled-count F1 across IoU thresholds 0.50 to 0.85",
    }, indent=2) + "\n")
    callbacks = [
        CompetitionMetricCallback(),
        *early_stopping_callbacks(early_stopping_patience),
    ]
    trainer = build_trainer(train_config, module.model_config, extra_callbacks=callbacks)
    trainer.fit(module, datamodule)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", default=str(DEFAULT_BATCH_SIZE))
    parser.add_argument("--grad-accum-steps", type=int, default=DEFAULT_GRAD_ACCUM_STEPS)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=1408)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="Stop after N epochs without competition-score gain; 0 trains all epochs")
    args = parser.parse_args()
    batch_size: int | str = args.batch_size
    if batch_size != "auto":
        batch_size = int(batch_size)
    train(
        args.dataset, args.output, epochs=args.epochs, batch_size=batch_size,
        grad_accum_steps=args.grad_accum_steps, learning_rate=args.learning_rate,
        seed=args.seed, high_resolution=args.resolution,
        gradient_checkpointing=args.gradient_checkpointing,
        early_stopping_patience=args.early_stopping_patience,
    )


if __name__ == "__main__":
    main()
