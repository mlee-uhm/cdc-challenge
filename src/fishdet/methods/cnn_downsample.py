"""Train RF-DETR Large behind a learned convolutional 1408-to-704 resizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from rfdetr.config import RFDETRLargeConfig, TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
from rfdetr.training.auto_batch import resolve_auto_batch_config
from rfdetr.utilities.tensors import NestedTensor

from fishdet.methods.common import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_GRAD_ACCUM_STEPS,
    SHARED_TRAIN_SETTINGS,
    dataset_manifest_summary,
    early_stopping_callbacks,
    software_versions,
)
from fishdet.methods.competition_metric_callback import CompetitionMetricCallback
from fishdet.models.conv_downsampler import ConvDownsampler


class CNNDownsampleModule(RFDETRModelModule):
    """RF-DETR training module that jointly trains a convolutional input resizer."""

    def __init__(self, model_config, train_config, downsampler: torch.nn.Module | None = None) -> None:
        super().__init__(model_config, train_config)
        self.model.add_module("input_downsampler", downsampler or ConvDownsampler())

    def _transform_batch(self, batch):
        samples, targets = batch
        downsampled = self.model.input_downsampler(samples.tensors)
        mask = samples.mask
        if mask is not None:
            mask = F.interpolate(
                mask.unsqueeze(1).float(), size=(704, 704), mode="nearest"
            ).squeeze(1).bool()
        return NestedTensor(downsampled, mask, no_padding=samples.no_padding), targets

    def training_step(self, batch, batch_idx):
        return super().training_step(self._transform_batch(batch), batch_idx)

    def validation_step(self, batch, batch_idx):
        return super().validation_step(self._transform_batch(batch), batch_idx)

    def test_step(self, batch, batch_idx):
        return super().test_step(self._transform_batch(batch), batch_idx)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        return super().predict_step(self._transform_batch(batch), batch_idx, dataloader_idx)


def build_components(dataset: Path, output: Path, *, epochs: int = 100,
                     batch_size: int | str = DEFAULT_BATCH_SIZE, grad_accum_steps: int = DEFAULT_GRAD_ACCUM_STEPS,
                     learning_rate: float = 1e-4, seed: int = 42,
                     high_resolution: int = 1408, gradient_checkpointing: bool = False,
                     downsampler: torch.nn.Module | None = None):
    if high_resolution != 1408:
        raise ValueError("Current convolutional downsampler is configured for 1408 -> 704 pixels")
    model_config = RFDETRLargeConfig(
        num_classes=1,
        resolution=704,
        gradient_checkpointing=gradient_checkpointing,
    )
    data_config = RFDETRLargeConfig(num_classes=1, resolution=high_resolution)
    params = {
        "dataset_dir": str(dataset.expanduser().resolve()),
        "output_dir": str(output.expanduser().resolve()),
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "lr": learning_rate,
        "seed": seed,
        "early_stopping": False,
        "eval_base_model": True,
        "best_model_metric": "map",
        "eval_interval": 1,
        "run_test": False,
        **SHARED_TRAIN_SETTINGS,
    }
    train_config = TrainConfig(**params)
    module = CNNDownsampleModule(model_config, train_config, downsampler=downsampler)
    if train_config.batch_size == "auto":
        device = torch.device("cuda", torch.cuda.current_device())
        module.model.to(device)
        auto_batch = resolve_auto_batch_config(
            model_context=SimpleNamespace(device=device, model=module.model),
            model_config=model_config,
            train_config=train_config,
        )
        train_config.batch_size = auto_batch.safe_micro_batch
        train_config.grad_accum_steps = auto_batch.recommended_grad_accum_steps
        params["batch_size"] = train_config.batch_size
        params["grad_accum_steps"] = train_config.grad_accum_steps
    datamodule = RFDETRDataModule(data_config, train_config)
    return model_config, train_config, module, datamodule, params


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
        "method": "cnn_downsample",
        "model": "RF-DETR Large with learned Conv2d 1408-to-704 input downsampler",
        "gpu": torch.cuda.get_device_name(0),
        "train_parameters": params,
        "input_resolution": high_resolution,
        "detector_resolution": 704,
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
    parser.add_argument("--resolution", type=int, default=1408,
                        help="High-resolution image size before the learned stride-2 convolution")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="Stop after N epochs without competition-score gain; 0 trains all epochs")
    args = parser.parse_args()
    batch_size: int | str = args.batch_size
    if batch_size != "auto":
        batch_size = int(batch_size)
    train(args.dataset, args.output, epochs=args.epochs, batch_size=batch_size,
          grad_accum_steps=args.grad_accum_steps, learning_rate=args.learning_rate,
          seed=args.seed, high_resolution=args.resolution,
          gradient_checkpointing=args.gradient_checkpointing,
          early_stopping_patience=args.early_stopping_patience)


if __name__ == "__main__":
    main()
