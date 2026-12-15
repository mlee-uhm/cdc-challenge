"""Full-image RF-DETR Large fine-tuning baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from rfdetr.config import RFDETRLargeConfig, TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
from rfdetr.training.auto_batch import resolve_auto_batch_config

from fishdet.methods.common import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_GRAD_ACCUM_STEPS,
    SHARED_TRAIN_SETTINGS,
    dataset_manifest_summary,
    early_stopping_callbacks,
    software_versions,
)
from fishdet.methods.competition_metric_callback import CompetitionMetricCallback


def train(dataset: Path, output: Path, *, epochs: int = 100,
          batch_size: int | str = DEFAULT_BATCH_SIZE, grad_accum_steps: int = DEFAULT_GRAD_ACCUM_STEPS,
          learning_rate: float = 1e-4, seed: int = 42,
          gradient_checkpointing: bool = False, resolution: int = 704,
          method_name: str = "full_image",
          early_stopping_patience: int = 0) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("RF-DETR Large training requires a CUDA GPU")
    output.mkdir(parents=True, exist_ok=True)
    params = {
        "dataset_dir": str(dataset.resolve()),
        "output_dir": str(output.resolve()),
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
    model_config = RFDETRLargeConfig(
        num_classes=1,
        gradient_checkpointing=gradient_checkpointing,
        resolution=resolution,
    )
    train_config = TrainConfig(**params)
    module = RFDETRModelModule(model_config, train_config)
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
    (output / "experiment_config.json").write_text(json.dumps({
        "method": method_name,
        "model": "RF-DETR Large",
        "gpu": torch.cuda.get_device_name(0),
        "train_parameters": params,
        "resolution": resolution,
        "early_stopping_patience": early_stopping_patience,
        "software": software_versions(),
        "dataset_manifest": dataset_manifest_summary(dataset),
        "competition_metric": "mean pooled-count F1 across IoU thresholds 0.50 to 0.85",
        "confidence_thresholds": list(CompetitionMetricCallback().confidence_thresholds),
    }, indent=2))
    datamodule = RFDETRDataModule(model_config, train_config)
    callbacks = [CompetitionMetricCallback(), *early_stopping_callbacks(early_stopping_patience)]
    trainer = build_trainer(train_config, model_config, extra_callbacks=callbacks)
    trainer.fit(module, datamodule)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Prepared dataset containing train/ and valid/ COCO splits")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", default=str(DEFAULT_BATCH_SIZE))
    parser.add_argument("--grad-accum-steps", type=int, default=DEFAULT_GRAD_ACCUM_STEPS)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resolution", type=int, default=704)
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="Stop after N epochs without competition-score gain; 0 trains all epochs")
    args = parser.parse_args()
    batch_size: int | str = args.batch_size
    if batch_size != "auto":
        batch_size = int(batch_size)
    train(args.dataset, args.output, epochs=args.epochs, batch_size=batch_size,
          grad_accum_steps=args.grad_accum_steps, learning_rate=args.learning_rate,
          seed=args.seed, gradient_checkpointing=args.gradient_checkpointing,
          resolution=args.resolution,
          early_stopping_patience=args.early_stopping_patience)


if __name__ == "__main__":
    main()
