"""Shared split-aware evaluator for the learned-convolution RF-DETR models."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Callable

import torch
from pytorch_lightning import Trainer

from fishdet.methods.competition_metric_callback import CompetitionMetricCallback


def evaluate_cnn_split(
    *,
    checkpoint: Path,
    dataset: Path,
    output: Path,
    build_components: Callable,
    split: str = "valid",
    confidence_threshold: float | None = None,
) -> dict:
    checkpoint = checkpoint.expanduser().resolve()
    dataset = dataset.expanduser().resolve()
    output = output.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    source_split = dataset / ("final_holdout" if split == "final_holdout" else "valid")
    annotations = source_split / "_annotations.coco.json"
    if split not in {"valid", "final_holdout"}:
        raise ValueError("split must be 'valid' or 'final_holdout'")
    if not annotations.is_file():
        raise FileNotFoundError(f"annotations not found: {annotations}")
    if split == "final_holdout" and confidence_threshold is None:
        raise ValueError("final_holdout requires --confidence-threshold selected on internal validation")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    eval_dataset = dataset
    if split == "final_holdout":
        temporary = tempfile.TemporaryDirectory(prefix="fishdet_holdout_")
        eval_dataset = Path(temporary.name) / "dataset"
        eval_dataset.mkdir()
        (eval_dataset / "valid").symlink_to(source_split, target_is_directory=True)
        train_dir = dataset / "train"
        if train_dir.exists():
            (eval_dataset / "train").symlink_to(train_dir, target_is_directory=True)

    try:
        _, _, module, datamodule, _ = build_components(
            eval_dataset, output.parent, epochs=1, batch_size=2,
            grad_accum_steps=1, high_resolution=1408,
        )
        if split == "final_holdout":
            thresholds = (float(confidence_threshold),)
            selection = (
                "fixed confidence threshold selected on internal validation; "
                "no final-holdout tuning"
            )
        elif confidence_threshold is not None:
            thresholds = (float(confidence_threshold),)
            selection = "fixed confidence threshold for independent validation evaluation"
        else:
            thresholds = None
            selection = "competition score; confidence optimized on internal validation"
        callback = CompetitionMetricCallback(
            confidence_thresholds=thresholds,
            save_checkpoint=False,
            report_path=output,
            selection_description=selection,
        )
        trainer = Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=True,
            num_sanity_val_steps=0,
            callbacks=[callback],
            max_epochs=1,
            default_root_dir=str(output.parent),
        )
        trainer.validate(module, datamodule=datamodule, ckpt_path=str(checkpoint))
        result = json.loads(output.read_text())
        result.update({
            "split": split,
            "images": len(json.loads(annotations.read_text()).get("images", [])),
            "checkpoint": str(checkpoint),
        })
        output.write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        if temporary is not None:
            temporary.cleanup()
