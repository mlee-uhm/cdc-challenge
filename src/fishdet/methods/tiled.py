"""Train RF-DETR Large on overlapping crops for better small-fish detail."""

from __future__ import annotations

import argparse
from pathlib import Path

from fishdet.methods.common import DEFAULT_BATCH_SIZE, DEFAULT_GRAD_ACCUM_STEPS
from fishdet.methods.full_image import train as train_full_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Dataset made by fishdet.data.tile_dataset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", default=str(DEFAULT_BATCH_SIZE))
    parser.add_argument("--grad-accum-steps", type=int, default=DEFAULT_GRAD_ACCUM_STEPS)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=896)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="Stop after N epochs without competition-score gain; 0 trains all epochs")
    args = parser.parse_args()
    batch_size: int | str = args.batch_size
    if batch_size != "auto":
        batch_size = int(batch_size)
    train_full_image(
        args.dataset,
        args.output,
        epochs=args.epochs,
        batch_size=batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
        resolution=args.resolution,
        gradient_checkpointing=args.gradient_checkpointing,
        method_name="tiled_rfdetr_large",
        early_stopping_patience=args.early_stopping_patience,
    )


if __name__ == "__main__":
    main()
