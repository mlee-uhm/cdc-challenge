"""Evaluate the two-convolution RF-DETR checkpoint on internal validation."""

from __future__ import annotations

import argparse
from pathlib import Path

from fishdet.methods.cnn_downsample_two_layer import build_components
from fishdet.cli._evaluate_cnn_split import evaluate_cnn_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="checkpoint_best_competition.ckpt from two-layer training")
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Dataset bundle with train/, valid/, and optionally final_holdout/ splits")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "final_holdout"), default="valid")
    parser.add_argument("--confidence-threshold", type=float,
                        help="Fixed threshold; required for final_holdout")
    args = parser.parse_args()
    try:
        result = evaluate_cnn_split(
            checkpoint=args.checkpoint,
            dataset=args.dataset,
            output=args.output,
            build_components=build_components,
            split=args.split,
            confidence_threshold=args.confidence_threshold,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Competition {args.split} result saved to {args.output}: {result['score']:.6f}")


if __name__ == "__main__":
    main()
