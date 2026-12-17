"""Draw a full-frame model's predicted boxes (and the ground truth) on a few images.

For viewing only: writes PNGs to --output and never touches final_holdout.json.
Works for full_image, full_image_highres and tiled runs (all use full-frame inference).

Ground truth is green; predictions are red with their confidence.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fishdet.cli.evaluate import _gt_xyxy
from fishdet.metrics.competition import evaluate_records
from fishdet.models.rfdetr_large import load_checkpoint

GT_COLOR = (0, 220, 0)
PRED_COLOR = (255, 40, 40)


def _pick_images(coco: dict, names: list[str] | None, count: int, seed: int) -> list[dict]:
    images = coco["images"]
    if names:
        by_name = {Path(info["file_name"]).name: info for info in images}
        missing = [name for name in names if Path(name).name not in by_name]
        if missing:
            raise SystemExit(f"not in the annotation file: {', '.join(missing)}")
        return [by_name[Path(name).name] for name in names]
    return random.Random(seed).sample(images, min(count, len(images)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Training output folder with checkpoint_best_competition.ckpt")
    parser.add_argument("--split-dir", type=Path, required=True,
                        help="Folder with _annotations.coco.json, e.g. <bundle>/final_holdout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", nargs="*", help="File names to draw; default is a random sample")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence-threshold", type=float,
                        help="Defaults to the run's threshold from competition_best.json")
    args = parser.parse_args()

    checkpoint = args.run_dir / "checkpoint_best_competition.ckpt"
    threshold = args.confidence_threshold
    if threshold is None:
        threshold = float(json.loads((args.run_dir / "competition_best.json").read_text())["confidence_threshold"])
    coco = json.loads((args.split_dir / "_annotations.coco.json").read_text())
    gt_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        if not ann.get("iscrowd", 0):
            gt_by_image.setdefault(ann["image_id"], []).append(ann)

    model = load_checkpoint(checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    for info in _pick_images(coco, args.images, args.count, args.seed):
        with Image.open(args.split_dir / info["file_name"]) as source:
            image = source.convert("RGB")
        detections = model.predict(image, threshold=threshold)
        boxes = np.asarray(detections.xyxy, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(detections.confidence, dtype=np.float32).reshape(-1)
        gt = _gt_xyxy(gt_by_image.get(info["id"], []))
        score = evaluate_records([(gt, boxes)])["score"]

        width = max(2, round(max(image.size) / 600))
        draw = ImageDraw.Draw(image)
        try:
            font = ImageFont.load_default(size=max(12, 8 * width))
        except TypeError:  # Pillow < 10.1
            font = ImageFont.load_default()
        for box in gt:
            draw.rectangle(box.tolist(), outline=GT_COLOR, width=width)
        for box, conf in zip(boxes, scores):
            draw.rectangle(box.tolist(), outline=PRED_COLOR, width=width)
            draw.text((box[0] + width, box[1] + width), f"{conf:.2f}", fill=PRED_COLOR, font=font)
        name = Path(info["file_name"]).stem
        out = args.output / f"{name}.png"
        image.save(out)
        print(f"{out}  truth={len(gt)}  predicted={len(boxes)}  image score={score:.3f}")
    print(f"Threshold {threshold}. Green = ground truth, red = prediction.")


if __name__ == "__main__":
    main()
