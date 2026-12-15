"""Evaluate a checkpoint on one annotated COCO split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from fishdet.metrics.competition import IOU_THRESHOLDS, evaluate_records
from fishdet.models.rfdetr_large import load_checkpoint


def _gt_xyxy(annotations: list[dict]) -> np.ndarray:
    boxes = []
    for ann in annotations:
        x, y, width, height = ann["bbox"]
        boxes.append([x, y, x + width, y + height])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def evaluate(checkpoint: Path, images: Path, annotations: Path,
             confidence_threshold: float) -> dict:
    model = load_checkpoint(checkpoint)
    coco = json.loads(annotations.read_text())
    annotations_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        if not ann.get("iscrowd", 0):
            annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    records = []
    for image_info in coco["images"]:
        image_path = images / image_info["file_name"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        predictions = model.predict(image, threshold=confidence_threshold)
        pred_boxes = np.asarray(predictions.xyxy, dtype=np.float32).reshape(-1, 4)
        records.append((_gt_xyxy(annotations_by_image.get(image_info["id"], [])), pred_boxes))
    result = evaluate_records(records)
    result.update({
        "images": len(records),
        "confidence_threshold": confidence_threshold,
        "iou_thresholds": list(IOU_THRESHOLDS),
        "checkpoint": str(checkpoint),
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--confidence-threshold", type=float,
                        help="Defaults to the threshold saved beside a competition checkpoint")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    confidence_threshold = args.confidence_threshold
    if confidence_threshold is None:
        selection_file = args.checkpoint.parent / "competition_best.json"
        if selection_file.exists():
            confidence_threshold = float(json.loads(selection_file.read_text())["confidence_threshold"])
        else:
            confidence_threshold = 0.25
    result = evaluate(args.checkpoint, args.images, args.annotations, confidence_threshold)
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
