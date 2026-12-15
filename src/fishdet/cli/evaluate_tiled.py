"""Evaluate RF-DETR with overlapping-tile inference and competition scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from fishdet.cli.evaluate import _gt_xyxy
from fishdet.metrics.competition import evaluate_records
from fishdet.models.rfdetr_large import load_checkpoint


def _starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    positions = list(range(0, length - tile_size + 1, stride))
    if positions[-1] != length - tile_size:
        positions.append(length - tile_size)
    return positions


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    if not len(boxes):
        return np.empty(0, dtype=np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = np.argsort(scores)[::-1]
    kept = []
    while len(order):
        current = int(order[0])
        kept.append(current)
        if len(order) == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(x1[current], x1[rest])
        iy1 = np.maximum(y1[current], y1[rest])
        ix2 = np.minimum(x2[current], x2[rest])
        iy2 = np.minimum(y2[current], y2[rest])
        inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
        union = areas[current] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= threshold]
    return np.asarray(kept, dtype=np.int64)


def _tile_predictions(model, image: Image.Image, tile_size: int, overlap: int):
    width, height = image.size
    boxes, scores = [], []
    for top in _starts(height, tile_size, overlap):
        for left in _starts(width, tile_size, overlap):
            tile = image.crop((left, top, min(left + tile_size, width), min(top + tile_size, height)))
            detections = model.predict(tile, threshold=0.01)
            local_boxes = np.asarray(detections.xyxy, dtype=np.float32).reshape(-1, 4)
            local_scores = np.asarray(detections.confidence, dtype=np.float32).reshape(-1)
            if len(local_boxes):
                local_boxes[:, [0, 2]] += left
                local_boxes[:, [1, 3]] += top
                boxes.append(local_boxes)
                scores.append(local_scores)
    if not boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32)
    return np.concatenate(boxes), np.concatenate(scores)


def evaluate_tiled(checkpoint: Path, images: Path, annotations: Path, *,
                   tile_size: int = 896, overlap: int = 224, nms_iou: float = 0.5,
                   confidence_threshold: float | None = None, sweep_thresholds: bool = False) -> dict:
    model = load_checkpoint(checkpoint)
    coco = json.loads(annotations.read_text())
    annotations_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        if not ann.get("iscrowd", 0):
            annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    confidences = tuple(round(value, 2) for value in np.arange(0.05, 1.0, 0.05))
    candidates = confidences if sweep_thresholds else (
        0.25 if confidence_threshold is None else confidence_threshold,
    )
    predictions_by_image = []
    ground_truth_by_image = []
    for image_info in coco["images"]:
        with Image.open(images / image_info["file_name"]) as source:
            image = source.convert("RGB")
        boxes, scores = _tile_predictions(model, image, tile_size, overlap)
        predictions_by_image.append((boxes, scores))
        ground_truth_by_image.append(_gt_xyxy(annotations_by_image.get(image_info["id"], [])))

    results = []
    for confidence in candidates:
        records = []
        for gt_boxes, (boxes, scores) in zip(ground_truth_by_image, predictions_by_image):
            keep = scores >= confidence
            boxes, scores = boxes[keep], scores[keep]
            retained = _nms(boxes, scores, nms_iou)
            records.append((gt_boxes, boxes[retained]))
        result = evaluate_records(records)
        results.append({
            "confidence_threshold": float(confidence),
            "score": result["score"],
            "f1_by_iou": result["f1_by_iou"],
        })
    best = max(results, key=lambda item: (item["score"], item["confidence_threshold"]))
    return {
        "checkpoint": str(checkpoint),
        "images": len(ground_truth_by_image),
        "tile_size": tile_size,
        "overlap": overlap,
        "nms_iou": nms_iou,
        "confidence_sweep": sweep_thresholds,
        "selected": best,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=896)
    parser.add_argument("--overlap", type=int, default=224)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--confidence-threshold", type=float)
    parser.add_argument("--sweep-thresholds", action="store_true",
                        help="Tune on internal validation only; do not use on final holdout")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.sweep_thresholds and args.confidence_threshold is not None:
        parser.error("use either --sweep-thresholds or --confidence-threshold")
    if args.tile_size <= 0 or not 0 <= args.overlap < args.tile_size:
        parser.error("require tile-size > 0 and overlap in [0, tile-size)")
    try:
        result = evaluate_tiled(
            args.checkpoint, args.images, args.annotations,
            tile_size=args.tile_size, overlap=args.overlap, nms_iou=args.nms_iou,
            confidence_threshold=args.confidence_threshold,
            sweep_thresholds=args.sweep_thresholds,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
