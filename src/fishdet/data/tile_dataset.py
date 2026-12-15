"""Create a tile-trained COCO dataset while keeping validation full-frame."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def _starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    positions = list(range(0, length - tile_size + 1, stride))
    if positions[-1] != length - tile_size:
        positions.append(length - tile_size)
    return positions


def _ownership_edges(starts: list[int], length: int, tile_size: int) -> list[float]:
    ends = [min(start + tile_size, length) for start in starts]
    return [0.0, *[(ends[i] + starts[i + 1]) / 2 for i in range(len(starts) - 1)], float(length)]


def tile_dataset(dataset: Path, output: Path, tile_size: int = 896, overlap: int = 224) -> dict:
    dataset, output = dataset.expanduser().resolve(), output.expanduser().resolve()
    if tile_size < 64 or overlap < 0 or overlap >= tile_size:
        raise ValueError("tile size must be >=64 and overlap must be in [0, tile_size)")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    train_dir = dataset / "train"
    train_coco = json.loads((train_dir / "_annotations.coco.json").read_text())
    anns_by_image: dict[int, list[dict]] = {}
    for ann in train_coco["annotations"]:
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    out_train = output / "train"
    out_images = out_train / "images" / "tiles"
    out_images.mkdir(parents=True, exist_ok=True)
    out_images_rel = "images/tiles"
    images, annotations = [], []
    next_image_id = 0
    next_ann_id = 0

    for source_info in train_coco["images"]:
        # COCO file_name values already include the split-relative "images/"
        # prefix, so join them directly to the split directory.
        source_path = train_dir / source_info["file_name"]
        with Image.open(source_path) as original:
            image = original.convert("RGB")
        width, height = image.size
        x_starts = _starts(width, tile_size, overlap)
        y_starts = _starts(height, tile_size, overlap)
        x_edges = _ownership_edges(x_starts, width, tile_size)
        y_edges = _ownership_edges(y_starts, height, tile_size)
        source_anns = anns_by_image.get(int(source_info["id"]), [])

        for row, top in enumerate(y_starts):
            for col, left in enumerate(x_starts):
                right, bottom = min(left + tile_size, width), min(top + tile_size, height)
                file_name = f"{source_info['id']:07d}_r{row:03d}_c{col:03d}.jpg"
                image.crop((left, top, right, bottom)).save(
                    out_images / file_name, format="JPEG", quality=95, subsampling=0
                )
                next_image_id += 1
                tile_id = next_image_id
                tile_annotations = []
                x_lo, x_hi = x_edges[col], x_edges[col + 1]
                y_lo, y_hi = y_edges[row], y_edges[row + 1]
                for ann in source_anns:
                    x, y, box_w, box_h = map(float, ann["bbox"])
                    center_x, center_y = x + box_w / 2, y + box_h / 2
                    if not (x_lo <= center_x < x_hi and y_lo <= center_y < y_hi):
                        continue
                    x1, y1 = max(x, left), max(y, top)
                    x2, y2 = min(x + box_w, right), min(y + box_h, bottom)
                    if x2 - x1 < 1 or y2 - y1 < 1:
                        continue
                    next_ann_id += 1
                    tile_annotations.append({
                        "id": next_ann_id,
                        "image_id": tile_id,
                        "category_id": int(ann["category_id"]),
                        "bbox": [round(x1 - left, 2), round(y1 - top, 2),
                                 round(x2 - x1, 2), round(y2 - y1, 2)],
                        "area": round((x2 - x1) * (y2 - y1), 2),
                        "iscrowd": int(ann.get("iscrowd", 0)),
                    })
                images.append({
                    "id": tile_id,
                    "file_name": f"{out_images_rel}/{file_name}",
                    "width": right - left,
                    "height": bottom - top,
                    "source_image_id": int(source_info["id"]),
                    "source_file_name": source_info["file_name"],
                    "tile_origin": [left, top],
                    "tile_core": [x_lo, y_lo, x_hi, y_hi],
                })
                annotations.extend(tile_annotations)
    tile_coco = {
        "info": {**train_coco.get("info", {}), "description": "Overlapping tile training set"},
        "licenses": train_coco.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": train_coco["categories"],
    }
    (out_train / "_annotations.coco.json").write_text(json.dumps(tile_coco))
    output.mkdir(parents=True, exist_ok=True)
    (output / "valid").symlink_to(dataset / "valid", target_is_directory=True)
    summary = {
        "source_dataset": str(dataset),
        "tile_size": tile_size,
        "overlap": overlap,
        "train_source_images": len(train_coco["images"]),
        "train_tiles": len(images),
        "train_annotations": len(annotations),
        "validation": "unchanged full-frame split from source dataset",
    }
    (output / "tile_dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Prepared dataset with train/ and valid/ COCO splits")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=896)
    parser.add_argument("--overlap", type=int, default=224)
    args = parser.parse_args()
    try:
        tile_dataset(args.dataset, args.output, args.tile_size, args.overlap)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
