"""Build a 50/50 CDC and FishTrack23 training bundle.

The existing CDC bundle is the source of train, internal validation, and final
holdout splits. Only FishTrack23's pre-split training partition is sampled and
added to train; its valid and test partitions are never read. The CDC
validation and final holdout directories are copied unchanged.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def _image_paths(image_dir: Path) -> list[Path]:
    return sorted(path for path in image_dir.rglob("*")
                  if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def _sequence_key(path: Path) -> str:
    """FishTrack23 names are shard_<shard>_<sequence>_<frame>.jpg."""
    parts = path.stem.split("_")
    if len(parts) >= 4 and parts[0] == "shard":
        return "_".join(parts[:3])
    return path.stem.rsplit("_", 1)[0] if "_" in path.stem else path.stem


def _balanced_sample(paths: list[Path], count: int, seed: int) -> list[Path]:
    if len(paths) < count:
        raise ValueError(f"FishTrack23 has {len(paths)} images; need {count} for a 50/50 mix")
    by_sequence: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        by_sequence[_sequence_key(path)].append(path)
    rng = random.Random(seed)
    sequences = sorted(by_sequence)
    rng.shuffle(sequences)
    for group in by_sequence.values():
        rng.shuffle(group)

    # Round-robin over sequences so the sample is not dominated by a few long clips.
    selected: list[Path] = []
    offsets = {sequence: 0 for sequence in sequences}
    while len(selected) < count:
        progressed = False
        for sequence in sequences:
            index = offsets[sequence]
            if index < len(by_sequence[sequence]):
                selected.append(by_sequence[sequence][index])
                offsets[sequence] += 1
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            break
    return selected


def _bbox(record: dict, width: int, height: int) -> list[float] | None:
    raw = record.get("bbox")
    try:
        if isinstance(raw, dict):
            x, y, box_width, box_height = (float(raw[key]) for key in ("x", "y", "width", "height"))
        else:
            x, y, box_width, box_height = map(float, raw)
    except (TypeError, ValueError, KeyError):
        return None
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + box_width), min(float(height), y + box_height)
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]


def _copy_tree(source: Path, destination: Path) -> None:
    if source.exists():
        shutil.copytree(source, destination)


def build_mixture(cdc_bundle: Path, fishtrack_train: Path, output: Path,
                  seed: int = 42) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {output}")
    cdc_train_json = cdc_bundle / "train" / "_annotations.coco.json"
    fishtrack_annotations = fishtrack_train / "annotations.json"
    fishtrack_images = fishtrack_train / "images"
    for path in (cdc_train_json, fishtrack_annotations, fishtrack_images):
        if not path.exists():
            raise FileNotFoundError(f"Required input is missing: {path}")

    cdc = json.loads(cdc_train_json.read_text())
    cdc_images = cdc.get("images", [])
    if not cdc_images:
        raise ValueError(f"No CDC training images found in {cdc_train_json}")
    for image in cdc_images:
        if not (cdc_bundle / "train" / image["file_name"]).is_file():
            raise FileNotFoundError(f"CDC image is missing: {image['file_name']}")

    fish_records = json.loads(fishtrack_annotations.read_text())
    if not isinstance(fish_records, list):
        raise ValueError(f"Expected a list of FishTrack23 annotations in {fishtrack_annotations}")
    class_ids = {record.get("class_id") for record in fish_records}
    if class_ids != {0}:
        raise ValueError(f"Expected FishTrack23's single fish class_id 0; found {sorted(map(str, class_ids))}")
    by_name: dict[str, list[dict]] = defaultdict(list)
    for record in fish_records:
        by_name[str(record["image"])].append(record)

    fish_paths = _image_paths(fishtrack_images)
    sampled = _balanced_sample(fish_paths, len(cdc_images), seed)

    output.mkdir(parents=True, exist_ok=True)
    train_dir = output / "train"
    train_image_dir = train_dir / "images"
    train_image_dir.mkdir(parents=True)
    # Copy the CDC training images and retain their existing names/provenance.
    for image in cdc_images:
        rel = Path(image["file_name"])
        destination = train_dir / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cdc_bundle / "train" / rel, destination)

    images = []
    annotations = []
    cdc_id_map = {}
    next_image_id = 1
    next_annotation_id = 1
    for image in cdc_images:
        new_image = dict(image)
        old_id = image["id"]
        new_image["id"] = next_image_id
        cdc_id_map[old_id] = next_image_id
        images.append(new_image)
        next_image_id += 1
    for annotation in cdc.get("annotations", []):
        new_annotation = dict(annotation)
        new_annotation["id"] = next_annotation_id
        new_annotation["image_id"] = cdc_id_map[annotation["image_id"]]
        annotations.append(new_annotation)
        next_annotation_id += 1

    fish_records_written = 0
    for source_path in sampled:
        relative = source_path.relative_to(fishtrack_images)
        rel_name = (Path("images") / "fishtrack23" / relative).as_posix()
        destination = train_dir / rel_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination)
        with Image.open(source_path) as image:
            width, height = image.size
        image_id = next_image_id
        next_image_id += 1
        images.append({
            "id": image_id,
            "file_name": rel_name,
            "width": width,
            "height": height,
            "source": "fishtrack23_train",
            "source_sequence": _sequence_key(source_path),
        })
        for record in by_name.get(source_path.name, []):
            box = _bbox(record, width, height)
            if box is None:
                continue
            annotations.append({
                "id": next_annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": box,
                "area": round(box[2] * box[3], 2),
                "iscrowd": 0,
                "track_id": record.get("track_id"),
                "interpolated": bool(record.get("interpolated", False)),
            })
            next_annotation_id += 1
            fish_records_written += 1

    payload = {
        "info": {"description": "50/50 CDC and FishTrack23 fish detection training set"},
        "licenses": cdc.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "fish", "supercategory": "animal"}],
    }
    (train_dir / "_annotations.coco.json").write_text(json.dumps(payload))

    # Keep CDC evaluation splits byte-for-byte unchanged.
    _copy_tree(cdc_bundle / "valid", output / "valid")
    _copy_tree(cdc_bundle / "final_holdout", output / "final_holdout")
    for filename in ("DATA_SOURCES.md", "dataset_manifest.json"):
        source = cdc_bundle / filename
        if source.is_file():
            shutil.copy2(source, output / filename)

    summary = {
        "description": "CDC training data plus an equal number of FishTrack23 train images",
        "seed": seed,
        "sampling": "sequence round-robin; no replacement",
        "train": {
            "cdc_images": len(cdc_images),
            "fishtrack23_images": len(sampled),
            "images": len(images),
            "annotations": len(annotations),
            "fishtrack23_annotations": fish_records_written,
        },
        "validation": "copied unchanged from the CDC bundle",
        "final_holdout": "copied unchanged from the CDC bundle; never used for training or tuning",
        "fishtrack23_source": str(fishtrack_train.resolve()),
    }
    (output / "mixture_manifest.json").write_text(json.dumps(summary, indent=2))
    (output / "DATA_SOURCES.md").write_text(
        "# Data sources\n\n"
        "- `train/`: all images from the existing CDC training split plus an equal-sized, "
        "sequence-balanced sample from FishTrack23 `train/`.\n"
        "- `valid/`: unchanged internal CDC validation split.\n"
        "- `final_holdout/`: unchanged official CDC holdout; never use for training or tuning.\n\n"
        "FishTrack23 `valid/` and `test/` were not read. FishTrack23 annotations use class_id 0, "
        "mapped to the single `fish` class. See `mixture_manifest.json` for seed and counts.\n"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cdc-bundle", type=Path, required=True,
                        help="Existing bundle with train/, valid/, and final_holdout/ splits")
    parser.add_argument("--fishtrack-train", type=Path, required=True,
                        help="FishTrack23 split train/ directory containing images/ and annotations.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        result = build_mixture(args.cdc_bundle, args.fishtrack_train, args.output, args.seed)
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"ERROR: {exc}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
