"""Combine the challenge training sources into train/valid COCO datasets.

All source images are referenced through directory symlinks; image data is not
copied. Validation is assigned by clip/chunk, so neighboring frames stay in
the same split. The official coco_official/valid split is deliberately unused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def _image_files(directory: Path):
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _box_xywh(record: dict) -> tuple[float, float, float, float]:
    box = record["bbox"]
    if isinstance(box, dict):
        return float(box["x"]), float(box["y"]), float(box["width"]), float(box["height"])
    return tuple(map(float, box))


def _clip_group(source: str, image_name: str, chunk: str | None = None) -> str:
    if chunk:
        return f"{source}:{chunk}"
    stem = Path(image_name).stem
    return f"{source}:{stem.rsplit('_', 1)[0]}" if "_" in stem else f"{source}:{stem}"


def _read_source_images(
    *, source: str, image_dir: Path, link_name: str, file_prefix: str,
    annotation_records: list[dict], coco_images: list[dict] | None = None,
    chunk_by_image: dict[str, str] | None = None,
) -> list[dict]:
    by_name: dict[str, list[dict]] = defaultdict(list)
    for ann in annotation_records:
        by_name[ann["image"]].append(ann)

    coco_by_name = {im["file_name"]: im for im in (coco_images or [])}
    entries = []
    for path in _image_files(image_dir):
        # The source image folder is linked at a stable, source-specific path.
        relative = path.relative_to(image_dir).as_posix()
        name = path.name
        file_name = f"images/{file_prefix}/{relative}"
        info = coco_by_name.get(name, {})
        if "width" in info and "height" in info:
            width, height = int(info["width"]), int(info["height"])
        else:
            with Image.open(path) as image:
                width, height = image.size
        chunk = (chunk_by_image or {}).get(name) or info.get("chunk_id")
        group = _clip_group(source, name, str(chunk) if chunk else None)
        entries.append({
            "source": source,
            "name": name,
            "file_name": file_name,
            "width": width,
            "height": height,
            "group": group,
            "records": by_name.get(name, []),
        })
    return entries


def collect_sources(coco_root: Path, fishtrack_root: Path, supplement_root: Path) -> tuple[list[dict], dict[str, Path]]:
    entries: list[dict] = []
    image_links: dict[str, Path] = {}

    # Official training data only. Its validation split is the final holdout.
    coco_train = coco_root / "train"
    coco_json = json.loads((coco_train / "_annotations.coco.json").read_text())
    coco_name_by_id = {image["id"]: Path(image["file_name"]).name for image in coco_json["images"]}
    coco_records = []
    for ann in coco_json["annotations"]:
        image_name = coco_name_by_id.get(ann["image_id"])
        if image_name is not None:
            coco_records.append({"image": image_name, "bbox": ann["bbox"]})
    coco_images_dir = coco_train / "images" if (coco_train / "images").is_dir() else coco_train
    image_links["coco_official"] = coco_images_dir.resolve()
    entries.extend(_read_source_images(
        source="coco_official", image_dir=coco_images_dir, link_name="coco_official",
        file_prefix="coco_official", annotation_records=coco_records,
        coco_images=coco_json["images"],
    ))

    # The requested pool includes all labeled FishTrack23 partitions.
    for partition in ("train", "valid", "test"):
        split_dir = fishtrack_root / partition
        ann_path = split_dir / "annotations.json"
        image_dir = split_dir / "images"
        records = json.loads(ann_path.read_text())
        link_name = f"fishtrack23_{partition}"
        image_links[link_name] = image_dir.resolve()
        entries.extend(_read_source_images(
            source=link_name, image_dir=image_dir, link_name=link_name,
            file_prefix=link_name, annotation_records=records,
        ))

    # The supplement is chunked. Keep its public/ directory under a single link.
    public_dir = supplement_root / "public"
    image_links["supplement"] = public_dir.resolve()
    for ann_path in sorted(public_dir.glob("*/annotations.json")):
        chunk_dir = ann_path.parent
        records = json.loads(ann_path.read_text())
        chunk_map = {record["image"]: chunk_dir.name for record in records}
        entries.extend(_read_source_images(
            source="supplement", image_dir=chunk_dir / "images", link_name="supplement",
            file_prefix=f"supplement/{chunk_dir.name}", annotation_records=records,
            chunk_by_image=chunk_map,
        ))
    return entries, image_links


def _choose_validation_groups(entries: list[dict], fraction: float, seed: int) -> set[str]:
    groups_by_source: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        groups_by_source[entry["source"]].add(entry["group"])
    selected = set()
    for source, groups in sorted(groups_by_source.items()):
        ordered = sorted(groups)
        source_seed = hashlib.sha256(f"{seed}:{source}".encode()).hexdigest()
        rng = random.Random(source_seed)
        rng.shuffle(ordered)
        if len(ordered) > 1 and fraction > 0:
            count = min(len(ordered) - 1, max(1, round(len(ordered) * fraction)))
            selected.update(ordered[:count])
    return selected


def _coco_for(entries: list[dict]) -> tuple[dict, dict[str, int]]:
    images, annotations = [], []
    source_counts: dict[str, int] = defaultdict(int)
    image_id = 0
    annotation_id = 0
    for entry in entries:
        image_id += 1
        images.append({
            "id": image_id,
            "file_name": entry["file_name"],
            "width": entry["width"],
            "height": entry["height"],
            "source": entry["source"],
            "group_id": entry["group"],
        })
        source_counts[entry["source"]] += 1
        for record in entry["records"]:
            try:
                x, y, width, height = _box_xywh(record)
            except (KeyError, TypeError, ValueError):
                continue
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(entry["width"]), x + width), min(float(entry["height"]), y + height)
            width, height = x2 - x1, y2 - y1
            if width < 1.0 or height < 1.0:
                continue
            annotation_id += 1
            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [round(x1, 2), round(y1, 2), round(width, 2), round(height, 2)],
                "area": round(width * height, 2),
                "iscrowd": 0,
            })
    coco = {
        "info": {"description": "CDC fish detection combined training pool"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "fish", "supercategory": "animal"}],
    }
    return coco, dict(source_counts)


def prepare_dataset(coco_root: Path, fishtrack_root: Path, supplement_root: Path,
                    output: Path, val_fraction: float = 0.1, seed: int = 42,
                    train_sources: set[str] | None = None) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    entries, image_links = collect_sources(coco_root, fishtrack_root, supplement_root)
    if not entries:
        raise RuntimeError("No source images were found")

    validation_groups = _choose_validation_groups(entries, val_fraction, seed)
    all_sources = {entry["source"] for entry in entries}
    train_sources = all_sources if train_sources is None else train_sources
    unknown_sources = train_sources - all_sources
    if unknown_sources:
        raise ValueError(f"Unknown or empty source(s): {', '.join(sorted(unknown_sources))}")
    splits = {
        # Validation is identical across mixture runs; training sources vary.
        "train": [entry for entry in entries
                  if entry["source"] in train_sources and entry["group"] not in validation_groups],
        "valid": [entry for entry in entries if entry["group"] in validation_groups],
    }
    output.mkdir(parents=True, exist_ok=True)
    summary = {"sources": {}, "seed": seed, "validation_fraction": val_fraction}
    for split_name, split_entries in splits.items():
        split_dir = output / split_name
        images_dir = split_dir / "images"
        images_dir.mkdir(parents=True)
        for link_name, target in image_links.items():
            (images_dir / link_name).symlink_to(target, target_is_directory=True)
        coco, source_counts = _coco_for(split_entries)
        (split_dir / "_annotations.coco.json").write_text(json.dumps(coco))
        summary["sources"][split_name] = {
            "images": len(coco["images"]),
            "annotations": len(coco["annotations"]),
            "images_by_source": source_counts,
        }
    summary["train_sources"] = sorted(train_sources)
    summary["validation_groups"] = sorted(validation_groups)
    summary["source_names"] = sorted(all_sources)
    (output / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-official", type=Path, required=True)
    parser.add_argument("--fishtrack23", type=Path, required=True,
                        help="Root containing train/valid/test/annotations.json and images/")
    parser.add_argument("--supplement", type=Path, required=True,
                        help="Root containing public/<chunk>/annotations.json and images/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-sources", nargs="+", default=None,
                        help="Sources for training; validation always includes the same held-out clips "
                             "from all sources. Choices: coco_official, fishtrack23_train, "
                             "fishtrack23_valid, fishtrack23_test, supplement")
    args = parser.parse_args()
    if not 0 <= args.val_fraction < 1:
        parser.error("--val-fraction must be in [0, 1)")
    for path in (args.coco_official, args.fishtrack23, args.supplement):
        if not path.is_dir():
            parser.error(f"input directory does not exist: {path}")
    try:
        if args.train_sources is not None:
            allowed = {"coco_official", "fishtrack23_train", "fishtrack23_valid",
                       "fishtrack23_test", "supplement"}
            invalid = set(args.train_sources) - allowed
            if invalid:
                parser.error(f"unknown --train-sources value(s): {', '.join(sorted(invalid))}")
        prepare_dataset(args.coco_official, args.fishtrack23, args.supplement,
                        args.output, args.val_fraction, args.seed,
                        set(args.train_sources) if args.train_sources is not None else None)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
