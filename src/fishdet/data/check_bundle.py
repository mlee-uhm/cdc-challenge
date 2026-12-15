"""Sanity-check a COCO bundle before uploading it or training on it.

Checks each of ``train/``, ``valid/`` and ``final_holdout/``:
one ``fish`` category used by every box, finite boxes inside the image,
unique image ids and file names, every listed image present on disk (and,
with ``--check-image-sizes``, matching its recorded size), and no chunk shared
between splits. Exits with status 1 if any error is found.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from fishdet.data.merge_official_supplement import _image_size

SPLITS = ("train", "valid", "final_holdout")


def _group(image: dict) -> str:
    if image.get("source") and image.get("source_chunk"):
        return f"{image['source']}:{image['source_chunk']}"
    parts = Path(image["file_name"]).parts
    return f"{parts[1]}:{parts[2]}" if len(parts) >= 4 else image["file_name"]


def check_split(split_dir: Path, *, check_sizes: bool) -> tuple[dict, list[str], list[str], set[str]]:
    errors, warnings = [], []
    coco_path = split_dir / "_annotations.coco.json"
    if not coco_path.is_file():
        return {}, [f"{split_dir.name}: missing {coco_path.name}"], [], set()
    coco = json.loads(coco_path.read_text())
    categories = coco.get("categories", [])
    if len(categories) != 1 or categories[0].get("name") != "fish":
        errors.append(f"{split_dir.name}: expected one 'fish' category, found {categories}")
    category_ids = {c.get("id") for c in categories}

    images = {}
    for image in coco.get("images", []):
        if image["id"] in images:
            errors.append(f"{split_dir.name}: duplicate image id {image['id']}")
        images[image["id"]] = image
    names = Counter(i["file_name"] for i in images.values())
    dup_names = [n for n, c in names.items() if c > 1]
    if dup_names:
        errors.append(f"{split_dir.name}: {len(dup_names)} duplicate file names, e.g. {dup_names[:3]}")

    missing, size_mismatch = [], []
    for image in images.values():
        path = split_dir / image["file_name"]
        if not path.is_file():
            missing.append(image["file_name"])
        elif check_sizes:
            try:
                if _image_size(path) != (image["width"], image["height"]):
                    size_mismatch.append(image["file_name"])
            except ValueError as exc:
                errors.append(f"{split_dir.name}: unreadable image {image['file_name']}: {exc}")
    if missing:
        errors.append(f"{split_dir.name}: {len(missing)} listed images missing on disk, e.g. {missing[:3]}")
    if size_mismatch:
        errors.append(f"{split_dir.name}: {len(size_mismatch)} images differ from recorded size, "
                      f"e.g. {size_mismatch[:3]}")

    bad_cat, bad_box, orphan = 0, 0, 0
    boxes_per_image = Counter()
    areas = []
    for ann in coco.get("annotations", []):
        image = images.get(ann.get("image_id"))
        if image is None:
            orphan += 1
            continue
        if ann.get("category_id") not in category_ids:
            bad_cat += 1
        x, y, w, h = ann["bbox"]
        if (not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0 or x < -0.5 or y < -0.5
                or x + w > image["width"] + 0.5 or y + h > image["height"] + 0.5):
            bad_box += 1
        boxes_per_image[ann["image_id"]] += 1
        areas.append(w * h)
    for count, label in ((orphan, "annotations point to unknown images"),
                         (bad_cat, "annotations use a category not in the file"),
                         (bad_box, "boxes are empty, non-finite or outside the image")):
        if count:
            errors.append(f"{split_dir.name}: {count} {label}")
    empty = len(images) - len(boxes_per_image)
    if empty and split_dir.name != "train":
        warnings.append(f"{split_dir.name}: {empty} images have no boxes")
    tiny = sum(a < 64 for a in areas)
    if tiny:
        warnings.append(f"{split_dir.name}: {tiny} boxes are smaller than 8x8 px")

    by_source = defaultdict(lambda: [0, 0])
    for image in images.values():
        by_source[image.get("source", _group(image).split(':')[0])][0] += 1
    for ann in coco.get("annotations", []):
        if ann.get("image_id") in images:
            by_source[images[ann["image_id"]].get("source", _group(images[ann["image_id"]]).split(':')[0])][1] += 1
    areas.sort()
    summary = {
        "images": len(images),
        "boxes": len(areas),
        "empty_images": empty,
        "median_box_area_px": round(areas[len(areas) // 2], 1) if areas else None,
        "image_sizes": {f"{w}x{h}": c for (w, h), c in
                        Counter((i["width"], i["height"]) for i in images.values()).most_common(6)},
        "by_source": {s: {"images": v[0], "boxes": v[1]} for s, v in sorted(by_source.items())},
    }
    return summary, errors, warnings, {_group(i) for i in images.values()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--check-image-sizes", action="store_true",
                        help="Also read every image header (slower)")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS))
    args = parser.parse_args()

    report, errors, warnings, groups = {}, [], [], {}
    for split in args.splits:
        summary, split_errors, split_warnings, split_groups = check_split(
            args.bundle / split, check_sizes=args.check_image_sizes)
        report[split] = summary
        errors += split_errors
        warnings += split_warnings
        groups[split] = split_groups
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = groups[a] & groups[b]
            if shared:
                errors.append(f"{len(shared)} chunks appear in both {a} and {b}, e.g. {sorted(shared)[:3]}")

    print(json.dumps(report, indent=2))
    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")
    print("OK" if not errors else f"FAILED with {len(errors)} error(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
