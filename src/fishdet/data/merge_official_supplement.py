"""Build a portable, namespaced COCO bundle from official + supplemental data.

The official competition ``validate`` set is copied into a top-level
``final_holdout`` folder and never enters the RF-DETR train/valid folders.
Training images and supplemental clips are split by chunk into train/internal
valid. Images are copied so the resulting bundle can be transferred to HPC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import struct
import sys
from collections import defaultdict
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def _image_paths(chunk_dir: Path) -> list[Path]:
    image_dir = chunk_dir / "images"
    return sorted(path for path in image_dir.rglob("*")
                  if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def _load_chunk(chunk_dir: Path, source_name: str) -> list[dict]:
    annotation_path = chunk_dir / "annotations.json"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing annotations: {annotation_path}")
    records = json.loads(annotation_path.read_text())
    if not isinstance(records, list):
        raise ValueError(f"Expected a list of box records in {annotation_path}")
    by_image: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if not {"image", "bbox", "class_id"}.issubset(record):
            raise ValueError(f"Malformed annotation record in {annotation_path}: {record}")
        by_image[str(record["image"])].append(record)

    entries = []
    for image_path in _image_paths(chunk_dir):
        rel_name = image_path.relative_to(chunk_dir / "images").as_posix()
        entries.append({
            "source": source_name,
            "chunk": chunk_dir.name,
            "group": f"{source_name}:{chunk_dir.name}",
            "source_image": image_path,
            "source_name": rel_name,
            "records": by_image.get(image_path.name, []),
        })

    available = {entry["source_name"].split("/")[-1] for entry in entries}
    missing = sorted(set(by_image) - available)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} annotated image(s) are missing from {chunk_dir}: {missing[:5]}"
        )
    return entries


def _collect_chunks(root: Path, source_name: str, expected_child: str | None = None) -> list[dict]:
    base = root / expected_child if expected_child else root
    chunks = sorted(path for path in base.iterdir() if path.is_dir())
    entries = []
    for chunk_dir in chunks:
        if (chunk_dir / "annotations.json").is_file():
            entries.extend(_load_chunk(chunk_dir, source_name))
    return entries


def _internal_validation_groups(entries: list[dict], fraction: float, seed: int) -> list[str]:
    groups_by_source: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        groups_by_source[entry["source"]].add(entry["group"])
    selected = []
    for source, groups in sorted(groups_by_source.items()):
        groups = sorted(groups)
        source_seed = hashlib.sha256(f"{seed}:{source}".encode()).hexdigest()
        random.Random(source_seed).shuffle(groups)
        if len(groups) > 1 and fraction > 0:
            count = min(len(groups) - 1, max(1, round(len(groups) * fraction)))
            selected.extend(groups[:count])
    return sorted(selected)


def _bbox(record: dict, width: int, height: int) -> list[float] | None:
    raw = record["bbox"]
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


def _image_size(path: Path) -> tuple[int, int]:
    """Read PNG/JPEG dimensions from headers without an imaging dependency."""
    with path.open("rb") as image:
        head = image.read(24)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            return struct.unpack(">II", head[16:24])
        if head[:2] != b"\xff\xd8":
            raise ValueError(f"Unsupported image format: {path}")
        image.seek(2)
        while True:
            byte = image.read(1)
            if not byte:
                break
            if byte != b"\xff":
                continue
            while byte == b"\xff":
                byte = image.read(1)
            if not byte:
                break
            marker = byte[0]
            if marker in {0xD8, 0xD9, 0x01} or 0xD0 <= marker <= 0xD7:
                continue
            length_bytes = image.read(2)
            if len(length_bytes) != 2:
                break
            segment_length = struct.unpack(">H", length_bytes)[0]
            if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                          0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
                segment = image.read(5)
                if len(segment) == 5:
                    height, width = struct.unpack(">HH", segment[1:5])
                    return width, height
                break
            image.seek(segment_length - 2, 1)
    raise ValueError(f"Could not read image dimensions: {path}")


def _write_split(entries: list[dict], split_dir: Path, image_root: Path) -> dict:
    (split_dir / "images").mkdir(parents=True)
    images, annotations = [], []
    annotation_id = 0
    by_source = defaultdict(lambda: {"images": 0, "annotations": 0})
    for image_id, entry in enumerate(sorted(entries, key=lambda item: (item["source"], item["chunk"], item["source_name"])), 1):
        image_rel = Path(entry["source"]) / entry["chunk"] / entry["source_name"]
        destination = image_root / image_rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(entry["source_image"], destination)
        width, height = _image_size(destination)
        images.append({
            "id": image_id,
            "file_name": (Path("images") / image_rel).as_posix(),
            "width": width,
            "height": height,
            "source": entry["source"],
            "source_chunk": entry["chunk"],
        })
        by_source[entry["source"]]["images"] += 1
        for record in entry["records"]:
            box = _bbox(record, width, height)
            if box is None:
                continue
            annotation_id += 1
            area = round(box[2] * box[3], 2)
            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": box,
                "area": area,
                "iscrowd": 0,
                "track_id": record.get("track_id"),
                "interpolated": bool(record.get("interpolated", False)),
            })
            by_source[entry["source"]]["annotations"] += 1

    payload = {
        "info": {"description": "CDC fish detection dataset"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "fish", "supercategory": "animal"}],
    }
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "_annotations.coco.json").write_text(json.dumps(payload))
    return {"images": len(images), "annotations": len(annotations), "by_source": dict(by_source)}


def build_bundle(official_root: Path, supplement_root: Path, output: Path,
                 validation_fraction: float = 0.1, seed: int = 42) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {output}")
    official_train = _collect_chunks(official_root / "train", "official_train")
    official_holdout = _collect_chunks(official_root / "validate", "official_validate")
    supplement = _collect_chunks(supplement_root, "supplement", expected_child="public")
    train_candidates = official_train + supplement
    if not official_train or not supplement or not official_holdout:
        raise ValueError("Expected images in official train, official validate, and supplement")

    validation_groups = set(_internal_validation_groups(train_candidates, validation_fraction, seed))
    train_entries = [entry for entry in train_candidates if entry["group"] not in validation_groups]
    internal_valid_entries = [entry for entry in train_candidates if entry["group"] in validation_groups]

    output.mkdir(parents=True, exist_ok=True)
    image_root = output / "train" / "images"
    stats = {
        "train": _write_split(train_entries, output / "train", image_root),
        "internal_valid": _write_split(internal_valid_entries, output / "valid", output / "valid" / "images"),
        "final_holdout": _write_split(official_holdout, output / "final_holdout",
                                       output / "final_holdout" / "images"),
    }
    manifest = {
        "description": "Official CDC training data plus public detection/tracking supplement",
        "seed": seed,
        "internal_validation_fraction_by_chunk": validation_fraction,
        "internal_validation_groups": sorted(validation_groups),
        "final_holdout_source": "official competition data/validate",
        "final_holdout_used_for_training_or_tuning": False,
        "splits": stats,
    }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    (output / "DATA_SOURCES.md").write_text(
        "# Data sources\n\n"
        "- `train/`: official competition training chunks and public supplemental chunks, "
        "with chunk-level internal validation groups removed.\n"
        "- `valid/`: internal validation chunks selected from the official training and "
        "supplemental sources. Use for model and threshold selection.\n"
        "- `final_holdout/`: official competition `validate` split. Do not train on it or "
        "use it for model or threshold selection.\n\n"
        "Original source: `data/{train,validate}/<chunk>/` and "
        "`detection_tracking supplement/public/<chunk>/`. Preserve source attribution "
        "and license information when redistributing.\n"
    )
    metadata_dir = output / "source_metadata"
    metadata_dir.mkdir()
    for source_file in (supplement_root / "README.txt", supplement_root / "manifest.json"):
        if source_file.is_file():
            shutil.copy2(source_file, metadata_dir / source_file.name)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-data", type=Path, required=True,
                        help="Root containing train/<chunk> and validate/<chunk>")
    parser.add_argument("--supplement", type=Path, required=True,
                        help="Root containing public/<chunk>")
    parser.add_argument("--output", type=Path, required=True,
                        help="New output directory for the portable dataset bundle")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 <= args.validation_fraction < 1:
        parser.error("--validation-fraction must be in [0, 1)")
    for path in (args.official_data, args.supplement):
        if not path.is_dir():
            parser.error(f"input directory does not exist: {path}")
    try:
        result = build_bundle(args.official_data, args.supplement, args.output,
                              args.validation_fraction, args.seed)
    except (OSError, ValueError) as exc:
        sys.exit(f"ERROR: {exc}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
