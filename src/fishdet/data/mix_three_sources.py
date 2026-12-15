"""Build a balanced CDC + FishTrack23 + MFT25 training bundle.

All CDC training images are retained. An equal number of FishTrack23 and
MFT25 images are sampled without replacement. The CDC internal validation and
final holdout folders are copied unchanged.

MFT25 may be supplied as the downloaded strict shard ZIP(s), or as an
extracted strict release. Repeated 30 FPS entries that point to the same
source frame are reduced to one canonical frame within each chunk before
sampling. Frames from different chunks are kept separate because chunks can
contain different valid fish annotations for the same source time.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import struct
import sys
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def _image_paths(image_dir: Path) -> list[Path]:
    return sorted(path for path in image_dir.rglob("*")
                  if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def _sequence_key(path: Path) -> str:
    parts = path.stem.split("_")
    if len(parts) >= 4 and parts[0] == "shard":
        return "_".join(parts[:3])
    return path.stem.rsplit("_", 1)[0] if "_" in path.stem else path.stem


def _balanced_sample(paths: list[Path], count: int, seed: int) -> list[Path]:
    if len(paths) < count:
        raise ValueError(f"FishTrack23 has {len(paths)} images; need {count}")
    by_sequence: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        by_sequence[_sequence_key(path)].append(path)
    rng = random.Random(seed)
    sequences = sorted(by_sequence)
    rng.shuffle(sequences)
    for group in by_sequence.values():
        rng.shuffle(group)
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


def _bbox(record: dict[str, Any], width: int, height: int) -> list[float] | None:
    raw = record.get("bbox")
    try:
        if isinstance(raw, dict):
            x, y, box_width, box_height = (
                float(raw[key]) for key in ("x", "y", "width", "height")
            )
        else:
            x, y, box_width, box_height = map(float, raw)
    except (TypeError, ValueError, KeyError):
        return None
    x1, y1 = max(0.0, x), max(0.0, y)
    x2 = min(float(width), x + box_width)
    y2 = min(float(height), y + box_height)
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]


def _image_size(path: Path) -> tuple[int, int]:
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


def _require_empty_output(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {output}")


def _safe_part(value: str, description: str) -> str:
    path = PurePosixPath(str(value))
    if path.is_absolute() or len(path.parts) != 1 or path.name in {"", ".", ".."}:
        raise ValueError(f"Unsafe {description} in MFT25 manifest: {value!r}")
    return path.name


def _mft_frame_candidates(root: Path) -> list[dict[str, Any]]:
    """Read frame metadata and annotations from shard ZIPs or extracted shards."""
    candidates: list[dict[str, Any]] = []
    zip_paths = sorted(root.rglob("*.zip")) if root.is_dir() else ([root] if root.suffix == ".zip" else [])
    if zip_paths:
        for zip_path in zip_paths:
            with zipfile.ZipFile(zip_path) as archive:
                names = set(archive.namelist())
                manifest_names = [name for name in names if PurePosixPath(name).name == "manifest.json"]
                if not manifest_names:
                    raise ValueError(f"No shard manifest.json found in {zip_path}")
                manifest_name = min(manifest_names, key=lambda name: len(PurePosixPath(name).parts))
                prefix = str(PurePosixPath(manifest_name).parent)
                prefix = "" if prefix == "." else prefix + "/"
                manifest = json.loads(archive.read(manifest_name))
                candidates.extend(_read_mft_shard(
                    manifest,
                    lambda relative: ("zip", zip_path, prefix + relative),
                    lambda relative: archive.read(prefix + relative),
                    names,
                    f"{zip_path}:{manifest_name}",
                ))
        return candidates

    if not root.is_dir():
        raise FileNotFoundError(f"MFT25 strict path is not a directory or ZIP: {root}")
    manifests = sorted(root.rglob("manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No extracted shard manifest.json found under {root}")
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text())
        shard_root = manifest_path.parent
        def local_locator(relative: str, base: Path = shard_root) -> tuple[str, Path, str]:
            image_path = base / relative
            return ("file", image_path, "")
        def local_reader(relative: str, base: Path = shard_root) -> bytes:
            return (base / relative).read_bytes()
        candidates.extend(_read_mft_shard(
            manifest,
            local_locator,
            local_reader,
            None,
            str(manifest_path),
        ))
    return candidates


def _read_mft_shard(
    manifest: dict[str, Any],
    locator,
    reader,
    archive_names: set[str] | None,
    description: str,
) -> list[dict[str, Any]]:
    if manifest.get("distribution") != "participants":
        raise ValueError(f"Unexpected MFT25 release type in {description}")
    chunks = manifest.get("chunks", [])
    if not chunks:
        raise ValueError(f"No chunks listed by MFT25 manifest {description}")
    result = []
    for chunk in chunks:
        if chunk.get("split") != "train":
            continue
        chunk_id = _safe_part(str(chunk["chunk_id"]), "chunk_id")
        recording = _safe_part(str(chunk["recording_id"]), "recording_id")
        chunk_path = PurePosixPath(str(chunk["path"]))
        if chunk_path.is_absolute() or ".." in chunk_path.parts:
            raise ValueError(f"Unsafe MFT25 chunk path in {description}: {chunk['path']!r}")
        chunk_relative = chunk_path.as_posix()
        annotation_relative = f"{chunk_relative}/annotations.json"
        if archive_names is not None:
            # The reader and locator already include the shard prefix.
            _, _, annotation_member = locator(annotation_relative)
            if annotation_member not in archive_names:
                raise FileNotFoundError(f"Missing MFT25 annotations {annotation_member} in {description}")
        try:
            records = json.loads(reader(annotation_relative))
        except KeyError as exc:
            raise FileNotFoundError(f"Missing MFT25 annotations {annotation_relative} in {description}") from exc
        if not isinstance(records, list):
            raise ValueError(f"Expected list annotations in {description}:{annotation_relative}")
        by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            if record.get("class_id") != 0:
                raise ValueError(f"Expected MFT25 fish class_id 0; got {record.get('class_id')!r}")
            by_image[str(record["image"])].append(record)

        frames = chunk.get("frames", [])
        # Keep one 30 FPS entry per original source frame, choosing the timeline
        # step closest to that original frame's nominal 25-to-30 FPS position.
        canonical: dict[str, dict[str, Any]] = {}
        for frame in frames:
            image_name = _safe_part(str(frame["image"]), "image filename")
            source_frame = frame.get("source_frame")
            source_number = frame.get("source_number")
            key = str(source_frame) if source_frame is not None else image_name
            try:
                distance = abs(float(source_number) * 25.0 / 30.0 - float(source_frame))
            except (TypeError, ValueError):
                distance = 0.0
            prior = canonical.get(key)
            if prior is None or distance < prior["_distance"]:
                canonical[key] = {**frame, "_distance": distance}

        for frame in canonical.values():
            image_name = _safe_part(str(frame["image"]), "image filename")
            image_relative = f"{chunk_relative}/images/{image_name}"
            if archive_names is not None:
                # locator/reader prepend the shard prefix for ZIP input.
                kind, location, member = locator(image_relative)
                if member not in archive_names:
                    raise FileNotFoundError(f"Missing MFT25 image {member} in {description}")
            else:
                kind, location, member = locator(image_relative)
                if not location.is_file():
                    raise FileNotFoundError(f"Missing MFT25 image {location}")
            result.append({
                "source": "mft25",
                "sequence": recording,
                "chunk": chunk_id,
                "image_name": image_name,
                "locator_kind": kind,
                "locator": location,
                "member": member,
                "records": by_image.get(image_name, []),
                "source_frame": frame.get("source_frame"),
                "interpolated": any(bool(rec.get("interpolated", False))
                                     for rec in by_image.get(image_name, [])),
            })
    return result


def _balanced_mft_sample(candidates: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    if len(candidates) < count:
        raise ValueError(f"MFT25 has {len(candidates)} distinct-per-chunk frames; need {count}")
    by_sequence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        by_sequence[candidate["sequence"]].append(candidate)
    rng = random.Random(seed)
    sequences = sorted(by_sequence)
    rng.shuffle(sequences)
    for rows in by_sequence.values():
        rng.shuffle(rows)
    selected = []
    offsets = {sequence: 0 for sequence in sequences}
    while len(selected) < count:
        progressed = False
        for sequence in sequences:
            i = offsets[sequence]
            if i < len(by_sequence[sequence]):
                selected.append(by_sequence[sequence][i])
                offsets[sequence] += 1
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            break
    return selected


def _copy_mft_image(entry: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if entry["locator_kind"] == "zip":
        with zipfile.ZipFile(entry["locator"]) as archive:
            with archive.open(entry["member"]) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
    else:
        shutil.copy2(entry["locator"], destination)


def _append_boxes(
    records: list[dict[str, Any]], width: int, height: int, image_id: int,
    annotations: list[dict[str, Any]], next_id: int,
) -> tuple[int, int, int]:
    written = 0
    interpolated = 0
    for record in records:
        box = _bbox(record, width, height)
        if box is None:
            continue
        is_interpolated = bool(record.get("interpolated", False))
        annotations.append({
            "id": next_id,
            "image_id": image_id,
            "category_id": 1,
            "bbox": box,
            "area": round(box[2] * box[3], 2),
            "iscrowd": 0,
            "track_id": record.get("track_id"),
            "interpolated": is_interpolated,
        })
        next_id += 1
        written += 1
        interpolated += int(is_interpolated)
    return next_id, written, interpolated


def build_three_way(cdc_bundle: Path, fishtrack_train: Path, mft25_strict: Path,
                    output: Path, seed: int = 42) -> dict[str, Any]:
    _require_empty_output(output)
    cdc_json_path = cdc_bundle / "train" / "_annotations.coco.json"
    fish_json_path = fishtrack_train / "annotations.json"
    fish_images_dir = fishtrack_train / "images"
    for path in (cdc_json_path, fish_json_path, fish_images_dir, mft25_strict):
        if not path.exists():
            raise FileNotFoundError(f"Required input is missing: {path}")

    cdc = json.loads(cdc_json_path.read_text())
    cdc_images = cdc.get("images", [])
    if not cdc_images:
        raise ValueError(f"No CDC training images in {cdc_json_path}")
    for split in ("valid", "final_holdout"):
        if not (cdc_bundle / split).is_dir():
            raise FileNotFoundError(f"CDC bundle must contain {split}/: {cdc_bundle / split}")

    fish_records = json.loads(fish_json_path.read_text())
    if not isinstance(fish_records, list):
        raise ValueError(f"Expected list annotations in {fish_json_path}")
    class_ids = {record.get("class_id") for record in fish_records}
    if class_ids != {0}:
        raise ValueError(f"Expected FishTrack23 class_id 0, found {sorted(map(str, class_ids))}")
    fish_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in fish_records:
        fish_by_name[str(record["image"])].append(record)
    fish_paths = _image_paths(fish_images_dir)
    if not fish_paths:
        raise ValueError(f"No FishTrack23 images found in {fish_images_dir}")

    mft_candidates = _mft_frame_candidates(mft25_strict)
    mft_sample = _balanced_mft_sample(mft_candidates, len(cdc_images), seed + 2)
    fish_sample = _balanced_sample(fish_paths, len(cdc_images), seed + 1)

    output.mkdir(parents=True, exist_ok=True)
    train_dir = output / "train"
    (train_dir / "images").mkdir(parents=True)
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    next_image_id = 1
    next_annotation_id = 1

    # Preserve all CDC training records and source names.
    cdc_id_map = {}
    for source_image in cdc_images:
        image = copy.deepcopy(source_image)
        old_id = image["id"]
        image["id"] = next_image_id
        cdc_id_map[old_id] = next_image_id
        source_path = cdc_bundle / "train" / source_image["file_name"]
        if not source_path.is_file():
            raise FileNotFoundError(f"CDC training image missing: {source_path}")
        destination = train_dir / source_image["file_name"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination)
        images.append(image)
        next_image_id += 1
    for source_annotation in cdc.get("annotations", []):
        annotation = copy.deepcopy(source_annotation)
        annotation["id"] = next_annotation_id
        annotation["image_id"] = cdc_id_map[source_annotation["image_id"]]
        annotations.append(annotation)
        next_annotation_id += 1

    fish_boxes = 0
    for source_path in fish_sample:
        relative = source_path.relative_to(fish_images_dir)
        filename = (Path("images") / "fishtrack23" / relative).as_posix()
        destination = train_dir / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination)
        width, height = _image_size(destination)
        image_id = next_image_id
        images.append({
            "id": image_id,
            "file_name": filename,
            "width": width,
            "height": height,
            "source": "fishtrack23_train",
            "source_sequence": _sequence_key(source_path),
        })
        next_image_id += 1
        next_annotation_id, written, _ = _append_boxes(
            fish_by_name.get(source_path.name, []), width, height,
            image_id, annotations, next_annotation_id,
        )
        fish_boxes += written

    mft_boxes = 0
    mft_interpolated_boxes = 0
    for entry in mft_sample:
        filename = (Path("images") / "mft25" / entry["sequence"] /
                    entry["chunk"] / entry["image_name"]).as_posix()
        destination = train_dir / filename
        _copy_mft_image(entry, destination)
        width, height = _image_size(destination)
        image_id = next_image_id
        images.append({
            "id": image_id,
            "file_name": filename,
            "width": width,
            "height": height,
            "source": "mft25_strict_train",
            "source_sequence": entry["sequence"],
            "source_chunk": entry["chunk"],
            "source_frame": entry["source_frame"],
        })
        next_image_id += 1
        next_annotation_id, written, interpolated = _append_boxes(
            entry["records"], width, height, image_id,
            annotations, next_annotation_id,
        )
        mft_boxes += written
        mft_interpolated_boxes += interpolated

    payload = {
        "info": {"description": "Equal-image-count CDC, FishTrack23, and MFT25 fish training mixture"},
        "licenses": cdc.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "fish", "supercategory": "animal"}],
    }
    (train_dir / "_annotations.coco.json").write_text(json.dumps(payload))

    shutil.copytree(cdc_bundle / "valid", output / "valid")
    shutil.copytree(cdc_bundle / "final_holdout", output / "final_holdout")
    for filename in ("dataset_manifest.json",):
        source = cdc_bundle / filename
        if source.is_file():
            shutil.copy2(source, output / filename)

    source_files = []
    for candidate in (
        mft25_strict / "LICENSE-Apache-2.0.txt",
        mft25_strict.parent / "LICENSE-Apache-2.0.txt",
        mft25_strict / "manifest_shard_1.json",
    ):
        if candidate.is_file():
            source_files.append(candidate)
    metadata_dir = output / "source_metadata"
    metadata_dir.mkdir()
    for candidate in source_files:
        shutil.copy2(candidate, metadata_dir / candidate.name)
    license_included = any(path.name == "LICENSE-Apache-2.0.txt" for path in source_files)
    if not license_included:
        (metadata_dir / "MFT25_LICENSE_NOTICE.txt").write_text(
            "The provided MFT25 strict folder did not contain the stated "
            "LICENSE-Apache-2.0.txt file. The release README identifies the "
            "dataset as Apache-2.0. Obtain and retain the license text from "
            "the source release before redistribution or publication.\n"
        )

    manifest = {
        "description": "Equal-image-count mixture of CDC, FishTrack23, and MFT25 strict training frames",
        "seed": seed,
        "sampling": {
            "images_per_source": len(cdc_images),
            "fishtrack23": "sequence-round-robin without replacement",
            "mft25": "sequence-round-robin without replacement; one canonical 30 FPS entry per source frame within each chunk",
            "mft25_seed": seed + 2,
            "fishtrack23_seed": seed + 1,
        },
        "train": {
            "cdc_images": len(cdc_images),
            "fishtrack23_images": len(fish_sample),
            "mft25_images": len(mft_sample),
            "total_images": len(images),
            "total_annotations": len(annotations),
            "fishtrack23_annotations": fish_boxes,
            "mft25_annotations": mft_boxes,
            "mft25_interpolated_annotations": mft_interpolated_boxes,
            "mft25_distinct_per_chunk_candidates": len(mft_candidates),
        },
        "sources": {
            "cdc": "All images from the existing CDC bundle train split",
            "fishtrack23": str(fishtrack_train.resolve()),
            "mft25": str(mft25_strict.resolve()),
            "mft25_license": "Apache-2.0; cite Li et al., arXiv:2507.06400",
            "mft25_license_file_included": license_included,
        },
        "validation": "Copied unchanged from the CDC bundle; only CDC internal validation is used for model selection",
        "final_holdout": "Copied unchanged from the CDC bundle; never used for training or tuning",
    }
    (output / "mixture_manifest.json").write_text(json.dumps(manifest, indent=2))
    (output / "DATA_SOURCES.md").write_text(
        "# Data sources\n\n"
        f"- `train/`: {len(cdc_images)} CDC images, {len(fish_sample)} sampled FishTrack23 images, "
        f"and {len(mft_sample)} sampled MFT25 strict images.\n"
        "- FishTrack23 and MFT25 samples are selected without replacement and balanced across "
        "their source sequences. Repeated MFT25 timeline entries that map to the same source "
        "frame are reduced to one per chunk before sampling.\n"
        "- MFT25 annotations marked as interpolated are retained and counted in "
        "`mixture_manifest.json`.\n"
        "- `valid/`: unchanged CDC internal validation split.\n"
        "- `final_holdout/`: unchanged official CDC holdout; never use for training or tuning.\n\n"
        "MFT25 source: Multiple Fish Tracking 2025, Apache-2.0. Cite Li et al., "
        "When Trackers Date Fish: A Benchmark and Framework for Underwater Multiple Fish "
        "Tracking, arXiv:2507.06400. Preserve the source license file with the data bundle.\n"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cdc-bundle", type=Path, required=True,
                        help="Existing CDC bundle containing train/, valid/, final_holdout/")
    parser.add_argument("--fishtrack-train", type=Path, required=True,
                        help="FishTrack23 train/ split with images/ and annotations.json")
    parser.add_argument("--mft25-strict", type=Path, required=True,
                        help="MFT25 strict directory containing shard ZIP(s), or extracted shard")
    parser.add_argument("--output", type=Path, required=True,
                        help="New output path for the three-way training bundle")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        result = build_three_way(args.cdc_bundle, args.fishtrack_train,
                                 args.mft25_strict, args.output, args.seed)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(f"ERROR: {exc}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
