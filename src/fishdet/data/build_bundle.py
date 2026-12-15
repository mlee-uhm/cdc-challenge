"""Build a versioned COCO bundle from any number of chunked fish sources.

This is the general replacement for ``merge_official_supplement``. Each
``--source NAME=PATH`` is a folder of chunk directories laid out like the CDC
release (``<chunk>/images/*.jpg`` plus ``<chunk>/annotations.json``). A path
whose chunks sit under ``public/`` (the supplement layout) is detected
automatically. New data waves are added as one more ``--source``.

Split rules:

* ``--holdout NAME=PATH`` chunks go to ``final_holdout/`` and never to
  train/valid. Chunk names shared between training sources and the holdout
  abort the build.
* Every training chunk is assigned to ``train/`` or ``valid/`` by a hash of
  ``seed:source:chunk``. Adding new chunks never moves existing ones.
* ``--previous-bundle`` locks every chunk that bundle already placed, so a
  rebuild with extra data keeps the old internal validation set unchanged
  (old and new scores stay comparable). New chunks are hash-assigned.
* ``--min-valid-chunks SOURCE=N`` promotes extra unlocked chunks of SOURCE
  into ``valid/`` until it holds at least N of them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from fishdet.data.merge_official_supplement import _bbox, _image_size, _load_chunk


def _parse_named(values: list[str], flag: str) -> list[tuple[str, Path]]:
    parsed = []
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"{flag} expects NAME=PATH, got {value!r}")
        if not name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"{flag} name must be letters, digits, '_' or '-': {name!r}")
        parsed.append((name, Path(path).expanduser()))
    names = [name for name, _ in parsed]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate {flag} names: {names}")
    return parsed


def _chunk_root(path: Path) -> Path:
    if not path.is_dir():
        raise FileNotFoundError(f"Source folder does not exist: {path}")
    if (path / "public").is_dir() and not any((child / "annotations.json").is_file()
                                              for child in path.iterdir() if child.is_dir()):
        return path / "public"
    return path


def _collect(name: str, path: Path) -> list[dict]:
    root = _chunk_root(path)
    entries = []
    for chunk_dir in sorted(child for child in root.iterdir() if child.is_dir()):
        if (chunk_dir / "annotations.json").is_file():
            entries.extend(_load_chunk(chunk_dir, name))
    if not entries:
        raise ValueError(f"No annotated chunks found for source {name!r} under {root}")
    return entries


def _hash_unit(seed: int, group: str) -> float:
    digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _previous_assignment(bundle: Path) -> dict[str, str]:
    assignment: dict[str, str] = {}
    manifest_path = bundle / "dataset_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if isinstance(manifest.get("group_assignment"), dict):
            return dict(manifest["group_assignment"])
    for split in ("train", "valid"):
        coco_path = bundle / split / "_annotations.coco.json"
        if not coco_path.is_file():
            raise FileNotFoundError(f"Previous bundle is missing {coco_path}")
        for image in json.loads(coco_path.read_text())["images"]:
            source, chunk = image.get("source"), image.get("source_chunk")
            if source is None or chunk is None:
                parts = Path(image["file_name"]).parts  # images/<source>/<chunk>/<file>
                source, chunk = parts[1], parts[2]
            assignment[f"{source}:{chunk}"] = split
    return assignment


def assign_groups(groups: dict[str, str], *, seed: int, fraction: float,
                  locked: dict[str, str], min_valid: dict[str, int]) -> tuple[dict[str, str], list[str]]:
    """Return group -> split and warnings. ``groups`` maps group -> source."""
    assignment, warnings = {}, []
    for group in groups:
        if group in locked:
            assignment[group] = locked[group]
        else:
            assignment[group] = "valid" if _hash_unit(seed, group) < fraction else "train"
    for source, minimum in min_valid.items():
        members = sorted((g for g, s in groups.items() if s == source), key=lambda g: _hash_unit(seed, g))
        if not members:
            warnings.append(f"--min-valid-chunks names unknown source {source!r}")
            continue
        have = sum(assignment[g] == "valid" for g in members)
        for group in members:
            if have >= minimum:
                break
            if assignment[group] == "train" and group not in locked:
                assignment[group] = "valid"
                have += 1
        if have >= len(members):
            warnings.append(f"All chunks of {source!r} are in valid; none left for training")
        if have < minimum:
            warnings.append(f"{source!r} has only {have} valid chunks (wanted {minimum}); "
                            "the rest are locked by --previous-bundle")
    return assignment, warnings


def _place(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def _write_split(entries: list[dict], split_dir: Path, mode: str) -> dict:
    images, annotations = [], []
    stats = defaultdict(lambda: {"images": 0, "annotations": 0, "chunks": set()})
    for image_id, entry in enumerate(sorted(entries, key=lambda e: (e["source"], e["chunk"], e["source_name"])), 1):
        rel = Path("images") / entry["source"] / entry["chunk"] / entry["source_name"]
        _place(entry["source_image"], split_dir / rel, mode)
        width, height = _image_size(entry["source_image"])
        images.append({"id": image_id, "file_name": rel.as_posix(), "width": width, "height": height,
                       "source": entry["source"], "source_chunk": entry["chunk"]})
        bucket = stats[entry["source"]]
        bucket["images"] += 1
        bucket["chunks"].add(entry["chunk"])
        for record in entry["records"]:
            box = _bbox(record, width, height)
            if box is None:
                continue
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                "bbox": box, "area": round(box[2] * box[3], 2), "iscrowd": 0,
                "track_id": record.get("track_id"),
                "interpolated": bool(record.get("interpolated", False)),
            })
            bucket["annotations"] += 1
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "_annotations.coco.json").write_text(json.dumps({
        "info": {"description": "CDC fish detection dataset"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "fish", "supercategory": "animal"}],
    }))
    by_source = {name: {"images": v["images"], "annotations": v["annotations"], "chunks": len(v["chunks"])}
                 for name, v in sorted(stats.items())}
    return {"images": len(images), "annotations": len(annotations), "by_source": by_source}


def build(sources: list[tuple[str, Path]], holdouts: list[tuple[str, Path]], output: Path, *,
          seed: int = 42, fraction: float = 0.1, previous_bundle: Path | None = None,
          min_valid: dict[str, int] | None = None, mode: str = "copy",
          allow_multiclass: bool = False, dry_run: bool = False) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {output}")
    train_pool = [entry for name, path in sources for entry in _collect(name, path)]
    holdout = [entry for name, path in holdouts for entry in _collect(name, path)]

    class_ids = Counter(str(r["class_id"]) for e in train_pool + holdout for r in e["records"])
    if len(class_ids) > 1 and not allow_multiclass:
        raise ValueError(f"Expected one class_id in the source labels, found {dict(class_ids)}. "
                         "Pass --allow-multiclass to merge them all into 'fish'.")
    shared = {e["chunk"] for e in train_pool} & {e["chunk"] for e in holdout}
    if shared:
        raise ValueError(f"Chunks appear in both training sources and holdout: {sorted(shared)[:10]}")
    names = Counter(Path(e["source_name"]).name for e in train_pool + holdout)
    duplicates = [n for n, c in names.items() if c > 1]
    if duplicates:
        raise ValueError(f"{len(duplicates)} image file names occur more than once across sources, "
                         f"e.g. {duplicates[:5]}. Check for a source that repeats another.")

    groups = {e["group"]: e["source"] for e in train_pool}
    locked = {}
    if previous_bundle is not None:
        locked = {g: s for g, s in _previous_assignment(previous_bundle).items() if g in groups}
    assignment, warnings = assign_groups(groups, seed=seed, fraction=fraction, locked=locked,
                                         min_valid=min_valid or {})
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    summary = {
        "groups": {
            split: dict(Counter(groups[g] for g, s in assignment.items() if s == split))
            for split in ("train", "valid")
        },
        "new_groups": sorted(g for g in groups if g not in locked) if previous_bundle else None,
    }
    if dry_run:
        return {"dry_run": True, **summary,
                "valid_groups": sorted(g for g, s in assignment.items() if s == "valid")}

    output.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": _write_split([e for e in train_pool if assignment[e["group"]] == "train"], output / "train", mode),
        "internal_valid": _write_split([e for e in train_pool if assignment[e["group"]] == "valid"],
                                       output / "valid", mode),
        "final_holdout": _write_split(holdout, output / "final_holdout", mode),
    }
    manifest = {
        "description": "Fish detection bundle built by fishdet.data.build_bundle",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "internal_validation_fraction_by_chunk": fraction,
        "min_valid_chunks": min_valid or {},
        "previous_bundle": str(previous_bundle) if previous_bundle else None,
        "sources": {name: str(path) for name, path in sources},
        "holdout_sources": {name: str(path) for name, path in holdouts},
        "source_class_ids": dict(class_ids),
        "internal_validation_groups": sorted(g for g, s in assignment.items() if s == "valid"),
        "group_assignment": dict(sorted(assignment.items())),
        "new_groups": summary["new_groups"],
        "final_holdout_used_for_training_or_tuning": False,
        "splits": splits,
    }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = ["# Data sources", "",
             "Built with `fishdet.data.build_bundle`. See `dataset_manifest.json` for exact chunk assignments.", ""]
    lines += [f"- training source `{n}`: `{p}`" for n, p in sources]
    lines += [f"- holdout source `{n}`: `{p}` (never used for training or tuning)" for n, p in holdouts]
    lines += ["", "Preserve each source's attribution and license when redistributing.", ""]
    (output / "DATA_SOURCES.md").write_text("\n".join(lines))
    metadata_dir = output / "source_metadata"
    for name, path in sources + holdouts:
        for candidate in ("README.txt", "README.md", "manifest.json", "LICENSE", "LICENSE.txt"):
            source_file = path / candidate
            if source_file.is_file():
                (metadata_dir / name).mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_file, metadata_dir / name / candidate)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", action="append", default=[], required=True, metavar="NAME=PATH",
                        help="Training source (repeatable), e.g. official_train=/data/train")
    parser.add_argument("--holdout", action="append", default=[], metavar="NAME=PATH",
                        help="Final holdout source (repeatable), e.g. official_validate=/data/validate")
    parser.add_argument("--output", type=Path, required=True, help="New, empty output folder")
    parser.add_argument("--previous-bundle", type=Path,
                        help="Keep every chunk this bundle already placed in train/valid where it was")
    parser.add_argument("--min-valid-chunks", action="append", default=[], metavar="SOURCE=N",
                        help="Ensure at least N chunks of SOURCE are in valid (repeatable)")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--link-mode", choices=("copy", "hardlink"), default="copy",
                        help="hardlink saves local disk; rsync/Globus still upload full files")
    parser.add_argument("--allow-multiclass", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the split without writing files")
    args = parser.parse_args()
    if not 0 <= args.validation_fraction < 1:
        parser.error("--validation-fraction must be in [0, 1)")
    try:
        min_valid = {}
        for value in args.min_valid_chunks:
            name, _, count = value.partition("=")
            min_valid[name] = int(count)
        result = build(_parse_named(args.source, "--source"), _parse_named(args.holdout, "--holdout"),
                       args.output, seed=args.seed, fraction=args.validation_fraction,
                       previous_bundle=args.previous_bundle, min_valid=min_valid, mode=args.link_mode,
                       allow_multiclass=args.allow_multiclass, dry_run=args.dry_run)
    except (OSError, ValueError) as exc:
        sys.exit(f"ERROR: {exc}")
    if not args.dry_run:
        result = {k: result[k] for k in ("splits", "internal_validation_groups", "new_groups")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
