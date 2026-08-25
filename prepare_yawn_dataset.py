"""Create a reproducible, stratified processed split from raw YawDD images."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "dataset" / "yawn" / "raw" / "YawDD"
PROCESSED_ROOT = ROOT / "dataset" / "yawn" / "processed"
MANIFEST_PATH = PROCESSED_ROOT / "preparation_manifest.json"
SEED = 42
CLASS_MAP = {"yawn": "yawn", "no yawn": "no_yawn"}
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def is_valid_image(path: Path) -> bool:
    """Decode the original image without changing it."""
    data = np.fromfile(path, dtype=np.uint8)
    return data.size > 0 and cv2.imdecode(data, cv2.IMREAD_COLOR) is not None


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stratified_split(paths: list[Path]) -> dict[str, list[Path]]:
    paths = paths.copy()
    random.Random(SEED).shuffle(paths)
    train_end = int(len(paths) * SPLIT_RATIOS["train"])
    validation_end = train_end + int(len(paths) * SPLIT_RATIOS["validation"])
    return {
        "train": paths[:train_end],
        "validation": paths[train_end:validation_end],
        "test": paths[validation_end:],
    }


def print_counts(title: str, counts: dict[str, Counter]) -> None:
    print(title)
    print("                 YAWN     NO_YAWN     TOTAL")
    for split in ("train", "validation", "test"):
        yawn = counts[split]["yawn"]
        no_yawn = counts[split]["no_yawn"]
        print(f"{split.upper():<14} {yawn:<8} {no_yawn:<11} {yawn + no_yawn}")
    yawn_total = sum(counts[split]["yawn"] for split in counts)
    no_yawn_total = sum(counts[split]["no_yawn"] for split in counts)
    print(f"TOTAL          {yawn_total:<8} {no_yawn_total:<11} {yawn_total + no_yawn_total}")


def main() -> None:
    if not RAW_ROOT.is_dir():
        raise SystemExit(f"Raw YawDD dataset not found: {RAW_ROOT}")
    raw_counts = Counter()
    skipped_corrupt: list[Path] = []
    duplicate_files: list[Path] = []
    unique_by_class: dict[str, list[Path]] = {}
    for raw_class, target_class in CLASS_MAP.items():
        source_dir = RAW_ROOT / raw_class
        if not source_dir.is_dir():
            raise SystemExit(f"Expected raw class folder not found: {source_dir}")
        hashes: set[str] = set()
        valid_paths: list[Path] = []
        for path in sorted(source_dir.rglob("*")):
            if not path.is_file():
                continue
            raw_counts[target_class] += 1
            if not is_valid_image(path):
                skipped_corrupt.append(path)
                continue
            digest = file_hash(path)
            if digest in hashes:
                duplicate_files.append(path)
                continue
            hashes.add(digest)
            valid_paths.append(path)
        unique_by_class[target_class] = valid_paths

    # Prefer YAWN deterministically if byte-identical content has contradictory
    # raw labels.  The duplicate NO_YAWN copy is excluded from processing and
    # reported; raw files are never touched.
    cross_class_hashes = {file_hash(path) for path in unique_by_class["yawn"]}
    filtered_no_yawn = []
    for path in unique_by_class["no_yawn"]:
        if file_hash(path) in cross_class_hashes:
            duplicate_files.append(path)
        else:
            filtered_no_yawn.append(path)
    unique_by_class["no_yawn"] = filtered_no_yawn

    # A completed manifest makes reruns idempotent.  Any incomplete generated
    # dataset is rebuilt only within the dedicated processed-data directory.
    if PROCESSED_ROOT.exists() and any(PROCESSED_ROOT.iterdir()):
        if MANIFEST_PATH.is_file():
            print(f"Processed dataset already verified: {PROCESSED_ROOT}")
            return
        shutil.rmtree(PROCESSED_ROOT)

    for split in SPLIT_RATIOS:
        for label in CLASS_MAP.values():
            (PROCESSED_ROOT / split / label).mkdir(parents=True, exist_ok=True)

    generated_counts = {split: Counter() for split in SPLIT_RATIOS}
    for label, paths in unique_by_class.items():
        for split, split_paths in stratified_split(paths).items():
            destination = PROCESSED_ROOT / split / label
            for source in split_paths:
                shutil.copy2(source, destination / source.name)
                generated_counts[split][label] += 1

    actual_counts = {split: Counter() for split in SPLIT_RATIOS}
    for split in SPLIT_RATIOS:
        for label in CLASS_MAP.values():
            actual_counts[split][label] = sum(1 for path in (PROCESSED_ROOT / split / label).iterdir() if path.is_file())

    print("RAW DATASET")
    print(f"YAWN: {raw_counts['yawn']}")
    print(f"NO_YAWN: {raw_counts['no_yawn']}")
    print(f"TOTAL: {sum(raw_counts.values())}")
    print(f"Skipped corrupted files: {len(skipped_corrupt)}")
    print(f"Duplicate files excluded: {len(duplicate_files)}")
    print_counts("\nPROCESSED DATASET", actual_counts)
    if generated_counts != actual_counts:
        raise RuntimeError("Generated split counts do not match filesystem counts")
    MANIFEST_PATH.write_text(json.dumps({
        "seed": SEED,
        "raw_counts": dict(raw_counts),
        "processed_counts": {split: dict(actual_counts[split]) for split in actual_counts},
        "skipped_corrupt": [str(path) for path in skipped_corrupt],
        "duplicates_excluded": [str(path) for path in duplicate_files],
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
