"""Prepare the EMPS uint16 instance maps as YOLOv8-seg polygon labels."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


def read_ids(path: Path) -> list[str]:
    """Read newline-delimited, headerless EMPS IDs."""
    ids = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if row and row[0].strip():
                ids.append(Path(row[0].strip()).stem)
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate image IDs in {path}")
    return ids


def read_dois(path: Path) -> dict[str, str]:
    """Read filename-to-DOI metadata from the EMPS CSV."""
    result = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"filename", "doi"}.issubset(reader.fieldnames):
            raise ValueError("metadata.csv must contain filename and doi columns")
        for row in reader:
            image_id = Path(row["filename"].strip()).stem
            doi = (row["doi"] or "").strip()
            if not image_id or not doi:
                raise ValueError("metadata.csv contains a blank filename or DOI")
            if image_id in result and result[image_id] != doi:
                raise ValueError(f"Conflicting DOI values for {image_id}")
            result[image_id] = doi
    return result


def split_by_doi(train_ids: list[str], test_ids: list[str], dois: dict[str, str],
                 val_fraction: float = 0.15, seed: int = 2025):
    """Remove test-DOI leakage, then pick a deterministic DOI-grouped val set."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    all_ids = train_ids + test_ids
    missing = sorted(set(all_ids) - set(dois))
    if missing:
        raise ValueError(f"IDs missing from metadata.csv: {', '.join(missing[:10])}")
    test_dois = {dois[image_id] for image_id in test_ids}
    excluded = [image_id for image_id in train_ids if dois[image_id] in test_dois]
    eligible = [image_id for image_id in train_ids if dois[image_id] not in test_dois]

    groups: dict[str, list[str]] = {}
    for image_id in eligible:
        groups.setdefault(dois[image_id], []).append(image_id)
    if len(groups) < 2:
        raise ValueError("Need at least two non-test DOI groups to create train and validation sets")

    target = len(eligible) * val_fraction
    remaining = list(groups)
    rng = random.Random(seed)
    rng.shuffle(remaining)
    val_dois: set[str] = set()
    val_count = 0
    while len(remaining) > 1:
        current_error = abs(target - val_count)
        best_index = min(
            range(len(remaining)),
            key=lambda index: abs(target - (val_count + len(groups[remaining[index]]))),
        )
        next_doi = remaining[best_index]
        next_count = val_count + len(groups[next_doi])
        if abs(target - next_count) >= current_error:
            break
        val_dois.add(next_doi)
        val_count = next_count
        remaining.pop(best_index)

    if not val_dois:
        # Grouping can make every available DOI group larger than the target;
        # choose the smallest group rather than silently creating no validation set.
        val_dois.add(min(groups, key=lambda doi: (len(groups[doi]), doi)))

    val_ids = [image_id for image_id in eligible if dois[image_id] in val_dois]
    train_out = [image_id for image_id in eligible if dois[image_id] not in val_dois]
    if not train_out or not val_ids:
        raise ValueError("Could not form nonempty train and validation splits by DOI")
    return train_out, val_ids, list(test_ids), excluded


def instance_polygons(label_map: np.ndarray, epsilon_ratio: float = 0.002) -> list[list[float]]:
    """Extract one normalized polygon per instance, using its largest contour."""
    if label_map.ndim != 2 or label_map.dtype != np.uint16:
        raise ValueError("Segmentation maps must be single-channel uint16 images")
    if epsilon_ratio < 0:
        raise ValueError("epsilon_ratio must be nonnegative")
    height, width = label_map.shape
    polygons = []
    for instance_id in np.unique(label_map):
        if instance_id == 0:
            continue
        binary = np.ascontiguousarray((label_map == instance_id).astype(np.uint8))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True).reshape(-1, 2)
        if len(approximation) < 3:
            approximation = contour.reshape(-1, 2)
        if len(approximation) < 3:
            continue
        normalized = []
        for x, y in approximation:
            normalized.extend((float(np.clip(x / width, 0.0, 1.0)),
                               float(np.clip(y / height, 0.0, 1.0))))
        polygons.append(normalized)
    return polygons


def _display_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        if image.dtype == np.uint16:
            gray = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        else:
            gray = image.astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        if image.dtype != np.uint8:
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return image.copy()
    raise ValueError("Images must be grayscale or three-channel PNGs")


def _write_overlay(image_path: Path, label_path: Path, output_path: Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    labels = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
    if image is None or labels is None:
        raise ValueError(f"Could not read image or segmentation map for {image_path.stem}")
    canvas = _display_bgr(image)
    rng = np.random.default_rng(int(image_path.stem[:8], 16) if all(c in "0123456789abcdefABCDEF" for c in image_path.stem[:8]) else 0)
    color_layer = canvas.copy()
    contours_all = []
    for instance_id in np.unique(labels):
        if instance_id == 0:
            continue
        binary = (labels == instance_id).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        largest_piece = np.zeros(binary.shape, dtype=np.uint8)
        cv2.drawContours(largest_piece, [contour], -1, 1, thickness=cv2.FILLED)
        color = tuple(int(c) for c in rng.integers(40, 256, size=3))
        color_layer[largest_piece > 0] = color
        contours_all.append(contour)
    overlay = cv2.addWeighted(canvas, 0.55, color_layer, 0.45, 0)
    cv2.drawContours(overlay, contours_all, -1, (0, 255, 0), 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), overlay)


def prepare_dataset(dataset_root: Path, output_dir: Path, val_fraction: float = 0.15,
                    seed: int = 2025, overlay_count: int = 10,
                    epsilon_ratio: float = 0.002) -> dict:
    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)
    train_ids = read_ids(dataset_root / "train.csv")
    test_path = dataset_root / "test.csv"
    test_ids = read_ids(test_path)
    dois = read_dois(dataset_root / "metadata.csv")
    train_ids, val_ids, test_ids, excluded_ids = split_by_doi(
        train_ids, test_ids, dois, val_fraction, seed
    )
    splits = {"train": train_ids, "val": val_ids, "test": test_ids}
    overlay_candidates = []

    for split, image_ids in splits.items():
        image_out = output_dir / "images" / split
        label_out = output_dir / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        for image_id in image_ids:
            image_path = dataset_root / "images" / f"{image_id}.png"
            seg_path = dataset_root / "segmaps" / f"{image_id}.png"
            if not image_path.is_file() or not seg_path.is_file():
                raise FileNotFoundError(f"Missing image or segmap for {image_id}")
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            label_map = cv2.imread(str(seg_path), cv2.IMREAD_UNCHANGED)
            if image is None or label_map is None:
                raise ValueError(f"Could not decode image or segmap for {image_id}")
            if label_map.ndim != 2 or label_map.dtype != np.uint16:
                raise ValueError(f"{seg_path} must be a single-channel uint16 PNG")
            if image.shape[:2] != label_map.shape:
                raise ValueError(f"Image and segmap dimensions differ for {image_id}")
            polygons = instance_polygons(label_map, epsilon_ratio)
            shutil.copy2(image_path, image_out / image_path.name)
            with (label_out / f"{image_id}.txt").open("w", encoding="utf-8", newline="\n") as stream:
                for polygon in polygons:
                    stream.write("0 " + " ".join(f"{value:.6f}" for value in polygon) + "\n")
            if len(overlay_candidates) < overlay_count:
                overlay_candidates.append((image_path, seg_path, image_id))

    data_yaml = output_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {json.dumps(output_dir.resolve().as_posix())}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: particle\n",
        encoding="utf-8",
    )
    for index, (image_path, seg_path, image_id) in enumerate(overlay_candidates, start=1):
        _write_overlay(image_path, seg_path, output_dir / "overlays" / f"{index:02d}_{image_id}.png")

    manifest = {
        "seed": seed,
        "validation_fraction_target": val_fraction,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "excluded_train_ids_with_test_doi": excluded_ids,
        "split_doi": {split: sorted({dois[i] for i in ids}) for split, ids in splits.items()},
    }
    (output_dir / "splits.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test images")
    print(f"Excluded {len(excluded_ids)} training images whose DOI appears in test")
    print(f"Wrote {data_yaml} and {len(overlay_candidates)} overlays")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="EMPS clone containing images/, segmaps/, train.csv, test.csv, metadata.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--overlay-count", type=int, default=10)
    parser.add_argument("--epsilon-ratio", type=float, default=0.002)
    args = parser.parse_args()
    prepare_dataset(args.dataset_root, args.output_dir, args.val_fraction,
                    args.seed, args.overlay_count, args.epsilon_ratio)


if __name__ == "__main__":
    main()
