"""Local synthetic checks for the EMPS preparation and error calculations."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate import compare_instances
from prepare_emps import instance_polygons, prepare_dataset, split_by_doi


def test_instance_polygon_uses_largest_piece_and_normalizes_coordinates():
    labels = np.zeros((40, 60), dtype=np.uint16)
    labels[5:22, 7:25] = 1
    labels[30:34, 48:53] = 1  # second, smaller disconnected piece of the same instance
    labels[26:35, 30:40] = 2
    polygons = instance_polygons(labels)
    assert len(polygons) == 2
    first = polygons[0]
    xs, ys = first[::2], first[1::2]
    assert max(xs) < 0.5  # the small far-right component was discarded
    assert min(xs) >= 0 and max(xs) <= 1
    assert min(ys) >= 0 and max(ys) <= 1
    assert len(first) >= 6


def _make_dataset(root: Path):
    (root / "images").mkdir(parents=True)
    (root / "segmaps").mkdir()
    train_ids = ["leak"] + [f"sample{i:02d}" for i in range(20)]
    test_ids = ["heldout"]
    rows = []
    for image_id in train_ids + test_ids:
        image = np.full((32, 32), 180, dtype=np.uint8)
        labels = np.zeros((32, 32), dtype=np.uint16)
        cv2.circle(image, (12, 16), 6, 40, -1)
        cv2.circle(image, (25, 23), 3, 60, -1)
        cv2.circle(labels, (12, 16), 6, 1, -1)
        cv2.circle(labels, (25, 23), 3, 2, -1)
        cv2.imwrite(str(root / "images" / f"{image_id}.png"), image)
        cv2.imwrite(str(root / "segmaps" / f"{image_id}.png"), labels)
        if image_id in ("leak", "heldout"):
            doi = "doi_test"
        else:
            sample_number = int(image_id[-2:])
            doi = f"doi_{sample_number // 2:02d}"
        rows.append((f"{image_id}.png", doi, "gr1", "[]"))
    (root / "train.csv").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (root / "test.csv").write_text("\n".join(test_ids) + "\n", encoding="utf-8")
    with (root / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "doi", "locator", "regions"])
        writer.writerows(rows)


def test_prepare_emps_keeps_test_and_groups_validation_by_doi(tmp_path):
    dataset = tmp_path / "emps"
    output = tmp_path / "prepared"
    _make_dataset(dataset)
    manifest = prepare_dataset(dataset, output, seed=17, overlay_count=10)

    assert manifest["test_ids"] == ["heldout"]
    assert manifest["excluded_train_ids_with_test_doi"] == ["leak"]
    assert len(manifest["val_ids"]) == 2  # nearest DOI-group size to 15% of 20
    assert set(manifest["split_doi"]["train"]).isdisjoint(manifest["split_doi"]["val"])
    assert set(manifest["split_doi"]["train"]).isdisjoint(manifest["split_doi"]["test"])
    assert set(manifest["split_doi"]["val"]).isdisjoint(manifest["split_doi"]["test"])
    assert (output / "images" / "test" / "heldout.png").is_file()
    assert (output / "labels" / "test" / "heldout.txt").is_file()
    assert len(list((output / "overlays").glob("*.png"))) == 10
    yaml = (output / "data.yaml").read_text(encoding="utf-8")
    assert "  0: particle" in yaml
    label_rows = (output / "labels" / "test" / "heldout.txt").read_text().strip().splitlines()
    assert len(label_rows) == 2
    assert json.loads((output / "splits.json").read_text())["test_ids"] == ["heldout"]


def test_split_by_doi_is_fixed_seed_and_keeps_test_ids():
    train = [f"i{i}" for i in range(12)]
    test = ["test"]
    dois = {f"i{i}": f"doi{i // 2}" for i in range(12)}
    dois["test"] = "test-doi"
    result1 = split_by_doi(train, test, dois, seed=101)
    result2 = split_by_doi(train, test, dois, seed=101)
    assert result1 == result2
    assert result1[2] == test
    assert set(dois[i] for i in result1[0]).isdisjoint(dois[i] for i in result1[1])


def test_split_by_doi_still_makes_a_nonempty_validation_group():
    train, val, test, excluded = split_by_doi(
        ["a", "b", "c"], [], {"a": "large", "b": "large", "c": "small"},
        val_fraction=0.15, seed=7,
    )
    assert val == ["c"]
    assert set(train).isdisjoint(val)
    assert test == [] and excluded == []


def test_compare_instances_reports_count_and_matched_diameter_error():
    ground_truth = np.zeros((30, 40), dtype=np.uint16)
    prediction = np.zeros((30, 40), dtype=np.int32)
    cv2.circle(ground_truth, (10, 15), 5, 1, -1)
    cv2.circle(prediction, (10, 15), 5, 1, -1)
    cv2.circle(prediction, (30, 15), 3, 2, -1)
    result = compare_instances(ground_truth, prediction)
    assert result["ground_truth_count"] == 1
    assert result["predicted_count"] == 2
    assert result["count_error"] == 1
    assert result["matched_diameter_pairs"] == 1
    assert result["mean_absolute_diameter_error_px"] == 0
