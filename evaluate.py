"""Evaluate YOLOv8-seg and OpenCV + watershed on the held-out EMPS test set."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from analyzer.io import load_image
from analyzer.segment import segment_particles
from analyzer.yolo_segment import masks_to_label_mask


def _instances(label_map: np.ndarray) -> list[np.ndarray]:
    return [label_map == value for value in np.unique(label_map) if value != 0]


def _diameter(mask: np.ndarray) -> float:
    return math.sqrt(4.0 * float(np.count_nonzero(mask)) / math.pi)


def compare_instances(ground_truth: np.ndarray, prediction: np.ndarray,
                      match_iou: float = 0.5) -> dict:
    """Return count and matched equivalent-diameter errors in pixels."""
    gt_instances = _instances(ground_truth)
    pred_instances = _instances(prediction)
    pairs = []
    for gt_index, gt_mask in enumerate(gt_instances):
        for pred_index, pred_mask in enumerate(pred_instances):
            intersection = int(np.count_nonzero(gt_mask & pred_mask))
            if intersection == 0:
                continue
            union = int(np.count_nonzero(gt_mask | pred_mask))
            pairs.append((intersection / union, gt_index, pred_index))
    pairs.sort(reverse=True)
    used_gt, used_pred, diameter_errors = set(), set(), []
    for iou, gt_index, pred_index in pairs:
        if iou < match_iou or gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        diameter_errors.append(abs(_diameter(gt_instances[gt_index]) - _diameter(pred_instances[pred_index])))

    gt_count = len(gt_instances)
    pred_count = len(pred_instances)
    return {
        "ground_truth_count": gt_count,
        "predicted_count": pred_count,
        "count_error": pred_count - gt_count,
        "absolute_count_error": abs(pred_count - gt_count),
        "matched_diameter_pairs": len(diameter_errors),
        "mean_absolute_diameter_error_px": float(np.mean(diameter_errors)) if diameter_errors else None,
    }


def _synchronize(device: str) -> None:
    if device != "cpu":
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass


def _yolo_label_mask(result, image_shape, confidence: float) -> np.ndarray:
    if result.masks is None:
        return np.zeros(image_shape[:2], dtype=np.int32)
    masks = result.masks.data.detach().cpu().numpy()
    if result.boxes is None or result.boxes.conf is None:
        scores = np.ones((len(masks),), dtype=np.float32)
    else:
        scores = result.boxes.conf.detach().cpu().numpy()
    return masks_to_label_mask(masks, scores, image_shape, confidence)


def evaluate(prepared_dir: Path, dataset_root: Path, weights: Path,
             confidence: float = 0.25, iou: float = 0.7, image_size: int = 640,
             max_det: int = 3000, batch: int = 8, device: str = "0",
             cv_polarity: str = "dark", cv_illumination: bool = False,
             cv_illumination_kernel: int = 101, peak_separation: int = 10,
             match_iou: float = 0.5, output_csv: Path | None = None) -> dict:
    prepared_dir = Path(prepared_dir)
    dataset_root = Path(dataset_root)
    weights = Path(weights)
    test_images = sorted((prepared_dir / "images" / "test").glob("*.png"))
    if not test_images:
        raise FileNotFoundError(f"No prepared test images under {prepared_dir / 'images' / 'test'}")
    if not weights.is_file():
        raise FileNotFoundError(f"Weights file not found: {weights}")

    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(prepared_dir / "data.yaml"),
        split="test",
        imgsz=image_size,
        batch=batch,
        device=device,
        conf=0.001,
        iou=iou,
        max_det=max_det,
        plots=False,
        verbose=False,
    )
    map50 = float(metrics.seg.map50)
    map50_95 = float(metrics.seg.map)

    first = load_image(test_images[0])
    model.predict(
        source=cv2.cvtColor(first, cv2.COLOR_RGB2BGR),
        conf=confidence,
        iou=iou,
        imgsz=image_size,
        max_det=max_det,
        retina_masks=True,
        device=device,
        verbose=False,
    )

    per_image = []
    yolo_times, cv_times = [], []
    for image_path in test_images:
        image_id = image_path.stem
        seg_path = dataset_root / "segmaps" / f"{image_id}.png"
        gt = cv2.imread(str(seg_path), cv2.IMREAD_UNCHANGED)
        if gt is None or gt.ndim != 2 or gt.dtype != np.uint16:
            raise ValueError(f"Missing or invalid uint16 segmap for {image_id}: {seg_path}")
        image = load_image(image_path)
        if gt.shape != image.shape[:2]:
            raise ValueError(f"Image and ground truth sizes differ for {image_id}")

        _synchronize(device)
        start = time.perf_counter()
        results = model.predict(
            source=cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            conf=confidence,
            iou=iou,
            imgsz=image_size,
            max_det=max_det,
            retina_masks=True,
            device=device,
            verbose=False,
        )
        _synchronize(device)
        yolo_seconds = time.perf_counter() - start
        yolo_labels = _yolo_label_mask(results[0], image.shape, confidence)

        start = time.perf_counter()
        cv_labels = segment_particles(
            image,
            particle_polarity=cv_polarity,
            threshold=None,
            morphology_kernel=3,
            open_iterations=1,
            close_iterations=1,
            use_watershed=True,
            peak_separation=peak_separation,
            illumination_correction=cv_illumination,
            illumination_kernel=cv_illumination_kernel,
        )
        cv_seconds = time.perf_counter() - start
        yolo_error = compare_instances(gt, yolo_labels, match_iou)
        cv_error = compare_instances(gt, cv_labels, match_iou)
        yolo_times.append(yolo_seconds)
        cv_times.append(cv_seconds)
        per_image.append({
            "image_id": image_id,
            "yolo_seconds": yolo_seconds,
            "opencv_watershed_seconds": cv_seconds,
            "yolo": yolo_error,
            "opencv_watershed": cv_error,
        })

    def aggregate(method: str) -> dict:
        records = [record[method] for record in per_image]
        diameter_values = [r["mean_absolute_diameter_error_px"] for r in records
                           if r["mean_absolute_diameter_error_px"] is not None]
        pair_count = sum(r["matched_diameter_pairs"] for r in records)
        return {
            "mean_absolute_count_error": float(np.mean([r["absolute_count_error"] for r in records])),
            "mean_signed_count_error": float(np.mean([r["count_error"] for r in records])),
            "matched_diameter_pairs": pair_count,
            "mean_per_image_matched_diameter_error_px": float(np.mean(diameter_values)) if diameter_values else None,
        }

    summary = {
        "test_images": len(test_images),
        "yolo_mask_map50": map50,
        "yolo_mask_map50_95": map50_95,
        "yolo": aggregate("yolo"),
        "opencv_watershed": aggregate("opencv_watershed"),
        "yolo_mean_seconds_per_image": float(np.mean(yolo_times)),
        "opencv_watershed_mean_seconds_per_image": float(np.mean(cv_times)),
        "settings": {
            "weights": str(weights), "confidence": confidence, "iou": iou,
            "image_size": image_size, "max_det": max_det,
            "cv_polarity": cv_polarity, "cv_illumination": cv_illumination,
            "cv_illumination_kernel": cv_illumination_kernel,
            "peak_separation": peak_separation, "match_iou": match_iou,
        },
    }
    if output_csv:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "image_id", "ground_truth_count", "yolo_count", "yolo_count_error",
                "yolo_diameter_error_px", "yolo_seconds", "opencv_count",
                "opencv_count_error", "opencv_diameter_error_px", "opencv_seconds",
            ])
            writer.writeheader()
            for record in per_image:
                writer.writerow({
                    "image_id": record["image_id"],
                    "ground_truth_count": record["yolo"]["ground_truth_count"],
                    "yolo_count": record["yolo"]["predicted_count"],
                    "yolo_count_error": record["yolo"]["count_error"],
                    "yolo_diameter_error_px": record["yolo"]["mean_absolute_diameter_error_px"],
                    "yolo_seconds": record["yolo_seconds"],
                    "opencv_count": record["opencv_watershed"]["predicted_count"],
                    "opencv_count_error": record["opencv_watershed"]["count_error"],
                    "opencv_diameter_error_px": record["opencv_watershed"]["mean_absolute_diameter_error_px"],
                    "opencv_seconds": record["opencv_watershed_seconds"],
                })
        summary["per_image_csv"] = str(output_csv)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="Original EMPS clone, used to read uint16 test segmaps")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="Ultralytics device, for example 0 or cpu")
    parser.add_argument("--cv-polarity", choices=["dark", "light"], default="dark")
    parser.add_argument("--cv-illumination", action="store_true")
    parser.add_argument("--cv-illumination-kernel", type=int, default=101)
    parser.add_argument("--peak-separation", type=int, default=10)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args()
    summary = evaluate(
        args.prepared_dir, args.dataset_root, args.weights,
        args.confidence, args.iou, args.image_size, args.max_det,
        args.batch, args.device, args.cv_polarity, args.cv_illumination,
        args.cv_illumination_kernel, args.peak_separation, args.match_iou,
        args.output_csv,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
