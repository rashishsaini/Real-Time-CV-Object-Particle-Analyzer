"""Ultralytics YOLOv8-seg adapter returning the analyzer's integer label mask."""

from functools import lru_cache
import math

import cv2
import numpy as np


@lru_cache(maxsize=4)
def _load_model(weights_path):
    """Load each weights path once; importing Ultralytics stays lazy."""
    from ultralytics import YOLO

    return YOLO(weights_path)


def _validate_options(weights_path, confidence, iou, image_size, max_det):
    if not isinstance(weights_path, str) or not weights_path.strip():
        raise ValueError("weights_path must be a nonempty path")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be a finite number from 0 to 1")
    if isinstance(iou, bool) or not isinstance(iou, (int, float)) or not math.isfinite(iou) or not 0 <= iou <= 1:
        raise ValueError("iou must be a finite number from 0 to 1")
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
        raise ValueError("image_size must be a positive integer")
    if isinstance(max_det, bool) or not isinstance(max_det, int) or max_det <= 0:
        raise ValueError("max_det must be a positive integer")


def masks_to_label_mask(masks, confidences, image_shape, confidence_threshold=0.0):
    """Convert instance masks to an int32 label image.

    Higher-confidence masks claim overlapping pixels first. Pixels outside all
    masks are zero, and the remaining instance labels are contiguous from one.
    Masks are resized with nearest-neighbor interpolation if needed.
    """
    if not isinstance(image_shape, (tuple, list)) or len(image_shape) < 2:
        raise ValueError("image_shape must provide height and width")
    height, width = image_shape[:2]
    if (isinstance(height, bool) or isinstance(width, bool)
            or not isinstance(height, (int, np.integer)) or not isinstance(width, (int, np.integer))
            or height <= 0 or width <= 0):
        raise ValueError("image_shape height and width must be positive integers")
    if isinstance(confidence_threshold, bool) or not isinstance(confidence_threshold, (int, float)) or not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be a finite number from 0 to 1")

    masks = np.asarray(masks)
    if masks.size == 0:
        masks = np.empty((0, height, width), dtype=np.uint8)
    elif masks.ndim == 2:
        masks = masks[None, ...]
    elif masks.ndim != 3:
        raise ValueError("masks must have shape (instances, height, width)")
    scores = np.asarray(confidences, dtype=np.float32).reshape(-1)
    if len(scores) != len(masks):
        raise ValueError("confidences must contain one score per mask")
    if not np.all(np.isfinite(scores)):
        raise ValueError("confidences must be finite")

    labels = np.zeros((height, width), dtype=np.int32)
    assigned_label = 0
    for index in np.argsort(-scores, kind="stable"):
        if scores[index] < confidence_threshold:
            continue
        mask = masks[index]
        if mask.shape != (height, width):
            mask = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
        foreground = mask > (0.5 if np.issubdtype(mask.dtype, np.floating) else 0)
        unclaimed = foreground & (labels == 0)
        if np.any(unclaimed):
            assigned_label += 1
            labels[unclaimed] = assigned_label
    return labels


def predict_yolo_masks(image, weights_path="yolov8n-seg.pt", confidence=0.25,
                       iou=0.7, image_size=640, max_det=1000):
    """Run YOLOv8-seg and return raw boolean masks plus confidence scores."""
    _validate_options(weights_path, confidence, iou, image_size, max_det)
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("YOLO input must be an 8-bit RGB image")
    model = _load_model(weights_path)
    bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    results = model.predict(
        source=bgr_image,
        conf=float(confidence),
        iou=float(iou),
        imgsz=image_size,
        max_det=max_det,
        retina_masks=True,
        verbose=False,
    )
    if not results or results[0].masks is None:
        return np.empty((0, image.shape[0], image.shape[1]), dtype=bool), np.empty((0,), dtype=np.float32)

    result = results[0]
    masks = result.masks.data.detach().cpu().numpy()
    if result.boxes is None or result.boxes.conf is None:
        confidences = np.ones((len(masks),), dtype=np.float32)
    else:
        confidences = result.boxes.conf.detach().cpu().numpy()
    return masks > 0.5, confidences.astype(np.float32, copy=False)


def segment_yolo(image, weights_path="yolov8n-seg.pt", confidence=0.25,
                 iou=0.7, image_size=640, max_det=1000):
    """Segment an RGB image and return an int32 label mask (0 is background)."""
    masks, confidences = predict_yolo_masks(
        image,
        weights_path=weights_path,
        confidence=confidence,
        iou=iou,
        image_size=image_size,
        max_det=max_det,
    )
    return masks_to_label_mask(masks, confidences, np.asarray(image).shape, confidence)
