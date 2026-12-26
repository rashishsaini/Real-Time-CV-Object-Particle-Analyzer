"""Image preprocessing and threshold based particle segmentation."""

import cv2
import numpy as np


def preprocess_image(image, denoise_strength=0, use_clahe=False,
                     clahe_clip_limit=2.0, clahe_tile_grid_size=(8, 8)):
    """Convert an 8-bit grayscale or RGB image to preprocessed grayscale.

    Denoising is disabled when ``denoise_strength`` is zero. CLAHE is applied
    only when ``use_clahe`` is true.
    """
    return _preprocess_stages(image, denoise_strength, use_clahe,
                              clahe_clip_limit, clahe_tile_grid_size)["Contrast enhanced"]


def _preprocess_stages(image, denoise_strength, use_clahe,
                       clahe_clip_limit=2.0, clahe_tile_grid_size=(8, 8)):
    source = np.asarray(image)
    if source.dtype != np.uint8:
        raise ValueError("Image must use 8-bit unsigned integer values")
    if source.ndim == 2:
        gray = source.copy()
    elif source.ndim == 3 and source.shape[2] == 3:
        gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError("Image must be grayscale or RGB")

    if isinstance(denoise_strength, bool) or not isinstance(denoise_strength, (int, float)) or denoise_strength < 0:
        raise ValueError("denoise_strength must be a nonnegative number")
    if not isinstance(use_clahe, bool):
        raise ValueError("use_clahe must be a boolean")
    if use_clahe:
        if not isinstance(clahe_clip_limit, (int, float)) or clahe_clip_limit <= 0:
            raise ValueError("clahe_clip_limit must be positive")
        if (not isinstance(clahe_tile_grid_size, (tuple, list)) or len(clahe_tile_grid_size) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in clahe_tile_grid_size)):
            raise ValueError("clahe_tile_grid_size must contain two positive integers")
    stages = {"Grayscale": gray.copy()}
    if denoise_strength > 0:
        gray = cv2.fastNlMeansDenoising(gray, None, float(denoise_strength))
    stages["Denoised"] = gray.copy()
    if use_clahe:
        clahe = cv2.createCLAHE(float(clahe_clip_limit), tuple(clahe_tile_grid_size))
        gray = clahe.apply(gray)
    stages["Contrast enhanced"] = gray.copy()
    return stages


def segment_particles(image, threshold=None, particle_polarity="dark",
                      denoise_strength=0, use_clahe=False, crop=None,
                      morphology_kernel=3, open_iterations=1, close_iterations=1,
                      return_intermediates=False):
    """Return an int32 label mask (0 background, positive particle labels).

    ``threshold=None`` uses Otsu's method; otherwise the value is a manual
    8-bit threshold. ``particle_polarity`` is ``"dark"`` or ``"light"``.
    ``crop`` is an optional ``(x, y, width, height)`` processing region. Pixels
    outside it remain background in the full-sized returned label mask.
    Morphological opening and closing can be disabled by setting the
    corresponding iteration count to zero.
    When ``return_intermediates`` is true, return ``(labels, stages)`` where
    stages contains the grayscale, preprocessing, binary, and cleaned images.
    """
    stages = _preprocess_stages(image, denoise_strength, use_clahe)
    gray = stages["Contrast enhanced"]
    full_height, full_width = gray.shape
    if particle_polarity not in ("dark", "light"):
        raise ValueError("particle_polarity must be 'dark' or 'light'")
    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 255:
            raise ValueError("threshold must be None or a number from 0 to 255")
        threshold = int(threshold)
    if crop is not None:
        if (not isinstance(crop, (tuple, list)) or len(crop) != 4
                or any(isinstance(v, bool) or not isinstance(v, int) for v in crop)):
            raise ValueError("crop must be (x, y, width, height) integers")
        x, y, width, height = crop
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > gray.shape[1] or y + height > gray.shape[0]:
            raise ValueError("crop must be a positive region within the image")
        gray = gray[y:y + height, x:x + width]
    else:
        x, y = 0, 0

    for name, value in (("open_iterations", open_iterations), ("close_iterations", close_iterations)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if morphology_kernel is not None:
        if (isinstance(morphology_kernel, bool) or not isinstance(morphology_kernel, int)
                or morphology_kernel <= 0 or morphology_kernel % 2 == 0):
            raise ValueError("morphology_kernel must be a positive odd integer or None")

    if threshold is None:
        mode = cv2.THRESH_BINARY_INV if particle_polarity == "dark" else cv2.THRESH_BINARY
        actual_threshold, binary = cv2.threshold(gray, 0, 255, mode | cv2.THRESH_OTSU)
    else:
        mode = cv2.THRESH_BINARY_INV if particle_polarity == "dark" else cv2.THRESH_BINARY
        actual_threshold, binary = cv2.threshold(gray, threshold, 255, mode)
    threshold_stage = binary.copy()

    if morphology_kernel is not None and (open_iterations or close_iterations):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morphology_kernel, morphology_kernel))
        if open_iterations:
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=open_iterations)
        if close_iterations:
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=close_iterations)
    cleaned_stage = binary.copy()

    _, labels = cv2.connectedComponents(binary, connectivity=8)
    result = np.zeros((full_height, full_width), dtype=np.int32)
    threshold_full = np.zeros((full_height, full_width), dtype=np.uint8)
    cleaned_full = np.zeros((full_height, full_width), dtype=np.uint8)
    if crop is None:
        result[:, :] = labels
        threshold_full[:, :] = threshold_stage
        cleaned_full[:, :] = cleaned_stage
    else:
        result[y:y + labels.shape[0], x:x + labels.shape[1]] = labels
        threshold_full[y:y + threshold_stage.shape[0], x:x + threshold_stage.shape[1]] = threshold_stage
        cleaned_full[y:y + cleaned_stage.shape[0], x:x + cleaned_stage.shape[1]] = cleaned_stage
    stages["Threshold mask"] = threshold_full
    stages["Cleaned mask"] = cleaned_full
    if return_intermediates:
        stages["threshold_value"] = float(actual_threshold)
        return result, stages
    return result
