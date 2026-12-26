"""Image preprocessing and threshold based particle segmentation."""

import cv2
import numpy as np


def preprocess_image(image, denoise_strength=0, use_clahe=False,
                     clahe_clip_limit=2.0, clahe_tile_grid_size=(8, 8),
                     illumination_correction=False, particle_polarity="dark",
                     illumination_kernel=101):
    """Convert an 8-bit grayscale or RGB image to preprocessed grayscale.

    Denoising is disabled when ``denoise_strength`` is zero. CLAHE is applied
    only when ``use_clahe`` is true.
    """
    return _preprocess_stages(image, denoise_strength, use_clahe,
                              clahe_clip_limit, clahe_tile_grid_size,
                              illumination_correction, particle_polarity,
                              illumination_kernel)["Contrast enhanced"]


def _preprocess_stages(image, denoise_strength, use_clahe,
                       clahe_clip_limit=2.0, clahe_tile_grid_size=(8, 8),
                       illumination_correction=False, particle_polarity="dark",
                       illumination_kernel=101):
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
    if not isinstance(illumination_correction, bool):
        raise ValueError("illumination_correction must be a boolean")
    if particle_polarity not in ("dark", "light"):
        raise ValueError("particle_polarity must be 'dark' or 'light'")
    if (isinstance(illumination_kernel, bool) or not isinstance(illumination_kernel, int)
            or illumination_kernel <= 0 or illumination_kernel % 2 == 0):
        raise ValueError("illumination_kernel must be a positive odd integer")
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
    if illumination_correction:
        shape = (illumination_kernel, illumination_kernel)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, shape)
        operation = cv2.MORPH_CLOSE if particle_polarity == "dark" else cv2.MORPH_OPEN
        border = illumination_kernel // 2
        padded = cv2.copyMakeBorder(gray, border, border, border, border, cv2.BORDER_REFLECT)
        background = cv2.morphologyEx(padded, operation, kernel)[
            border:border + gray.shape[0], border:border + gray.shape[1]
        ]
        if particle_polarity == "dark":
            corrected = gray.astype(np.float32) / np.maximum(background.astype(np.float32), 1.0) * 255.0
        else:
            corrected = gray.astype(np.int16) - background.astype(np.int16)
        gray = np.clip(corrected, 0, 255).astype(np.uint8)
    stages["Illumination corrected"] = gray.copy()
    if use_clahe:
        clahe = cv2.createCLAHE(float(clahe_clip_limit), tuple(clahe_tile_grid_size))
        gray = clahe.apply(gray)
    stages["Contrast enhanced"] = gray.copy()
    return stages


def _watershed_split(binary, peak_separation):
    """Split connected foreground regions at separated distance-map peaks."""
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    diameter = 2 * peak_separation + 1
    local_max = cv2.dilate(distance, np.ones((diameter, diameter), dtype=np.uint8))
    peaks = ((distance > 0) & (distance >= local_max - 1e-5)).astype(np.uint8)
    peak_count, peak_labels = cv2.connectedComponents(peaks, connectivity=8)
    if peak_count <= 1:
        return cv2.connectedComponents(binary, connectivity=8)[1]

    markers = np.zeros(binary.shape, dtype=np.int32)
    markers[binary == 0] = 1
    markers[peaks > 0] = peak_labels[peaks > 0] + 1
    maximum = float(distance.max())
    if maximum <= 0:
        return cv2.connectedComponents(binary, connectivity=8)[1]
    topography = np.clip(255.0 - distance * (255.0 / maximum), 0, 255).astype(np.uint8)
    surface = cv2.cvtColor(topography, cv2.COLOR_GRAY2BGR)
    watershed = cv2.watershed(surface, markers)

    labels = np.zeros(binary.shape, dtype=np.int32)
    for output_label, marker_label in enumerate(sorted(np.unique(watershed[(binary > 0) & (watershed > 1)])), start=1):
        labels[(binary > 0) & (watershed == marker_label)] = output_label
    return labels


def segment_particles(image, threshold=None, particle_polarity="dark",
                      denoise_strength=0, use_clahe=False, crop=None,
                      morphology_kernel=3, open_iterations=1, close_iterations=1,
                      return_intermediates=False, illumination_correction=False,
                      illumination_kernel=101, use_watershed=False,
                      peak_separation=10):
    """Return an int32 label mask (0 background, positive particle labels).

    ``threshold=None`` uses Otsu's method; otherwise the value is a manual
    8-bit threshold. ``particle_polarity`` is ``"dark"`` or ``"light"``.
    ``crop`` is an optional ``(x, y, width, height)`` processing region. Pixels
    outside it remain background in the full-sized returned label mask.
    Morphological opening and closing can be disabled by setting the
    corresponding iteration count to zero. For illumination correction, choose
    an odd ``illumination_kernel`` larger than the biggest particle.
    When ``use_watershed`` is true, distance-transform peaks separated by at
    least ``peak_separation`` pixels seed watershed splitting.
    When ``return_intermediates`` is true, return ``(labels, stages)`` where
    stages contains the grayscale, preprocessing, binary, and cleaned images.
    """
    stages = _preprocess_stages(
        image,
        denoise_strength,
        use_clahe,
        illumination_correction=illumination_correction,
        particle_polarity=particle_polarity,
        illumination_kernel=illumination_kernel,
    )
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
    if not isinstance(use_watershed, bool):
        raise ValueError("use_watershed must be a boolean")
    if isinstance(peak_separation, bool) or not isinstance(peak_separation, int) or peak_separation <= 0:
        raise ValueError("peak_separation must be a positive integer")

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

    if use_watershed:
        labels = _watershed_split(binary, peak_separation)
    else:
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
