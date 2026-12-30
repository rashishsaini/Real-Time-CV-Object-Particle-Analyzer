"""Synthetic checks for preprocessing and interchangeable label-mask output."""

import cv2
import numpy as np
import pytest

from analyzer.segment import preprocess_image, segment_particles
from app import _threshold_count_data


def circle_image(polarity="dark"):
    background, foreground = (255, 0) if polarity == "dark" else (0, 255)
    image = np.full((120, 180), background, dtype=np.uint8)
    cv2.circle(image, (45, 60), 12, foreground, -1)
    cv2.circle(image, (125, 60), 18, foreground, -1)
    return image


def test_otsu_labels_generated_dark_circles_with_known_areas():
    labels = segment_particles(circle_image(), particle_polarity="dark")
    values = np.unique(labels)
    assert labels.dtype == np.int32
    assert values[0] == 0
    assert len(values) == 3
    areas = sorted(np.count_nonzero(labels == label) for label in values[1:])
    expected = sorted([np.pi * 12**2, np.pi * 18**2])
    assert areas == pytest.approx(expected, rel=0.12)


def test_manual_threshold_labels_light_particles():
    labels = segment_particles(circle_image("light"), threshold=100, particle_polarity="light")
    assert len(np.unique(labels)) == 3


def test_watershed_splits_overlapping_generated_circles():
    image = np.full((100, 140), 255, dtype=np.uint8)
    cv2.circle(image, (58, 50), 22, 0, -1)
    cv2.circle(image, (82, 50), 22, 0, -1)
    merged = segment_particles(image, threshold=100, morphology_kernel=None)
    split = segment_particles(
        image,
        threshold=100,
        morphology_kernel=None,
        use_watershed=True,
        peak_separation=10,
    )
    assert int(merged.max()) == 1
    assert split.dtype == np.int32
    assert int(split.max()) == 2


def test_segmentation_returns_reusable_intermediate_images():
    image = circle_image()
    labels, stages = segment_particles(image, return_intermediates=True)
    assert labels.shape == image.shape
    assert stages["Grayscale"].shape == image.shape
    assert stages["Denoised"].shape == image.shape
    assert stages["Illumination corrected"].shape == image.shape
    assert stages["Contrast enhanced"].shape == image.shape
    assert stages["Threshold mask"].shape == image.shape
    assert stages["Cleaned mask"].shape == image.shape
    assert 0 <= stages["threshold_value"] <= 255


def test_cached_threshold_sweep_includes_current_value_on_downscaled_image():
    image = cv2.resize(circle_image(), (900, 600), interpolation=cv2.INTER_NEAREST)
    thresholds, counts = _threshold_count_data(
        image, "dark", 0, False, 5, 1, 1, 0.1, 128, False, 51,
        False, 10, 0, False,
        max_dimension=300
    )
    assert 128 in thresholds
    assert len(thresholds) == len(counts)
    assert counts[thresholds.index(128)] == 2


def test_crop_keeps_full_image_alignment_and_excludes_scale_bar_region():
    image = circle_image()
    # The second circle represents content excluded with the scale-bar strip.
    labels = segment_particles(image, crop=(0, 0, 90, 120))
    assert labels.shape == image.shape
    assert len(np.unique(labels)) == 2
    assert np.count_nonzero(labels[:, 90:]) == 0


def test_cleanup_removes_small_noise_component():
    image = circle_image()
    image[10, 10] = 0
    labels = segment_particles(image, morphology_kernel=3)
    assert len(np.unique(labels)) == 3


def test_dark_particle_illumination_correction_flattens_gradient_and_preserves_particles():
    image = np.tile(np.linspace(80, 220, 600, dtype=np.uint8), (120, 1))
    cv2.circle(image, (150, 60), 9, 20, -1)
    cv2.circle(image, (450, 60), 9, 20, -1)
    labels, stages = segment_particles(
        image,
        threshold=160,
        particle_polarity="dark",
        illumination_correction=True,
        illumination_kernel=41,
        morphology_kernel=3,
        return_intermediates=True,
    )
    corrected_background = stages["Illumination corrected"][20:40]
    assert float(corrected_background.std()) < 5.0
    assert int(labels.max()) == 2


def test_light_particle_correction_subtracts_opening_background():
    image = np.tile(np.linspace(60, 180, 180, dtype=np.uint8), (100, 1))
    cv2.circle(image, (45, 50), 8, 250, -1)
    cv2.circle(image, (135, 50), 8, 250, -1)
    labels, stages = segment_particles(
        image,
        threshold=80,
        particle_polarity="light",
        illumination_correction=True,
        illumination_kernel=35,
        return_intermediates=True,
    )
    assert int(labels.max()) == 2
    assert stages["Illumination corrected"].max() > 150


def test_preprocess_rgb_denoise_and_clahe_return_grayscale_uint8():
    rgb = np.repeat(circle_image()[:, :, None], 3, axis=2)
    result = preprocess_image(rgb, denoise_strength=5, use_clahe=True)
    assert result.shape == rgb.shape[:2]
    assert result.dtype == np.uint8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": -1},
        {"threshold": 256},
        {"particle_polarity": "middle"},
        {"crop": (-1, 0, 10, 10)},
        {"crop": (0, 0, 500, 500)},
        {"morphology_kernel": 2},
        {"open_iterations": -1},
        {"illumination_kernel": 10},
        {"peak_separation": 0},
    ],
)
def test_segmentation_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError):
        segment_particles(circle_image(), **kwargs)


@pytest.mark.parametrize("image", [np.zeros((2, 2), dtype=np.uint16), np.zeros((2, 2, 4), dtype=np.uint8)])
def test_preprocessing_rejects_unsupported_images(image):
    with pytest.raises(ValueError):
        preprocess_image(image)
