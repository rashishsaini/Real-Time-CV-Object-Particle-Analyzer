"""Synthetic checks for label-mask particle measurements and filters."""

import cv2
import numpy as np
import pytest

from analyzer.measure import measure_particles


def test_measurements_include_area_diameter_and_rotated_box():
    labels = np.zeros((80, 80), dtype=np.int32)
    rotated_rect = ((40, 40), (24, 10), 32)
    cv2.fillConvexPoly(labels, np.int32(cv2.boxPoints(rotated_rect)), 7)

    result = measure_particles(labels)
    assert len(result) == 1
    particle = result.iloc[0]
    assert particle["particle_id"] == 7
    assert particle["area_px2"] == np.count_nonzero(labels == 7)
    assert particle["equivalent_diameter_px"] == pytest.approx(
        2 * np.sqrt(particle["area_px2"] / np.pi)
    )
    assert particle["rotated_width_px"] >= particle["rotated_height_px"]
    assert particle["rotated_width_px"] == pytest.approx(24, abs=1.5)
    assert particle["rotated_height_px"] == pytest.approx(10, abs=1.5)
    assert "area_um2" not in result.columns


def test_calibration_scales_area_squared_and_lengths_linearly():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[5:10, 5:10] = 1
    result = measure_particles(labels, pixel_to_micron=0.5)
    particle = result.iloc[0]
    assert particle["area_um2"] == particle["area_px2"] * 0.25
    assert particle["equivalent_diameter_um"] == pytest.approx(particle["equivalent_diameter_px"] * 0.5)
    assert particle["rotated_width_um"] == pytest.approx(particle["rotated_width_px"] * 0.5)
    assert particle["rotated_height_um"] == pytest.approx(particle["rotated_height_px"] * 0.5)


def test_minimum_area_and_border_filters_are_applied():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[5:8, 5:8] = 1  # area 9, under threshold
    labels[10:15, 10:15] = 2  # area 25, keep
    labels[0:4, 14:18] = 3  # area 16, touches border

    result = measure_particles(labels, min_area_px=12, exclude_border=True)
    assert result["particle_id"].tolist() == [2]


def test_empty_label_mask_returns_typed_empty_table():
    result = measure_particles(np.zeros((4, 5), dtype=np.int32), pixel_to_micron=0.2)
    assert result.empty
    assert "area_um2" in result.columns
    assert "rotated_height_um" in result.columns


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pixel_to_micron": 0},
        {"pixel_to_micron": float("nan")},
        {"min_area_px": -1},
        {"min_area_px": float("inf")},
        {"exclude_border": 1},
    ],
)
def test_measurement_options_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        measure_particles(np.zeros((5, 5), dtype=np.int32), **kwargs)


@pytest.mark.parametrize("labels", [np.zeros((2, 2), dtype=np.float32), np.zeros((2, 2, 2), dtype=np.int32), -np.ones((2, 2), dtype=np.int32)])
def test_measurements_reject_invalid_label_masks(labels):
    with pytest.raises(ValueError):
        measure_particles(labels)
