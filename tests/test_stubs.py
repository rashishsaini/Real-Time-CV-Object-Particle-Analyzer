"""Checks for implemented image input and calibration plus remaining stubs."""

from io import BytesIO

import cv2
import numpy as np
import pytest

from analyzer import calibration, io, measure, segment, stats


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (segment.segment_particles, (None,)),
        (measure.measure_particles, (None,)),
        (stats.summarize_sizes, ([],)),
        (stats.size_distribution, ([],)),
    ],
)
def test_unimplemented_processing_functions_are_stubs(function, args):
    with pytest.raises(NotImplementedError):
        function(*args)


def encode_image(image, extension=".png"):
    success, encoded = cv2.imencode(extension, image)
    assert success
    return encoded.tobytes()


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        (np.array([[0, 255]], dtype=np.uint8), [[[0, 0, 0], [255, 255, 255]]]),
        (np.array([[[0, 0, 255, 10]]], dtype=np.uint8), [[[255, 0, 0]]]),
        (np.array([[0, 65535]], dtype=np.uint16), [[[0, 0, 0], [255, 255, 255]]]),
    ],
)
def test_load_image_normalizes_grayscale_rgba_and_16_bit(image, expected):
    result = io.load_image(BytesIO(encode_image(image)))
    assert result.dtype == np.uint8
    assert result.shape == (1, image.shape[1], 3)
    np.testing.assert_array_equal(result, np.asarray(expected, dtype=np.uint8))


def test_load_image_accepts_tiff_bytes():
    image = np.array([[[20, 40, 80]]], dtype=np.uint8)
    result = io.load_image(encode_image(image, ".tiff"))
    np.testing.assert_array_equal(result, [[[80, 40, 20]]])


def test_load_image_accepts_jpeg_bytes():
    result = io.load_image(encode_image(np.full((2, 3, 3), 120, dtype=np.uint8), ".jpg"))
    assert result.dtype == np.uint8
    assert result.shape == (2, 3, 3)


@pytest.mark.parametrize("source", [None, b"", b"not an image", object()])
def test_load_image_rejects_invalid_sources(source):
    with pytest.raises(ValueError):
        io.load_image(source)


@pytest.mark.parametrize("pixels,microns", [(0, 10), (-1, 10), (10, 0), (10, -2), (float("nan"), 1), (1, float("inf")), ("bad", 2), (True, 2)])
def test_calibration_rejects_invalid_lengths(pixels, microns):
    with pytest.raises(ValueError):
        calibration.calibrate_scale(pixels, microns)


def test_calibration_returns_microns_per_pixel():
    assert calibration.calibrate_scale(200, 50) == 0.25
