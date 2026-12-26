"""Pixel-to-micron calibration helpers."""

import math


def calibrate_scale(pixel_length, length_microns):
    """Return microns per pixel for a scale bar with the given dimensions."""
    if isinstance(pixel_length, bool) or isinstance(length_microns, bool):
        raise ValueError("Scale bar lengths must be positive finite numbers")
    try:
        pixels = float(pixel_length)
        microns = float(length_microns)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Scale bar lengths must be positive finite numbers") from exc
    if not math.isfinite(pixels) or not math.isfinite(microns) or pixels <= 0 or microns <= 0:
        raise ValueError("Scale bar lengths must be positive finite numbers")
    return microns / pixels
