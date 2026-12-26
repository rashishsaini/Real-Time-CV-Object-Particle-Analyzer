"""Smoke checks for the image MVP scaffold."""

import pytest

from analyzer import calibration, io, measure, segment, stats


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (io.load_image, ("sample.png",)),
        (calibration.calibrate_scale, (100, 10)),
        (segment.segment_particles, (None,)),
        (measure.measure_particles, (None,)),
        (stats.summarize_sizes, ([],)),
        (stats.size_distribution, ([],)),
    ],
)
def test_processing_functions_are_explicit_stubs(function, args):
    with pytest.raises(NotImplementedError):
        function(*args)
