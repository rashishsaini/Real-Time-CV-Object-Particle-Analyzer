"""Known-value checks for number-weighted size statistics and CDF data."""

import numpy as np
import pytest

from analyzer.stats import size_distribution, summarize_sizes


def test_summary_matches_known_number_weighted_values():
    result = summarize_sizes([1, 2, 3, 4, 5])
    assert result["count"] == 5
    assert result["mean"] == pytest.approx(3.0)
    assert result["median"] == pytest.approx(3.0)
    assert result["d10"] == pytest.approx(1.4)
    assert result["d50"] == pytest.approx(3.0)
    assert result["d90"] == pytest.approx(4.6)


def test_summary_weights_each_particle_once():
    result = summarize_sizes([1, 1, 10])
    assert result["mean"] == pytest.approx(4.0)
    assert result["median"] == pytest.approx(1.0)


def test_empty_and_single_particle_summaries_are_defined():
    empty = summarize_sizes([])
    assert empty == {"count": 0, "mean": None, "median": None,
                     "d10": None, "d50": None, "d90": None}
    single = summarize_sizes([2.5])
    assert single == {"count": 1, "mean": 2.5, "median": 2.5,
                      "d10": 2.5, "d50": 2.5, "d90": 2.5}


def test_cumulative_distribution_is_sorted_and_reaches_one():
    result = size_distribution([3, 1, 2])
    np.testing.assert_array_equal(result["diameters"], [1, 2, 3])
    np.testing.assert_allclose(result["cumulative_fraction"], [1 / 3, 2 / 3, 1])
    empty = size_distribution([])
    assert empty["diameters"].size == 0
    assert empty["cumulative_fraction"].size == 0


@pytest.mark.parametrize("values", [[-1, 2], [1, np.nan], [np.inf], ["bad"]])
def test_stats_reject_invalid_diameters(values):
    with pytest.raises(ValueError):
        summarize_sizes(values)
