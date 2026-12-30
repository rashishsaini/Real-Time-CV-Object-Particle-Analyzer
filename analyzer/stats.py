"""Number-weighted particle size statistics and empirical CDF data."""

import numpy as np


def _validated_sizes(sizes) -> np.ndarray:
    try:
        values = np.asarray(sizes, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("sizes must be finite nonnegative numbers") from exc
    if values.ndim == 0:
        values = values.reshape(1)
    else:
        values = values.ravel()
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("sizes must be finite nonnegative numbers")
    return values


def summarize_sizes(sizes) -> dict:
    """Return particle count and number-weighted mean, median, D10, D50, D90.

    Percentiles use NumPy's linear interpolation. Empty input yields ``None``
    for each diameter statistic; a single particle yields its size for all five.
    """
    values = _validated_sizes(sizes)
    if values.size == 0:
        return {"count": 0, "mean": None, "median": None,
                "d10": None, "d50": None, "d90": None}
    d10, d50, d90 = np.percentile(values, [10, 50, 90], method="linear")
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "d10": float(d10),
        "d50": float(d50),
        "d90": float(d90),
    }


def size_distribution(sizes) -> dict:
    """Return sorted diameters and cumulative number fractions for plotting."""
    values = np.sort(_validated_sizes(sizes))
    if values.size == 0:
        return {"diameters": values, "cumulative_fraction": np.empty(0, dtype=np.float64)}
    return {
        "diameters": values,
        "cumulative_fraction": np.arange(1, values.size + 1, dtype=np.float64) / values.size,
    }
