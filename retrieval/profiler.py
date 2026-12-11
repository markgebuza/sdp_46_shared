
"""Extract statistical features from time-series datasets."""

import numpy as np


def profile_series(series, season=1):
    """Extract features from a single time series."""
    x = np.asarray(series, dtype=float).reshape(-1)

    if len(x) == 0:
        raise ValueError("Empty time series")

    valid = np.isfinite(x)
    missing_rate = 1.0 - valid.mean()

    if not valid.any():
        raise ValueError("No valid observations")

    # Interpolate missing observations
    t = np.arange(len(x))
    x = np.interp(t, t[valid], x[valid])

    mean = float(np.mean(x))
    std = float(np.std(x))

    # Normalize to compare different scales
    z = (x - mean) / (std + 1e-8)

    # Trend strength
    trend = 0.0
    if len(z) > 1:
        trend = float(
            np.polyfit(np.linspace(0, 1, len(z)), z, 1)[0]
        )

    # Seasonal autocorrelation
    seasonality = 0.0
    if season > 1 and len(z) > 2 * season:
        a, b = z[:-season], z[season:]
        if np.std(a) > 1e-8 and np.std(b) > 1e-8:
            seasonality = float(np.corrcoef(a, b)[0, 1])

    # Outlier proportion
    outlier_rate = float(np.mean(np.abs(z) > 3))

    return {
        "length": float(len(x)),
        "trend": trend,
        "seasonality": seasonality,
        "missing_rate": float(missing_rate),
        "outlier_rate": outlier_rate,
        "variability": float(std / (np.mean(np.abs(x)) + 1e-8)),
    }


def profile_dataset(dataset):
    """Aggregate features using history before evaluation windows."""
    profiles = []

    for series in dataset.series:
        end = len(series) - (dataset.windows + 1) * dataset.horizon
        if end <= 0:
            continue

        history = np.asarray(series[:end], dtype=float)

        if np.isfinite(history).any():
            profiles.append(
                profile_series(history, dataset.season)
            )

    if not profiles:
        raise ValueError("No usable series in dataset")

    return {
        key: float(np.median([p[key] for p in profiles]))
        for key in profiles[0]
    }
