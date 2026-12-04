"""MASE and CRPS (mean weighted quantile loss), following the GIFT-Eval definitions."""

import numpy as np

QUANTILES = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
MEDIAN = 4


def seasonal_error(history: np.ndarray, season: int) -> float:
    diffs = np.abs(history[season:] - history[:-season])
    diffs = diffs[np.isfinite(diffs)]
    return float(diffs.mean()) if diffs.size else np.nan


def mase(target: np.ndarray, point: np.ndarray, scale: float) -> float:
    ok = np.isfinite(target)
    if not ok.any() or not np.isfinite(scale) or scale == 0:
        return np.nan
    return float(np.abs(target[ok] - point[ok]).mean() / scale)


def quantile_loss_sums(targets: np.ndarray, quantiles: np.ndarray) -> tuple[np.ndarray, float]:
    """targets (n, H), quantiles (n, H, 9) -> per-level summed loss (9,), sum |y|. NaN targets ignored."""
    ok = np.isfinite(targets)
    y = np.where(ok, targets, 0.0)[..., None]
    q = np.where(ok[..., None], quantiles, 0.0)
    loss = 2 * np.abs((q - y) * ((y <= q) - QUANTILES))
    return loss.sum(axis=(0, 1)), float(np.abs(y).sum())


def task_quantile_loss(targets: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """targets (n, H), quantiles (n, H, 9) -> (n,) loss summed over steps, averaged over levels.

    Summed over tasks and divided by sum |y| this equals crps(), so ratios of these sums are pooled CRPS ratios.
    """
    ok = np.isfinite(targets)
    y = np.where(ok, targets, 0.0)[..., None]
    q = np.where(ok[..., None], quantiles, 0.0)
    return (2 * np.abs((q - y) * ((y <= q) - QUANTILES))).sum(axis=1).mean(axis=1)


def crps(targets: np.ndarray, quantiles: np.ndarray) -> float:
    """Mean weighted quantile loss over levels 0.1..0.9 (GIFT-Eval's CRPS approximation)."""
    loss, denom = quantile_loss_sums(targets, quantiles)
    return float(np.mean(loss / denom)) if denom > 0 else np.nan


def coverage(targets: np.ndarray, quantiles: np.ndarray, lo: int = 0, hi: int = 8) -> float:
    ok = np.isfinite(targets)
    inside = (targets >= quantiles[..., lo]) & (targets <= quantiles[..., hi])
    return float(inside[ok].mean()) if ok.any() else np.nan


def gmean(values) -> float:
    """Geometric mean ignoring NaN (missing). inf is kept so a blown-up forecast is not hidden."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values) & (values > 0)]
    return float(np.exp(np.log(values).mean())) if values.size else np.nan


def paired_bootstrap(a, b, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Percent change of gmean(a) vs gmean(b) over paired per-dataset scores, with a 95% bootstrap interval
    from resampling datasets. Pairs with a non-finite or non-positive score are dropped."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    d = np.log(a[ok]) - np.log(b[ok])
    if d.size == 0:
        return np.nan, np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, d.size, (n, d.size))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return tuple(float(100 * np.expm1(x)) for x in (d.mean(), lo, hi))
