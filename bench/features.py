"""Scale-free feature vectors describing a task's history, for choosing a model / preprocessing per task.

Two groups:
- series features: trend, seasonality, autocorrelation, stationarity, distribution, data quality,
  intermittency and context length, computed on the last FEATURE_CTX points of the history.
- landmark features (prefix "lm_"): log MASE of cheap baselines that forecast the last `horizon`
  points of the history from the points before them.

Only the history is used, so features never see the forecast target.
"""

import numpy as np
import pandas as pd
from scipy import signal, stats

from bench.data import Dataset
from bench.metrics import mase, seasonal_error
from bench.transforms import hampel_clip, impute_linear, is_integer_valued

FEATURE_CTX = 1024
NONSEASONAL_TREND_WINDOW = 7
MASE_CAP = 1e3
SES_ALPHAS = np.linspace(0.05, 0.95, 19)
BOXCOX_GRID = np.linspace(-1.0, 2.0, 31)


def _slog(v: float) -> float:
    return float(np.sign(v) * np.log1p(abs(v)))


def _acf(z: np.ndarray, lag: int) -> float:
    if lag < 1 or len(z) <= lag + 1:
        return 0.0
    e = z - z.mean()
    denom = e @ e
    return float(e[:-lag] @ e[lag:] / denom) if denom > 0 else 0.0


def _centered_ma(z: np.ndarray, w: int) -> np.ndarray:
    kernel = np.ones(w) / w if w % 2 else np.r_[0.5, np.ones(w - 1), 0.5] / w
    half = (len(kernel) - 1) // 2
    out = np.full(len(z), np.nan)
    out[half : len(z) - half] = np.convolve(z, kernel, mode="valid")
    return out


def decompose(z: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classical additive decomposition z = trend + seasonal + remainder (edges without a trend dropped)."""
    trend = _centered_ma(z, m if m > 1 else NONSEASONAL_TREND_WINDOW)
    detrended = z - trend
    seasonal = np.zeros(len(z))
    if m > 1:
        phase = np.arange(len(z)) % m
        means = np.array([np.nanmean(detrended[phase == p]) for p in range(m)])
        seasonal = (means - means.mean())[phase]
    valid = np.isfinite(trend)
    return trend[valid], seasonal[valid], (detrended - seasonal)[valid]


def _strength(component: np.ndarray, remainder: np.ndarray) -> float:
    total = np.var(component + remainder)
    return float(max(0.0, 1.0 - np.var(remainder) / total)) if total > 0 else 0.0


def kpss_stat(z: np.ndarray) -> float:
    """Level-stationarity KPSS statistic with a Bartlett long-run variance (large = non-stationary)."""
    n = len(z)
    e = z - z.mean()
    lags = int(4 * (n / 100) ** 0.25)
    lrv = e @ e / n + 2 * sum((1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n for lag in range(1, lags + 1))
    s = np.cumsum(e)
    return float(s @ s / (n**2 * lrv)) if lrv > 0 else 0.0


def guerrero_lambda(x: np.ndarray, m: int) -> float:
    """Box-Cox lambda that makes the block-wise coefficient of variation most stable; 1.0 if undefined."""
    p = max(m, 2)
    k = len(x) // p
    if k < 2 or x.min() <= 0:
        return 1.0
    blocks = x[len(x) - k * p :].reshape(k, p)
    mu, sd = blocks.mean(axis=1), blocks.std(axis=1, ddof=1)
    if not (sd > 0).any():
        return 1.0
    ratios = [sd / mu ** (1 - lam) for lam in BOXCOX_GRID]
    cvs = [r.std() / r.mean() for r in ratios]
    return float(BOXCOX_GRID[int(np.nanargmin(cvs))])


def _longest_flat_run(x: np.ndarray) -> int:
    same = np.r_[False, np.diff(x) == 0, False]
    edges = np.flatnonzero(np.diff(same.astype(int)))
    runs = edges[1::2] - edges[::2]
    return int(runs.max()) + 1 if runs.size else 1


def series_features(history: np.ndarray, season: int, horizon: int) -> dict[str, float]:
    tail = history[-FEATURE_CTX:]
    finite = tail[np.isfinite(tail)]
    x = impute_linear(tail)
    n = len(x)
    m = season if season > 1 and n >= 2 * season else 1
    sd = x.std()
    z = (x - x.mean()) / (sd if sd > 0 else 1.0)

    f = {
        "log_len": np.log(len(history)),
        "log_cycles": np.log(len(history) / season),
        "log_len_over_horizon": np.log(len(history) / horizon),
        "log_season": np.log(season),
        "season_unidentifiable": float(season > 1 and m == 1),
        "frac_missing": 1 - finite.size / n,
        "frac_zero": float((finite == 0).mean()) if finite.size else 0.0,
        "is_integer": float(is_integer_valued(tail)),
        "is_nonneg": float(finite.size > 0 and finite.min() >= 0),
    }

    mean = finite.mean() if finite.size else 0.0
    f["log_cv"] = np.log1p(min(finite.std() / abs(mean), MASE_CAP)) if mean != 0 else np.log1p(MASE_CAP)
    f["skew"] = _slog(stats.skew(z)) if sd > 0 else 0.0
    f["kurtosis"] = _slog(stats.kurtosis(z)) if sd > 0 else 0.0
    f["boxcox_lambda"] = guerrero_lambda(x, m)
    block = max(m, 10)
    k = n // block
    if k >= 2:
        variances = z[n - k * block :].reshape(k, block).var(axis=1)
        means = z[n - k * block :].reshape(k, block).mean(axis=1)
        f["heteroscedasticity"] = variances.std() / variances.mean() if variances.mean() > 0 else 0.0
        f["level_shift_max"] = float(np.abs(np.diff(means)).max())
    else:
        f["heteroscedasticity"] = f["level_shift_max"] = 0.0

    f["outlier_rate"] = float((hampel_clip(x, season) != x).mean())
    f["flat_spot_frac"] = _longest_flat_run(x) / n

    nonzero = finite[finite != 0]
    f["log_adi"] = np.log(finite.size / nonzero.size) if nonzero.size else np.log(max(finite.size, 1))
    f["cv2_nonzero"] = (nonzero.std() / nonzero.mean()) ** 2 if nonzero.size > 1 and nonzero.mean() != 0 else 0.0

    window = m if m > 1 else NONSEASONAL_TREND_WINDOW
    if n > 2 * window:
        trend, seasonal, remainder = decompose(z, m)
        f["trend_strength"] = _strength(trend, remainder)
        f["seasonal_strength"] = _strength(seasonal, remainder) if m > 1 else 0.0
        t = np.linspace(0, 1, len(trend))
        f["trend_curvature"], f["trend_slope"], _ = np.polyfit(t, trend, 2)
        f["remainder_acf1"] = _acf(remainder, 1)
    else:
        f["trend_strength"] = f["seasonal_strength"] = f["trend_curvature"] = f["trend_slope"] = 0.0
        f["remainder_acf1"] = 0.0

    f["acf1"] = _acf(z, 1)
    f["acf_season"] = _acf(z, m) if m > 1 else 0.0
    f["diff1_acf1"] = _acf(np.diff(z), 1)

    power = np.abs(np.fft.rfft(z - z.mean()))[1:] ** 2
    if power.size > 1 and power.sum() > 0:
        p = power / power.sum()
        p = p[p > 0]
        f["spectral_entropy"] = float(-(p * np.log(p)).sum() / np.log(power.size))
        f["log_dominant_period_ratio"] = np.log(n / (np.argmax(power) + 1) / season)
    else:
        f["spectral_entropy"] = 1.0
        f["log_dominant_period_ratio"] = 0.0
    f["log_kpss"] = np.log1p(kpss_stat(z)) if n > 10 else 0.0
    return f


def _ses_forecast(ctx: np.ndarray) -> float:
    best_sse, best_level = np.inf, ctx[-1]
    for alpha in SES_ALPHAS:
        levels = signal.lfilter([alpha], [1, alpha - 1], ctx[1:], zi=[(1 - alpha) * ctx[0]])[0]
        errors = ctx[1:] - np.r_[ctx[0], levels[:-1]]
        sse = errors @ errors
        if sse < best_sse:
            best_sse, best_level = sse, levels[-1]
    return float(best_level)


def landmark_features(history: np.ndarray, season: int, horizon: int) -> dict[str, float]:
    tail = history[-(FEATURE_CTX + horizon) :]
    ctx, target = impute_linear(tail[:-horizon]), tail[-horizon:]
    m = season if len(ctx) > season else 1
    scale = seasonal_error(ctx, m) if len(ctx) > m else np.nan
    if len(ctx) < 3 or not np.isfinite(scale) or scale == 0 or not np.isfinite(target).any():
        return {"lm_" + name: 0.0 for name in ("naive", "snaive", "drift", "mean", "ses")} | {"lm_missing": 1.0}

    h = np.arange(1, horizon + 1)
    forecasts = {
        "naive": np.full(horizon, ctx[-1]),
        "snaive": np.tile(ctx[-m:], -(-horizon // m))[:horizon],
        "drift": ctx[-1] + (ctx[-1] - ctx[0]) / (len(ctx) - 1) * h,
        "mean": np.full(horizon, ctx.mean()),
        "ses": np.full(horizon, _ses_forecast(ctx)),
    }
    out = {"lm_" + name: float(np.log(np.clip(mase(target, fc, scale), 1 / MASE_CAP, MASE_CAP)))
           for name, fc in forecasts.items()}
    return out | {"lm_missing": 0.0}


def task_features(history: np.ndarray, season: int, horizon: int) -> dict[str, float]:
    f = series_features(history, season, horizon) | landmark_features(history, season, horizon)
    return {k: float(np.nan_to_num(v, nan=0.0, posinf=MASE_CAP, neginf=-MASE_CAP)) for k, v in f.items()}


def dataset_features(ds: Dataset) -> pd.DataFrame:
    """One row per test task, from that task's history only."""
    return pd.DataFrame([task_features(ds.history(t), ds.season, ds.horizon) for t in ds.tasks])
