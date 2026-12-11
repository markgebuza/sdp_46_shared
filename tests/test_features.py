import numpy as np
import pandas as pd
import pytest

from bench.features import guerrero_lambda, kpss_stat, task_features
from bench.meta_eval import (
    dataset_splits,
    evaluate,
    feature_columns,
    knn_select,
    relative_scores,
    split_scores,
)
from bench.metrics import crps, task_quantile_loss

N, SEASON, HORIZON = 600, 12, 12
T = np.arange(N)


def rng():
    return np.random.default_rng(0)


def test_pure_seasonal_series_is_seasonal_and_forecastable():
    f = task_features(10 + np.sin(2 * np.pi * T / SEASON) + 0.1 * rng().normal(size=N), SEASON, HORIZON)
    assert f["seasonal_strength"] > 0.9
    assert f["acf_season"] > 0.9
    assert f["spectral_entropy"] < 0.2
    assert f["log_dominant_period_ratio"] == pytest.approx(0.0, abs=0.05)
    assert f["lm_snaive"] < f["lm_naive"]


def test_white_noise_has_no_structure():
    f = task_features(rng().normal(size=N), SEASON, HORIZON)
    assert f["seasonal_strength"] < 0.2
    assert f["trend_strength"] < 0.3
    assert f["spectral_entropy"] > 0.85
    assert abs(f["acf1"]) < 0.15


def test_linear_trend_is_detected_and_non_stationary():
    f = task_features(0.05 * T + rng().normal(size=N), SEASON, HORIZON)
    assert f["trend_strength"] > 0.9
    assert f["trend_slope"] > 0
    assert f["lm_drift"] < f["lm_mean"]
    assert kpss_stat(0.05 * T + rng().normal(size=N)) > kpss_stat(rng().normal(size=N))


def test_intermittent_counts():
    r = rng()
    x = ((r.random(N) < 0.1) * r.poisson(3, N)).astype(float)
    f = task_features(x, SEASON, HORIZON)
    assert f["frac_zero"] > 0.8
    assert f["log_adi"] > np.log(1.32)
    assert f["is_integer"] == 1.0 and f["is_nonneg"] == 1.0


def test_features_are_scale_free():
    x = 50 + np.sin(2 * np.pi * T / SEASON) + 0.05 * T + rng().normal(size=N)
    a, b = task_features(x, SEASON, HORIZON), task_features(0.001 * x, SEASON, HORIZON)
    for name in a:
        assert a[name] == pytest.approx(b[name], abs=1e-6), name


def test_missing_short_and_constant_series_give_finite_fixed_keys():
    keys = set(task_features(rng().normal(size=N), SEASON, HORIZON))
    gappy = rng().normal(size=N)
    gappy[::7] = np.nan
    for x in (gappy, np.ones(N), rng().normal(size=15), np.full(40, np.nan)):
        f = task_features(x, SEASON, HORIZON)
        assert set(f) == keys
        assert np.isfinite(list(f.values())).all()
    assert task_features(gappy, SEASON, HORIZON)["frac_missing"] == pytest.approx(np.isnan(gappy[-1024:]).mean())
    assert task_features(rng().normal(size=15), SEASON, HORIZON)["season_unidentifiable"] == 1.0


def test_guerrero_picks_log_for_multiplicative_noise():
    x = np.exp(0.01 * T) * (1 + 0.2 * rng().normal(size=N)).clip(0.1)
    assert guerrero_lambda(x, SEASON) < 0.5
    assert guerrero_lambda(np.r_[0.0, x], SEASON) == 1.0


def test_dataset_splits_are_disjoint_and_complete():
    names = [f"d{i}" for i in range(10)]
    for train, test in dataset_splits(names, n_splits=5, test_size=3):
        assert len(test) == 3 and not set(train) & set(test)
        assert sorted(train + test) == sorted(names)


def test_knn_select_picks_neighbours_best_option():
    train_x = np.array([[0.0], [0.1], [10.0], [10.1]])
    train_loss = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_array_equal(knn_select(train_x, train_loss, np.array([[0.05], [9.9]]), k=2), [0, 1])


def synthetic_meta_table(n_datasets=8, tasks=40):
    """Seasonal datasets favour option A on MASE, trending ones option B; CRPS prefers the opposite option,
    so a selector only scores well if it learns from the metric it is evaluated on."""
    r, rows = rng(), []
    for d in range(n_datasets):
        seasonal = d % 2 == 0
        for _ in range(tasks):
            noise = r.normal(size=N)
            x = 10 + 3 * np.sin(2 * np.pi * T / SEASON) + noise if seasonal else 0.05 * T + noise
            good, bad = r.uniform(0.4, 0.6), r.uniform(0.9, 1.1)
            rows.append(task_features(x, SEASON, HORIZON) | {
                "dataset": f"{'seasonal' if seasonal else 'trend'}_{d}",
                "mase::A": good if seasonal else bad,
                "mase::B": bad if seasonal else good,
                "crps::A": bad if seasonal else good,
                "crps::B": good if seasonal else bad,
                "snaive_mase": 1.0,
                "snaive_crps": 1.0,
                "crps_scale": r.uniform(0.5, 2.0),
            })
    return pd.DataFrame(rows)


@pytest.mark.parametrize("metric", ["mase", "crps"])
def test_selector_beats_fixed_choice_on_held_out_synthetic_datasets(metric):
    table = synthetic_meta_table()
    splits = dataset_splits(sorted(table.dataset.unique()), n_splits=5, test_size=2, seed=1)
    results = evaluate(table, splits, {"all features": feature_columns(table)}, k=10, metric=metric)
    wide = split_scores(results)
    np.testing.assert_allclose(wide["kNN on all features"], wide["oracle (best option per task)"])
    assert wide["oracle (best option per task)"].lt(0.6).all()
    mixed = [s for s, (_, test) in enumerate(splits) if len({n.split("_")[0] for n in test}) == 2]
    assert mixed and (wide.loc[mixed, "kNN on all features"] < wide.loc[mixed, "fixed best on train"]).all()


def test_crps_relative_score_is_pooled_ratio_matching_crps():
    r = rng()
    y = r.uniform(1, 5, size=(4, HORIZON))
    q = np.sort(y[..., None] + r.normal(size=(4, HORIZON, 9)), axis=-1)
    q_naive = np.repeat(y[:, :1, None], 9, axis=-1) + np.zeros((1, HORIZON, 1))
    scale = r.uniform(0.5, 2.0, size=4)
    table = pd.DataFrame({
        "dataset": "d", "crps_scale": scale,
        "snaive_crps": task_quantile_loss(y, q_naive) / scale,
    })
    losses = (task_quantile_loss(y, q) / scale)[:, None]
    rel = relative_scores(table, losses, np.zeros(4, dtype=int), "crps")["d"]
    assert rel == pytest.approx(crps(y, q) / crps(y, q_naive))
