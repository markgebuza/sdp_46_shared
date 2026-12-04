import numpy as np
import pandas as pd
import pytest

import bench.pipeline as pl
from bench.backtest import (ENSEMBLE, MARGINS, calibrated, conservative_label, conservative_pick, loo_margin,
                            pick, top_k, val_scores, window_scores)
from bench.data import MAX_VAL_SERIES, VAL_WINDOWS, Dataset, Task, val_tasks
from bench.metrics import crps
from bench.pipeline import Pipeline


def test_val_windows_precede_the_test_region_and_cap_series():
    horizon, windows = 4, 2
    series = [np.arange(40.0) + i for i in range(MAX_VAL_SERIES + 10)] + [np.arange(14.0)]
    tasks = [Task(i, w, len(s) - (windows - w) * horizon) for i, s in enumerate(series) for w in range(windows)]
    out = val_tasks(series, tasks, windows, horizon)
    first_test = {t.series: t.start for t in tasks if t.window == 0}
    assert {t.window for t in out} == set(range(-1, -VAL_WINDOWS - 1, -1))
    assert len({t.series for t in out}) == MAX_VAL_SERIES
    for t in out:
        assert t.start >= horizon and t.start + horizon <= first_test[t.series]
    assert out == val_tasks(series, tasks, windows, horizon)  # deterministic


def test_short_series_get_only_the_windows_that_fit():
    series = [np.arange(20.0)]  # 2 test windows of 4 leave 12 points: windows -1 (start 8) and -2 (start 4)
    out = val_tasks(series, [Task(0, 0, 12)], 2, 4)
    assert [(t.window, t.start) for t in out] == [(-1, 8), (-2, 4)]


def test_pick_and_top_k_ignore_nan_and_respect_allowed():
    scores = {"a": 0.3, "b": np.nan, "c": 0.1, ENSEMBLE: 0.05, "d": 0.2}
    assert pick(scores) == ENSEMBLE
    assert pick(scores, ["a", "b", "d"]) == "d"
    assert top_k(scores, 2) == ["c", "d"]


@pytest.fixture
def cached(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "PRED_DIR", tmp_path)
    rng = np.random.default_rng(0)
    series = [rng.normal(10, 1, 30) for _ in range(2)]
    ds = Dataset("toy", "D", 1, 3, 1, series, ["a", "b"], [pd.Timestamp(0)] * 2)
    ds.tasks = [Task(i, 0, 27) for i in range(2)]
    ds.val_tasks = [Task(i, -k, 27 - 3 * k) for k in (1, 2) for i in range(2)]
    val = np.sort(rng.normal(10, 2, (4, 3, 9)), axis=-1)
    (tmp_path / "raw" / "M").mkdir(parents=True)
    np.savez(tmp_path / "raw" / "M" / "toy.npz", test=val[:2], val=val, val_tasks=pl.task_index(ds.val_tasks))
    return ds, val


def test_val_scores_use_the_requested_number_of_windows(cached):
    ds, val = cached
    y = np.stack([ds.target(t) for t in ds.val_tasks])
    assert val_scores(Pipeline("M"), ds, 1) == crps(y[:2], val[:2])
    assert val_scores(Pipeline("M"), ds, 2) == crps(y, val)


def test_stale_validation_forecasts_are_refused(cached):
    ds, _ = cached
    ds.val_tasks = ds.val_tasks[:2]
    with pytest.raises(FileNotFoundError, match="validation windows"):
        pl.forecast(Pipeline("M"), ds, "val")


def test_calibrated_appends_calibration_after_existing_post_steps():
    assert calibrated(Pipeline("M", post=["cap"])).post == (("cap", ()), ("sort", ()), ("calib", ()))


def test_window_scores_score_each_validation_window_separately(cached):
    ds, val = cached
    y = np.stack([ds.target(t) for t in ds.val_tasks])
    np.testing.assert_array_equal(window_scores(Pipeline("M"), ds), [crps(y[:2], val[:2]), crps(y[2:], val[2:])])


def test_conservative_pick_switches_only_on_a_win_in_every_window_by_the_margin():
    windows = {
        "E": np.array([1.0, 1.0, 1.0]),
        "loses_one": np.array([0.5, 0.5, 1.01]),  # big average gain, but loses the last window
        "small": np.array([0.97, 0.98, 0.99]),  # wins every window, 2% on average
        "big": np.array([0.90, 0.95, 0.94]),  # wins every window, 7% on average
    }
    assert conservative_pick(windows, "E", 0.10) == "E"
    assert conservative_pick(windows, "E", 0.05) == "big"
    assert conservative_pick({k: windows[k] for k in ("E", "small", "loses_one")}, "E", 0.0) == "small"
    assert conservative_pick({k: windows[k] for k in ("E", "small")}, "E", 0.03) == "E"


def test_conservative_pick_ignores_non_finite_windows_and_never_picks_all_nan():
    windows = {"E": np.array([1.0, np.nan]), "a": np.array([0.8, 5.0]), "b": np.array([np.nan, np.nan])}
    assert conservative_pick(windows, "E", 0.1) == "a"
    assert conservative_pick({"E": windows["E"], "b": windows["b"]}, "E", 0.0) == "E"


def test_loo_margin_chooses_each_datasets_margin_from_the_other_datasets():
    small, large = MARGINS[0], MARGINS[-1]
    scores = {"d1": (0.5, 0.9), "d2": (0.5, 0.9), "d3": (0.9, 0.1)}  # (score with `small`, with `large`)
    rows = [dict(dataset=d, method=conservative_label("E", m), choice=f"c{m}",
                 rel_crps=s if m == small else l if m == large else 2.0)
            for d, (s, l) in scores.items() for m in MARGINS]
    out = loo_margin(pd.DataFrame(rows), "E").set_index("dataset")
    assert out.loc["d3", "rel_crps"] == 0.9  # d3 prefers `large`, but d1 and d2 prefer `small`
    assert out.loc["d1", "rel_crps"] == 0.9  # d2 + d3: gmean 0.67 with `small` vs 0.30 with `large`
    assert out.method.unique().tolist() == [conservative_label("E", "LOO")]
    assert out.loc["d1", "choice"] == f"c{large} (margin {large:.0%})"
