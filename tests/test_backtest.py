import numpy as np
import pandas as pd
import pytest

import bench.pipeline as pl
from bench.backtest import ENSEMBLE, calibrated, pick, top_k, val_scores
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
