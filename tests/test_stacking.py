"""Small real cache files exercise the same fit, replay and scoring path as the benchmark."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

import bench.pipeline as pipeline
import bench.stacking as stacking
from bench.data import Dataset, Task
from bench.ensembles import members


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "PRED_DIR", tmp_path)
    y = np.array([1., 4., 3., 4., 8., 12., 8., 12., 8., 12., 8., 12., 8., 12.])
    ds = Dataset("example", "D", 1, 2, 2, [y], ["a"], [pd.Timestamp("2000-01-01")],
                 [Task(0, 0, 10), Task(0, 1, 12)], [Task(0, -1, 8), Task(0, -2, 6), Task(0, -3, 4)])
    for i, p in enumerate(members()):
        # Model 0 has better tails, all three have exactly the same point forecast.
        q = [8.] * 4 + [10.] + [12.] * 4 if i == 0 else [10.] * 9
        write_cache(ds, p, np.tile(q, (3, 2, 1)), np.tile(q, (2, 2, 1)))
    return ds


def write_cache(ds, p, val, test):
    folder = pipeline.PRED_DIR / p.run_key / p.model
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{ds.name}.npz", val=val, test=test, val_tasks=pipeline.task_index(ds.val_tasks))


def test_learns_tail_skill_even_when_point_forecasts_tie(sample):
    fit = stacking.fit_stacker(sample)
    assert fit.status == "fitted"
    assert fit.observations == 6
    assert fit.spec.weights[0] > 0.8
    assert min(fit.spec.weights) >= 0
    assert sum(fit.spec.weights) == pytest.approx(1)
    assert fit.stack_val_crps < fit.mean_val_crps
    q = pipeline.forecast(fit.spec, sample)
    assert q.shape == (2, 2, 9)
    assert (np.diff(q, axis=-1) >= 0).all()


def test_joint_fit_recovers_complementary_members(sample):
    # Two independent errors cancel at weights (0.50, 0.30, 0.20).
    y = np.array([8., 12.])
    for p, bias in zip(members(), [[0.5, -0.3], [-0.5, 0.7], [-0.5, -0.3]]):
        q = np.tile((y + bias)[:, None], (3, 1, 9))
        write_cache(sample, p, q, q[:2])
    fit = stacking.fit_stacker(sample)
    np.testing.assert_allclose(fit.spec.weights, [0.5, 0.3, 0.2], atol=1e-5)
    assert fit.stack_val_crps < 1e-6


def test_test_values_and_predictions_cannot_change_fit(sample):
    before = stacking.fit_stacker(sample)
    sample.series[0][10:] = -1e6
    for p in members():
        write_cache(sample, p, pipeline.forecast(p, sample, "val"), np.full((2, 2, 9), -100.))
    assert stacking.fit_stacker(sample) == before


def test_guard_rejects_overlapping_validation_even_if_first_test_was_sampled_out(sample):
    sample.tasks = sample.tasks[1:]
    sample.val_tasks = [Task(0, -1, 9)]
    with pytest.raises(ValueError, match="overlap"):
        stacking.fit_stacker(sample)


def test_stale_validation_cache_is_not_a_median_fallback(sample):
    sample.val_tasks.reverse()
    with pytest.raises(FileNotFoundError, match="current validation windows"):
        stacking.fit_stacker(sample)


def test_no_validation_is_an_explicit_median_fallback(sample):
    sample.val_tasks = []
    rows, run = stacking.evaluate(sample)
    assert run["status"] == "median_no_validation"
    assert run["spec"]["ensemble"] == "median"
    assert rows[0]["crps"] == rows[2]["crps"]


@pytest.mark.parametrize("target", [0., np.nan])
def test_undefined_validation_crps_falls_back_to_median(sample, target):
    sample.series[0][4:10] = target
    fit = stacking.fit_stacker(sample)
    assert fit.status == "median_undefined_validation_crps"
    assert fit.spec.combine == "median"


def test_missing_targets_are_ignored_and_perfect_mean_is_retained(sample):
    sample.series[0][4:10] = 10.
    sample.series[0][4] = np.nan
    for p in members():
        write_cache(sample, p, np.full((3, 2, 9), 10.), np.full((2, 2, 9), 10.))
    fit = stacking.fit_stacker(sample)
    assert fit.status == "perfect_mean" and fit.observations == 5
    np.testing.assert_allclose(fit.spec.weights, [1/3] * 3)


@pytest.mark.parametrize("invalid", [np.full((3, 2, 9), np.nan), np.ones((3, 2, 8))])
def test_invalid_member_cache_is_rejected(sample, invalid):
    write_cache(sample, members()[0], invalid, np.ones((2, 2, 9)))
    with pytest.raises(ValueError, match="cache"):
        stacking.fit_stacker(sample)


def test_reports_and_json_replay(sample, tmp_path, monkeypatch):
    monkeypatch.setattr(stacking, "dataset_names", lambda: [sample.name])
    monkeypatch.setattr(stacking, "load_dataset", lambda name: sample)
    monkeypatch.setattr(sys, "argv", ["stacking", "--out", str(tmp_path)])
    stacking.main()
    run = json.loads((tmp_path / "fits.json").read_text())["fits"][sample.name]
    spec = pipeline.from_json(run["spec"])
    assert spec == stacking.fit_stacker(sample).spec
    results = pd.read_csv(tmp_path / "per_dataset.csv").set_index("method")
    summary = pd.read_csv(tmp_path / "summary.csv").set_index("method")
    assert set(results.index) == {"median", "mean", "stacking"}
    assert (results.mae == 2.).all() and (results.rmse == 2.).all()
    assert summary.loc["stacking", "wins_vs_median"] == 1
    assert summary.loc["stacking", "change_vs_mean_pct"] < 0
    assert summary.lo_vs_mean_pct.isna().all()


def test_optimizer_failure_uses_median(sample, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(stacking, "minimize", lambda *args, **kwargs: SimpleNamespace(success=False))
    fit = stacking.fit_stacker(sample)
    assert fit.status == "median_optimizer_failed"
    assert fit.spec.combine == "median"


def test_comparisons_use_same_datasets_and_handle_missing_scores(sample):
    rows, _ = stacking.evaluate(sample)
    extra = [dict(row, dataset="undefined", rel_crps=np.nan if row["method"] == "mean" else 2.) for row in rows]
    summary = stacking.summarize(pd.DataFrame(rows + extra))
    assert (summary.crps_datasets == 1).all()
    assert (summary.mase_datasets == 2).all()
    assert summary.lo_vs_median_pct.isna().all()
