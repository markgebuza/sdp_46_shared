import json

import numpy as np
import pandas as pd
import pytest

import bench.pipeline as pl
from bench.data import Dataset, Task
from bench.pipeline import PRESETS, Ensemble, Pipeline, from_json, prepare, to_json
from bench.transforms import cap_to_history, scale_spread, sort_quantiles

H = 3


@pytest.mark.parametrize("preset", ["raw", "impute", "log1p", "hampel", "ctx256", "ctx2048"])
def test_presets_keep_their_existing_cache_folder_names(preset):
    assert PRESETS[preset]("M").run_key == preset


def test_run_key_lists_every_setting_that_changes_the_model_input():
    p = Pipeline("M", ctx=2048, pre=["impute", {"name": "hampel", "n_sigmas": 3}], params={"b": True, "a": 1})
    assert p.run_key == "ctx2048+impute+hampel(n_sigmas=3)+a=1+b=True"
    assert Pipeline("M", post=["sort"]).run_key == "raw"


def test_json_round_trip_and_step_forms():
    spec = Ensemble(
        [Pipeline("A", pre=["log1p"], post=[{"name": "cap", "factor": 5}]), Pipeline("B", params={"k": 2})],
        combine="mean",
        post=["sort", "clip0"],
    )
    text = json.dumps(to_json(spec))
    assert from_json(json.loads(text)) == spec
    assert Pipeline("A", pre=["impute"]) == Pipeline("A", pre=[{"name": "impute"}]) == Pipeline("A", pre=[("impute", {})])


@pytest.mark.parametrize(
    "spec",
    [
        {"model": "A", "pre": ["boxcox_typo"]},
        {"model": "A", "post": ["nope"]},
        {"model": "A", "params": {"x": [1, 2]}},
        {"model": "A", "ctx": 0},
        {"ensemble": "max", "members": [{"model": "A"}]},
        {"ensemble": "median", "members": []},
        {"ensemble": "median", "members": [{"model": "A"}, {"model": "B"}], "weights": [1, 1]},
        {"ensemble": "mean", "members": [{"model": "A"}, {"model": "B"}], "weights": [1]},
        {"ensemble": "mean", "members": [{"model": "A"}, {"model": "B"}], "weights": [1, -1]},
        {"ensemble": "mean", "members": [{"model": "A"}, {"model": "B"}], "weights": [0, 0]},
    ],
)
def test_invalid_specs_are_rejected(spec):
    with pytest.raises(ValueError):
        from_json(spec)


def test_prepare_chains_steps_and_records_inverses():
    ctx, inverses = prepare(np.array([0.0, 1.0, 3.0]), 1, Pipeline("M", pre=["log1p", "negate"]))
    np.testing.assert_allclose(ctx, -np.log1p([0.0, 1.0, 3.0]))
    q = np.sort(np.random.default_rng(0).normal(size=(H, 9)), axis=-1)
    out = q
    for inv in reversed(inverses):
        out = inv(out)
    np.testing.assert_allclose(out, np.expm1(-q[..., ::-1]))
    # log1p is skipped (no inverse) when the context has negative values
    ctx, inverses = prepare(np.array([-1.0, 2.0]), 1, Pipeline("M", pre=["log1p"]))
    np.testing.assert_array_equal(ctx, [-1.0, 2.0])
    assert inverses == []


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """A 3-series dataset with cached raw (test + val) and negate forecasts under a temporary PRED_DIR.

    Cached forecasts are stored on the data scale, i.e. with the preprocessing inverses already applied.
    """
    monkeypatch.setattr(pl, "PRED_DIR", tmp_path)
    rng = np.random.default_rng(1)
    series = [rng.normal(5, 1, 20), rng.normal(0, 1, 20), np.round(rng.uniform(0, 9, 20))]
    ds = Dataset("toy", "D", 1, H, 1, series, ["a", "b", "c"], [pd.Timestamp(0)] * 3)
    ds.tasks = [Task(i, 0, 17) for i in range(3)]
    ds.val_tasks = [Task(i, -1, 14) for i in range(3)]
    raw = np.sort(rng.normal(0, 3, (3, H, 9)), axis=-1)
    raw_val = np.sort(rng.normal(0, 3, (3, H, 9)), axis=-1)
    neg = np.sort(rng.normal(0, 3, (3, H, 9)), axis=-1)
    for key, arrays in {"raw": dict(test=raw, val=raw_val, val_tasks=pl.task_index(ds.val_tasks)), "negate": dict(test=neg)}.items():
        (tmp_path / key / "M").mkdir(parents=True)
        np.savez(tmp_path / key / "M" / "toy.npz", **arrays)
    return ds, raw, raw_val, neg


def test_flip_preset_averages_forecasts_of_x_and_of_negated_x(cached):
    ds, raw, _, neg = cached
    np.testing.assert_array_equal(pl.forecast(PRESETS["flip"]("M"), ds), 0.5 * (raw + neg))


def test_post_steps_match_the_transforms(cached):
    ds, raw, raw_val, _ = cached
    nonneg = np.array([True, False, True])
    hist_max = np.array([np.nanmax(s[:17]) for s in ds.series])
    capped = pl.forecast(Pipeline("M", post=[{"name": "cap", "factor": 0.1}]), ds)
    np.testing.assert_array_equal(capped, np.where(nonneg[:, None, None], cap_to_history(raw, hist_max, 0.1), raw))

    val_y = np.stack([ds.target(t) for t in ds.val_tasks])
    factor = pl.fit_spread(Pipeline("M", post=["sort"]), ds)
    best = min(pl.CALIB_GRID, key=lambda f: pl.crps(val_y, scale_spread(sort_quantiles(raw_val), f)))
    assert factor == best
    np.testing.assert_array_equal(pl.forecast(PRESETS["calib"]("M"), ds), scale_spread(sort_quantiles(raw), factor))


def test_median_ensemble_of_pipelines(cached):
    ds, raw, _, neg = cached
    spec = Ensemble([Pipeline("M"), Pipeline("M", post=["sort"]), Pipeline("M", pre=["negate"])])
    expected = np.median(np.stack([raw, sort_quantiles(raw), neg]), axis=0)
    np.testing.assert_array_equal(pl.forecast(spec, ds), expected)


def test_weighted_ensemble_normalises_weights_and_round_trips(cached):
    ds, raw, _, neg = cached
    spec = Ensemble([Pipeline("M"), Pipeline("M", pre=["negate"])], "mean", weights=[3, 1])
    assert spec.weights == (0.75, 0.25)
    assert Ensemble(spec.members, "mean", weights=np.array([3.0, 1.0])) == spec
    np.testing.assert_allclose(pl.forecast(spec, ds), 0.75 * raw + 0.25 * neg)
    assert from_json(json.loads(json.dumps(to_json(spec)))) == spec
    equal = Ensemble([Pipeline("M"), Pipeline("M", pre=["negate"])], "mean", weights=[1, 1])
    np.testing.assert_allclose(pl.forecast(equal, ds), pl.forecast(PRESETS["flip"]("M"), ds))


def test_missing_cache_names_the_run_to_compute(cached):
    ds, *_ = cached
    with pytest.raises(FileNotFoundError, match="ctx2048"):
        pl.forecast(PRESETS["ctx2048"]("M"), ds)


class EchoModel:
    """Forecasts every quantile as the last context value plus the quantile level, and records its calls."""

    def __init__(self):
        self.calls = []

    def predict(self, contexts, horizon, **params):
        self.calls.append((len(contexts), params))
        levels = np.linspace(0.1, 0.9, 9)
        return np.stack([np.broadcast_to(c[-1] + levels, (horizon, 9)) for c in contexts])


def test_run_reuses_base_for_unchanged_inputs_and_applies_inverses():
    from bench.run import forecast as run_forecast

    series = [np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(4)]
    ds = Dataset("toy", "D", 1, 2, 1, series + [np.zeros(2)], ["a", "b", "c"], [pd.Timestamp(0)] * 3)
    tasks = [Task(0, 0, 4), Task(1, 0, 4)]
    model = EchoModel()
    base_q = np.full((2, 2, 9), 7.0)
    out, n_run = run_forecast(model, ds, tasks, Pipeline("M", pre=["negate"], params={"k": 1}), base_q)
    assert n_run == 1 and model.calls == [(1, {"k": 1})]  # the all-zero context is unchanged by negation
    np.testing.assert_allclose(out[0], np.broadcast_to(4.0 - np.linspace(0.9, 0.1, 9), (2, 9)))
    np.testing.assert_array_equal(out[1], base_q[1])


def _undo(q, inverses):
    for inv in reversed(inverses):
        q = inv(q)
    return q


def test_boxcox_round_trips_and_estimates_lambda_when_not_given():
    x = np.exp(np.linspace(0, 3, 48)) * (1 + 0.1 * np.sin(np.arange(48)))
    for lam in (0.0, 0.5, 1.0):
        ctx, inverses = prepare(x, 12, Pipeline("M", pre=[{"name": "boxcox", "lam": lam}]))
        np.testing.assert_allclose(_undo(np.tile(ctx[-3:, None], (1, 9)), inverses)[:, 0], x[-3:])
    ctx, _ = prepare(x, 12, Pipeline("M", pre=["boxcox"]))
    assert not np.allclose(ctx, x - 1)  # estimated lambda < 1 for exponential growth
    # skipped (no inverse) when the context is not strictly positive
    ctx, inverses = prepare(np.array([0.0, 1.0, 2.0]), 1, Pipeline("M", pre=["boxcox"]))
    np.testing.assert_array_equal(ctx, [0.0, 1.0, 2.0])
    assert inverses == []


def test_boxcox_inverse_maps_values_below_the_transform_range_to_zero():
    _, (inv,) = prepare(np.array([1.0, 4.0, 9.0]), 1, Pipeline("M", pre=[{"name": "boxcox", "lam": 0.5}]))
    np.testing.assert_allclose(inv(np.array([-5.0, -2.0, 0.0])), [0.0, 0.0, 1.0])


@pytest.mark.parametrize("lag", [1, 3])
def test_diff_inverse_rebuilds_levels_from_forecast_differences(lag):
    x = np.arange(12.0) ** 1.5
    ctx, inverses = prepare(x[:9], 3, Pipeline("M", pre=[{"name": "diff", "lag": lag}]))
    np.testing.assert_allclose(ctx, x[lag:9] - x[: 9 - lag])
    true_diffs = (x[9:] - x[9 - lag : 12 - lag])[:, None] + np.linspace(-1, 1, 9)
    levels = _undo(true_diffs, inverses)
    np.testing.assert_allclose(levels[:, 4], x[9:])
    assert (np.diff(levels, axis=-1) > 0).all()


def test_diff_uses_last_observed_value_when_context_ends_in_nan():
    ctx, (inv,) = prepare(np.array([1.0, 2.0, np.nan]), 1, Pipeline("M", pre=["diff"]))
    np.testing.assert_allclose(inv(np.zeros((2, 9))), np.full((2, 9), 2.0))


def test_widen_only_calibration_never_narrows(cached, tmp_path):
    ds, raw, _, _ = cached
    val_y = np.stack([ds.target(t) for t in ds.val_tasks])
    too_wide = val_y[..., None] + np.linspace(-20, 20, 9)
    np.savez(tmp_path / "raw" / "M" / "toy.npz", test=raw, val=too_wide, val_tasks=pl.task_index(ds.val_tasks))
    narrow = pl.fit_spread(Pipeline("M", post=["sort"]), ds)
    widen = pl.fit_spread(Pipeline("M", post=["sort"]), ds, widen_only=True)
    assert narrow < 1.0 and widen == 1.0
    q = pl.forecast(PRESETS["calib_widen"]("M"), ds)
    np.testing.assert_allclose(q, sort_quantiles(raw), rtol=1e-12)
