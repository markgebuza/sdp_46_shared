"""Fit a convex combination of frozen quantile forecasts on pre-test backtests.

Run `python -m bench.stacking` after caching ctx2048 forecasts. See README.md
for the objective, validation boundary, fallback and comparison protocol.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from bench.analyze import seasonal_naive
from bench.backtest import test_scorer
from bench.data import Dataset, dataset_names, load_dataset
from bench.ensembles import CTX, members
from bench.metrics import MEDIAN, QUANTILES, crps, gmean, paired_bootstrap
from bench.pipeline import PRED_DIR, Ensemble, forecast, to_json

PENALTY = 0.05
OUTPUT = PRED_DIR.parent / "stacking"


@dataclass(frozen=True)
class StackFit:
    """A replayable pipeline, plus the evidence used to fit it."""

    spec: Ensemble
    status: str
    observations: int
    mean_val_crps: float | None = None
    stack_val_crps: float | None = None


def _check_forecasts(q: np.ndarray, count: int, horizon: int) -> None:
    expected = (count, horizon, len(QUANTILES))
    if q.shape != expected or not np.isfinite(q).all():
        raise ValueError(f"Expected finite forecasts of shape {expected}, got {q.shape}. Check the cache.")


def fit_stacker(ds: Dataset) -> StackFit:
    """Learn one vector per dataset. Read validation forecasts and targets only."""
    models = members()
    fallback = Ensemble(models)
    if not ds.val_tasks:
        return StackFit(fallback, "median_no_validation", 0)

    # Protect even sampled test series whose first retained test task is later.
    cutoff = [len(s) - ds.windows * ds.horizon for s in ds.series]
    for task in ds.tasks:
        cutoff[task.series] = min(cutoff[task.series], task.start)
    for task in ds.val_tasks:
        if task.window >= 0 or task.start < 0 or task.start + ds.horizon > cutoff[task.series]:
            raise ValueError(f"Invalid validation window or overlap with test region: {task}")

    y = np.stack([ds.target(t) for t in ds.val_tasks])
    observed = y[np.isfinite(y)]
    n = observed.size
    if not n or np.abs(observed).sum() == 0:
        return StackFit(fallback, "median_undefined_validation_crps", n)

    forecasts = [forecast(p, ds, "val") for p in models]
    for q in forecasts:
        _check_forecasts(q, len(y), ds.horizon)
    x = np.stack(forecasts)
    equal = np.full(len(models), 1.0 / len(models))
    reference = crps(y, x.mean(axis=0))
    if reference == 0:
        return StackFit(Ensemble(models, "mean", weights=equal), "perfect_mean", n, 0.0, 0.0)

    def loss(w: np.ndarray | tuple) -> float:
        return crps(y, np.tensordot(w, x, axes=1))

    def objective(w: np.ndarray) -> float:
        # Normalize by the equal mix to make the penalty comparable across datasets.
        return loss(w) / reference + PENALTY * np.sum((w - equal) ** 2)

    result = minimize(objective, equal, method="SLSQP", bounds=[(0, 1)] * len(models),
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                      options={"ftol": 1e-10, "maxiter": 200})
    if (not result.success or not np.isfinite(result.fun) or result.fun > 1.0 + 1e-8
            or not np.isclose(result.x.sum(), 1.0) or np.any(result.x < 0)):
        return StackFit(fallback, "median_optimizer_failed", n, reference)
    spec = Ensemble(models, "mean", weights=result.x)
    return StackFit(spec, "fitted", n, reference, loss(spec.weights))


def evaluate(ds: Dataset) -> tuple[list[dict], dict]:
    """Freeze the stack, then score all three methods on identical test tasks."""
    start = perf_counter()
    fit = fit_stacker(ds)
    record = dict(status=fit.status, observations=fit.observations, validation_tasks=len(ds.val_tasks),
                  test_tasks=len(ds.tasks), mean_val_crps=fit.mean_val_crps, stack_val_crps=fit.stack_val_crps,
                  fit_seconds=perf_counter() - start, spec=to_json(fit.spec))

    y = np.stack([ds.target(t) for t in ds.tasks])
    score = test_scorer(ds)
    baseline = score(seasonal_naive(ds, ds.tasks))
    methods = {"median": Ensemble(members()), "mean": Ensemble(members(), "mean"), "stacking": fit.spec}
    rows = []
    for name, spec in methods.items():
        q = forecast(spec, ds)
        _check_forecasts(q, len(y), ds.horizon)
        metrics = score(q)
        for metric in ("crps", "mase"):
            base = baseline[metric]
            metrics[f"rel_{metric}"] = metrics[metric] / base if np.isfinite(base) and base > 0 else np.nan
        err = (q[..., MEDIAN] - y)[np.isfinite(y)]
        rows.append(dict(dataset=ds.name, method=name, **metrics,
                         mae=np.abs(err).mean() if err.size else np.nan,
                         rmse=np.sqrt(np.mean(err ** 2)) if err.size else np.nan,
                         crossing=(np.diff(q, axis=-1) < -1e-9).any(axis=-1).mean()))
    return rows, record


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Report matched geometric means and paired changes against both controls."""
    crps_table = rows.pivot(index="dataset", columns="method", values="rel_crps")
    mase_table = rows.pivot(index="dataset", columns="method", values="rel_mase")

    def matched(table: pd.DataFrame) -> pd.DataFrame:
        return table.loc[(np.isfinite(table) & (table > 0)).all(axis=1)]

    crps_table, mase_table = matched(crps_table), matched(mase_table)
    out = []
    for method in ("median", "mean", "stacking"):
        values = crps_table[method]
        result = dict(method=method, rel_crps=gmean(values), crps_datasets=len(values),
                      rel_mase=gmean(mase_table[method]), mase_datasets=len(mase_table),
                      cov80=rows.loc[rows.method == method, "cov80"].mean())
        for control in ("median", "mean"):
            ref = crps_table[control]
            est, lo, hi = paired_bootstrap(values, ref)
            result[f"change_vs_{control}_pct"] = est
            result[f"lo_vs_{control}_pct"] = lo if len(values) > 1 else np.nan
            result[f"hi_vs_{control}_pct"] = hi if len(values) > 1 else np.nan
            result[f"wins_vs_{control}"] = int((values < ref).sum())
        out.append(result)
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=dataset_names())
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Directory for the three stacking reports")
    args = parser.parse_args()
    if not args.datasets:
        parser.error("No data/*.arrow files found. See README.md for the pilot data and cache commands.")
    if len(set(args.datasets)) != len(args.datasets) or not set(args.datasets) <= set(dataset_names()):
        parser.error("Give unique dataset names matching data/*.arrow files.")

    rows, fits = [], {}
    for name in args.datasets:
        batch, fits[name] = evaluate(load_dataset(name))
        rows.extend(batch)
        print(name, fits[name]["status"], fits[name]["spec"].get("weights", "median"), flush=True)
    results = pd.DataFrame(rows)
    summary = summarize(results)
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "per_dataset.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    run = dict(context=CTX, penalty=PENALTY, quantiles=QUANTILES.tolist(), fits=fits)
    (args.out / "fits.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
