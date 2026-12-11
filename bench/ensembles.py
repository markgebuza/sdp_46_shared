"""Compare ensemble variants with today's default (per-quantile median of the three raw models).

Variants: median or mean of the context-2048 runs, each two-model pair, weights from each dataset's own
validation CRPS, and one global weighting chosen leave-one-dataset-out (each dataset gets the weights on a
0.1 grid that minimise gmean relative CRPS on all *other* datasets). Scores are relative to seasonal naive
and combined with a geometric mean, as in bench.analyze; changes vs the default come with a 95% paired
bootstrap interval over datasets.

Needs only cached runs (raw and ctx2048, test and validation). Usage: python -m bench.ensembles
"""

from itertools import combinations, product

import numpy as np
import pandas as pd

from bench.analyze import RESULTS, seasonal_naive
from bench.backtest import test_scorer, val_scores
from bench.data import Dataset, dataset_names, load_dataset
from bench.metrics import gmean, paired_bootstrap
from bench.models import MODELS
from bench.pipeline import Ensemble, Pipeline, Spec, forecast

DEFAULT = "median, raw (current)"
CTX = 2048
GRID_STEP = 0.1
SHORT = {"Chronos-2": "Chronos", "TimesFM-3.0": "TimesFM", "Toto-2.0": "Toto"}


def simplex_grid(n: int, step: float = GRID_STEP) -> np.ndarray:
    """All weight vectors of length n on a `step` grid that sum to 1."""
    k = round(1 / step)
    return np.array([c for c in product(range(k + 1), repeat=n) if sum(c) == k]) / k


def members(ctx: int = CTX, models=MODELS) -> list[Pipeline]:
    return [Pipeline(m, ctx=ctx) for m in models]


def fixed_variants() -> dict[str, Spec]:
    out = {
        DEFAULT: Ensemble(members(1024)),
        f"median, ctx{CTX}": Ensemble(members()),
        f"mean, ctx{CTX}": Ensemble(members(), "mean"),
    }
    for pair in combinations(MODELS, 2):
        out[f"mean, ctx{CTX}: {' + '.join(SHORT[m] for m in pair)}"] = Ensemble(members(models=pair), "mean")
    out[f"TimesFM-3.0 alone, ctx{CTX}"] = Pipeline("TimesFM-3.0", ctx=CTX)
    return out


def val_weights(ds: Dataset) -> np.ndarray:
    """Inverse validation CRPS of each ctx2048 member, normalised; equal weights if not available."""
    if ds.val_tasks:
        n_windows = max(-t.window for t in ds.val_tasks)
        scores = np.array([val_scores(p, ds, n_windows) for p in members()])
        if np.isfinite(scores).all() and (scores > 0).all():
            return (1 / scores) / (1 / scores).sum()
    return np.full(len(MODELS), 1 / len(MODELS))


def score_dataset(name: str, grid: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Rows for the fixed and validation-weighted variants, and one row per global grid weighting."""
    ds = load_dataset(name)
    score = test_scorer(ds)
    rows = [dict(dataset=name, variant="Seasonal Naive", **score(seasonal_naive(ds, ds.tasks)))]
    rows += [dict(dataset=name, variant=v, **score(forecast(s, ds))) for v, s in fixed_variants().items()]
    w = val_weights(ds)
    rows.append(dict(dataset=name, variant=f"weighted by validation CRPS, ctx{CTX}", weights=np.round(w, 3).tolist(),
                     **score(forecast(Ensemble(members(), "mean", weights=w), ds))))
    qs = np.stack([forecast(p, ds) for p in members()])
    grid_rows = [dict(dataset=name, g=g, **score(np.tensordot(wg, qs, axes=1))) for g, wg in enumerate(grid)]
    return rows, grid_rows


def relative(df: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    base = base.set_index("dataset")
    return df.assign(rel_mase=df.mase / df.dataset.map(base.mase), rel_crps=df.crps / df.dataset.map(base.crps))


def loo_global(grid_rel: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    """Per dataset, the grid weighting with the lowest gmean relative CRPS on all other datasets."""
    wide = grid_rel.pivot(index="dataset", columns="g", values="rel_crps")
    rows = []
    for d in wide.index:
        g = int(wide.drop(index=d).apply(gmean).idxmin())
        r = grid_rel[(grid_rel.dataset == d) & (grid_rel.g == g)].iloc[0].to_dict()
        r.pop("g")
        rows.append(dict(r, variant=f"global weights (leave-one-dataset-out), ctx{CTX}", weights=grid[g].tolist()))
    return pd.DataFrame(rows)


def summarize(rel: pd.DataFrame) -> pd.DataFrame:
    base = rel[rel.variant == DEFAULT].set_index("dataset").rel_crps
    out = []
    for v, g in rel.groupby("variant", sort=False):
        g = g.set_index("dataset")
        b = base.loc[g.index]
        est, lo, hi = paired_bootstrap(g.rel_crps, b)
        out.append(dict(variant=v, rel_crps=gmean(g.rel_crps), rel_mase=gmean(g.rel_mase), cov80=g.cov80.mean(),
                        d_crps_pct=est, ci_lo_pct=lo, ci_hi_pct=hi, beats_default=int((g.rel_crps < b).sum()),
                        datasets=len(g)))
    return pd.DataFrame(out).sort_values("rel_crps")


def main():
    grid = simplex_grid(len(MODELS))
    rows, grid_rows = [], []
    for name in dataset_names():
        r, gr = score_dataset(name, grid)
        rows += r
        grid_rows += gr
        print(name, flush=True)
    df = pd.DataFrame(rows)
    snaive = df[df.variant == "Seasonal Naive"]
    rel = relative(df[df.variant != "Seasonal Naive"], snaive)
    grid_rel = relative(pd.DataFrame(grid_rows), snaive)
    rel = pd.concat([rel, loo_global(grid_rel, grid)], ignore_index=True)
    summary = summarize(rel)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rel.to_csv(RESULTS / "ensemble_per_dataset.csv", index=False)
    summary.to_csv(RESULTS / "ensemble_summary.csv", index=False)
    loo = rel[rel.variant.str.startswith("global")]
    print("global weights chosen (Chronos, TimesFM, Toto):", loo.weights.astype(str).value_counts().to_dict())
    with pd.option_context("display.width", 200):
        print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
