"""Test whether task features can pick a (model, preprocessing) option per task better than one fixed choice.

Datasets are split into disjoint train and test groups, repeated over random splits. A k-nearest-
neighbour selector is fitted on train-group tasks only and picks an option for every test-group task.
The selector is trained and scored separately for each metric in METRICS:
- mase: per-task MASE of the median; per dataset, mean picked MASE / mean seasonal-naive MASE.
- crps: per-task quantile loss scaled like MASE (by horizon x seasonal error of the history) to choose;
  per dataset, pooled quantile loss of the picks / that of seasonal naive, which equals bench.analyze's
  relative CRPS.
Datasets are then combined with a geometric mean, as in bench.analyze.

Needs the cached forecasts from bench.run. Usage: python -m bench.meta_eval [--splits 50] [--test-size 12]
"""

import argparse

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from bench.analyze import seasonal_naive
from bench.data import dataset_names, load_dataset
from bench.features import MASE_CAP, dataset_features
from bench.metrics import gmean, mase, seasonal_error, task_quantile_loss
from bench.pipeline import PRED_DIR, PRESETS, forecast

RESULTS = PRED_DIR.parent / "v2"  # results/ top level keeps the original 18-dataset report
TABLE_PATH = PRED_DIR / "meta_table.csv"
# Preset names from bench.pipeline; log1p is capped, since uncapped one exploding forecast dominates pooled CRPS.
CONFIGS = ("raw", "log1p_cap", "hampel", "ctx256", "ctx2048")
METRICS = ("mase", "crps")
WEIGHT = {"mase": None, "crps": "crps_scale"}
NON_FEATURES = ("dataset", "snaive_mase", "snaive_crps", "crps_scale")


def option_names() -> list[str]:
    models = sorted(p.name for p in (PRED_DIR / "raw").iterdir() if p.is_dir())
    return [f"{model}/{cfg}" for model in models for cfg in CONFIGS]


def dataset_table(name: str) -> pd.DataFrame:
    """Features plus each option's (and seasonal naive's) test MASE and scaled CRPS for each task of one dataset."""
    ds = load_dataset(name)
    table = dataset_features(ds)
    table.insert(0, "dataset", name)
    y = np.stack([ds.target(t) for t in ds.tasks])
    scales = np.array([seasonal_error(ds.history(t), ds.season_for(t)) for t in ds.tasks])
    crps_scale = np.where(scales > 0, ds.horizon * scales, np.nan)

    def add(q: np.ndarray, mase_col: str, crps_col: str):
        table[mase_col] = [mase(y[k], q[k, :, 4], scales[k]) for k in range(len(y))]
        table[crps_col] = task_quantile_loss(y, q) / crps_scale

    for option in option_names():
        model, cfg = option.split("/")
        add(forecast(PRESETS[cfg](model), ds), f"mase::{option}", f"crps::{option}")
    add(seasonal_naive(ds, ds.tasks), "snaive_mase", "snaive_crps")
    table["crps_scale"] = crps_scale
    return table


def feature_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table if c not in NON_FEATURES and "::" not in c]


def build_table(rebuild: bool = False) -> pd.DataFrame:
    if TABLE_PATH.exists() and not rebuild:
        return pd.read_csv(TABLE_PATH)
    table = pd.concat([dataset_table(name) for name in dataset_names()], ignore_index=True)
    table.to_csv(TABLE_PATH, index=False)
    return table


def dataset_splits(names: list[str], n_splits: int, test_size: int, seed: int = 0) -> list[tuple[list, list]]:
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(n_splits):
        test = set(rng.choice(names, test_size, replace=False))
        splits.append(([n for n in names if n not in test], sorted(test)))
    return splits


def knn_select(train_x: np.ndarray, train_loss: np.ndarray, test_x: np.ndarray, k: int) -> np.ndarray:
    """For each test row, the option with the lowest mean loss over its k nearest train rows."""
    mu, sd = train_x.mean(axis=0), train_x.std(axis=0)
    sd[sd == 0] = 1.0
    a, b = (train_x - mu) / sd, (test_x - mu) / sd
    k = min(k, len(a))
    picks = np.empty(len(b), dtype=int)
    for i in range(0, len(b), 512):
        d = cdist(b[i : i + 512], a)
        nearest = np.argpartition(d, k - 1, axis=1)[:, :k]
        picks[i : i + 512] = train_loss[nearest].mean(axis=1).argmin(axis=1)
    return picks


def relative_scores(table: pd.DataFrame, losses: np.ndarray, picks: np.ndarray, metric: str) -> pd.Series:
    """Per dataset: weighted sum of picked losses / weighted sum of seasonal-naive losses."""
    w = table[WEIGHT[metric]].to_numpy() if WEIGHT[metric] else 1.0
    chosen = losses[np.arange(len(picks)), picks] * w
    snaive = table[f"snaive_{metric}"].to_numpy() * w
    g = pd.DataFrame({"dataset": table.dataset.to_numpy(), "chosen": chosen, "snaive": snaive}).groupby("dataset")
    return g.chosen.sum() / g.snaive.sum()


def evaluate(table: pd.DataFrame, splits, feature_sets: dict[str, list[str]], k: int, metric: str) -> pd.DataFrame:
    """One row per (split, method, test dataset) with that dataset's relative score for `metric`."""
    prefix = f"{metric}::"
    loss_cols = [c for c in table if c.startswith(prefix)]
    needed = loss_cols + [f"snaive_{metric}"] + ([WEIGHT[metric]] if WEIGHT[metric] else [])
    table = table[np.isfinite(table[needed]).all(axis=1)].reset_index(drop=True)
    losses = table[loss_cols].to_numpy()
    log_losses = np.log(np.clip(losses, 1 / MASE_CAP, MASE_CAP))

    rows = []
    for split_id, (train_names, test_names) in enumerate(splits):
        train = table.dataset.isin(train_names).to_numpy()
        test = table.dataset.isin(test_names).to_numpy()
        test_table, test_losses = table[test], losses[test]
        fixed = int(log_losses[train].mean(axis=0).argmin())
        scores = {
            "oracle (best option per task)": relative_scores(
                test_table, test_losses, test_losses.argmin(axis=1), metric),
            "fixed best on train": relative_scores(test_table, test_losses, np.full(test.sum(), fixed), metric),
        }
        for label, cols in feature_sets.items():
            x = table[cols].to_numpy()
            picks = knn_select(x[train], log_losses[train], x[test], k)
            scores[f"kNN on {label}"] = relative_scores(test_table, test_losses, picks, metric)
        fixed_option = loss_cols[fixed][len(prefix) :]
        rows += [dict(metric=metric, split=split_id, method=m, dataset=d, rel=v, fixed_option=fixed_option)
                 for m, per_dataset in scores.items() for d, v in per_dataset.items()]
    return pd.DataFrame(rows)


def split_scores(results: pd.DataFrame) -> pd.DataFrame:
    """Geometric mean over each split's test datasets for one metric: rows = splits, columns = methods."""
    return results.groupby(["split", "method"]).rel.apply(gmean).unstack("method")


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    wide = split_scores(results)
    fixed = wide["fixed best on train"]
    return pd.DataFrame({
        "mean_rel": wide.mean(),
        "std_rel": wide.std(),
        "pct_vs_fixed": 100 * (wide.div(fixed, axis=0) - 1).mean(),
        "win_rate_vs_fixed": (wide.lt(fixed, axis=0)).mean(),
    }).sort_values("mean_rel")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=int, default=50)
    parser.add_argument("--test-size", type=int, default=12)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    table = build_table(args.rebuild)
    feature_cols = feature_columns(table)
    landmark_cols = [c for c in feature_cols if c.startswith("lm_")]
    feature_sets = {
        "series features": [c for c in feature_cols if c not in landmark_cols],
        "landmarks": landmark_cols,
        "all features": feature_cols,
    }
    splits = dataset_splits(sorted(table.dataset.unique()), args.splits, args.test_size, args.seed)
    print(f"{len(table)} tasks, {table.dataset.nunique()} datasets, {len(splits)} splits "
          f"({table.dataset.nunique() - args.test_size} train / {args.test_size} test datasets each)")
    print("example split -> test datasets:", ", ".join(splits[0][1]))

    results = pd.concat([evaluate(table, splits, feature_sets, args.k, m) for m in METRICS], ignore_index=True)
    summary = pd.concat({m: summarize(results[results.metric == m]) for m in METRICS}, names=["metric", "method"])
    results.to_csv(RESULTS / "meta_eval_splits.csv", index=False)
    summary.to_csv(RESULTS / "meta_eval_summary.csv")
    for m in METRICS:
        print(f"\n{m.upper()}: most common fixed choice:", results[results.metric == m].fixed_option.mode()[0])
        with pd.option_context("display.width", 200):
            print(summary.loc[m].round(4).to_string())


if __name__ == "__main__":
    main()
