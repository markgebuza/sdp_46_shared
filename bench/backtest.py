"""Choose a config per dataset from its own backtest, and compare with fixed choices and the oracle.

Every candidate (model x preset, plus the median ensemble of the raw models) is scored by CRPS on the
dataset's validation windows, the VAL_WINDOWS horizons just before the test region. Selection rules then
pick from those scores alone, and are judged on the test windows, relative to seasonal naive and combined
over datasets with a geometric mean, as in bench.analyze.

Conservative rules keep a default ensemble and switch to a candidate from a smaller pool (no hampel or
short context) only if it beats the default on every validation window by at least a margin on average;
the margin is fixed, or chosen per dataset by leave-one-dataset-out on the other datasets' test scores.

Needs the cached runs (test and validation) from: python -m bench.run --presets raw boxcox_cap log1p_cap
hampel ctx256 ctx2048. Usage: python -m bench.backtest
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from bench.analyze import RESULTS, seasonal_naive
from bench.data import Dataset, dataset_names, load_dataset
from bench.metrics import coverage, crps, gmean, mase, seasonal_error
from bench.models import MODELS
from bench.pipeline import PRESETS, Ensemble, Pipeline, Spec, forecast

PRESET_NAMES = ("raw", "boxcox_cap", "log1p_cap", "hampel", "ctx256", "ctx2048")
POOL_PRESETS = ("raw", "ctx2048", "boxcox_cap", "log1p_cap")
ENSEMBLE = "Ensemble/raw"
ENSEMBLE_2048 = "Ensemble/ctx2048"
DEFAULTS = (ENSEMBLE, ENSEMBLE_2048)
MARGINS = (0.0, 0.02, 0.05, 0.10)
TOP_K = 3


def candidates() -> dict[str, Spec]:
    specs = {f"{m}/{name}": PRESETS[name](m) for m in MODELS for name in PRESET_NAMES}
    specs[ENSEMBLE] = Ensemble([Pipeline(m) for m in MODELS])
    return specs


def pool_specs() -> dict[str, Spec]:
    """Candidates of the conservative rules; ENSEMBLE_2048 is added here only, so the older rules and the
    oracle keep their original candidate set."""
    specs = candidates()
    specs[ENSEMBLE_2048] = Ensemble([Pipeline(m, ctx=2048) for m in MODELS])
    return {c: specs[c] for c in pool()}


def pool() -> list[str]:
    return [f"{m}/{name}" for m in MODELS for name in POOL_PRESETS] + list(DEFAULTS)


def conservative_label(default: str, margin) -> str:
    m = margin if isinstance(margin, str) else f"{margin:.0%}"
    return f"conservative: {default}, margin {m}"


def calibrated(spec: Spec) -> Spec:
    return replace(spec, post=[*spec.post, "sort", "calib"])


def val_scores(spec: Spec, ds: Dataset, windows: int) -> float:
    """CRPS of spec on the last `windows` validation windows."""
    keep = np.array([-t.window <= windows for t in ds.val_tasks])
    y = np.stack([ds.target(t) for t in ds.val_tasks])[keep]
    return crps(y, forecast(spec, ds, "val")[keep])


def window_scores(spec: Spec, ds: Dataset) -> np.ndarray:
    """CRPS of spec on each validation window separately: entry k-1 is window -k."""
    y = np.stack([ds.target(t) for t in ds.val_tasks])
    q = forecast(spec, ds, "val")
    win = np.array([-t.window for t in ds.val_tasks])
    return np.array([crps(y[win == k], q[win == k]) for k in range(1, win.max() + 1)])


def conservative_pick(windows: dict[str, np.ndarray], default: str, margin: float) -> str:
    """The default, unless some candidate beats it on every validation window (both finite) and by at least
    `margin` mean relative improvement; then the candidate with the largest mean improvement."""
    base = windows[default]
    best, best_gain = default, margin
    for c, w in windows.items():
        ok = np.isfinite(w) & np.isfinite(base) & (base > 0)
        if c == default or not ok.any() or not (w[ok] < base[ok]).all():
            continue
        gain = float(np.mean(1 - w[ok] / base[ok]))
        if gain >= best_gain:
            best, best_gain = c, gain
    return best


def pick(scores: dict[str, float], allowed=None) -> str:
    """Candidate with the lowest finite validation score (among `allowed`, if given)."""
    finite = {k: v for k, v in scores.items() if np.isfinite(v) and (allowed is None or k in allowed)}
    return min(finite, key=finite.get)


def top_k(scores: dict[str, float], k: int) -> list[str]:
    finite = {c: v for c, v in scores.items() if np.isfinite(v) and c != ENSEMBLE}
    return sorted(finite, key=finite.get)[:k]


def test_scorer(ds: Dataset):
    """fn(q) -> MASE, CRPS and 80% coverage of test-task forecasts q (n_tasks, horizon, 9)."""
    y = np.stack([ds.target(t) for t in ds.tasks])
    scales = np.array([seasonal_error(ds.history(t), ds.season_for(t)) for t in ds.tasks])

    def score(q: np.ndarray) -> dict:
        task_mase = [mase(y[k], q[k, :, 4], scales[k]) for k in range(len(y))]
        return dict(mase=np.nanmean(task_mase), crps=crps(y, q), cov80=coverage(y, q))

    return score


def score_dataset(name: str) -> list[dict]:
    ds = load_dataset(name)
    score = test_scorer(ds)

    def test_row(method: str, choice: str, q: np.ndarray) -> dict:
        return dict(dataset=name, method=method, choice=choice, **score(q))

    specs = candidates()
    snaive = test_row("Seasonal Naive", "", seasonal_naive(ds, ds.tasks))
    tests = {c: test_row(c, c, forecast(s, ds)) for c, s in {**specs, **pool_specs()}.items()}
    rows = [snaive] + [dict(r, method=f"fixed: {c}") for c, r in tests.items()]
    if not ds.val_tasks:
        return rows

    n_windows = max(-t.window for t in ds.val_tasks)
    val = {w: {c: val_scores(s, ds, w) for c, s in specs.items()} for w in {1, n_windows}}
    full = val[n_windows]
    if not any(np.isfinite(v) for v in full.values()):
        return rows
    raw_models = [f"{m}/raw" for m in MODELS] + [ENSEMBLE]
    rules = {
        "backtest pick, 1 window": pick(val[1]),
        "backtest pick, all windows": pick(full),
        "backtest pick of model only (raw configs)": pick(full, raw_models),
    }
    for method, choice in rules.items():
        rows.append(dict(tests[choice], method=method))
    windows = {c: window_scores(s, ds) for c, s in pool_specs().items()}
    for default in DEFAULTS:
        for margin in MARGINS:
            rows.append(dict(tests[conservative_pick(windows, default, margin)],
                             method=conservative_label(default, margin)))
    best = pick(full)
    rows.append(test_row("backtest pick + calibration", best, forecast(calibrated(specs[best]), ds)))
    chosen = top_k(full, TOP_K)
    rows.append(test_row(f"median of backtest top {TOP_K}", "|".join(chosen),
                         forecast(Ensemble([specs[c] for c in chosen]), ds)))
    oracle = min(specs, key=lambda c: tests[c]["crps"] if np.isfinite(tests[c]["crps"]) else np.inf)
    rows.append(dict(tests[oracle], method="oracle (best test CRPS)"))
    for r in rows:
        r["val_windows"] = n_windows
        if r["method"].startswith("fixed: "):
            c = r["method"].removeprefix("fixed: ")
            r["val_crps"], r["val_crps_1w"] = full.get(c, np.nan), val[1].get(c, np.nan)
    return rows


def relative(df: pd.DataFrame) -> pd.DataFrame:
    base = df[df.method == "Seasonal Naive"].set_index("dataset")
    out = df[df.method != "Seasonal Naive"].copy()
    out["rel_mase"] = out.mase / out.dataset.map(base.mase)
    out["rel_crps"] = out.crps / out.dataset.map(base.crps)
    return out


def loo_margin(rel: pd.DataFrame, default: str) -> pd.DataFrame:
    """Per dataset, the conservative rule with the margin whose gmean relative CRPS is lowest on all *other*
    datasets, so no dataset's own test score tunes its margin."""
    labels = {m: conservative_label(default, m) for m in MARGINS}
    sub = rel[rel.method.isin(labels.values())]
    wide = sub.pivot(index="dataset", columns="method", values="rel_crps")
    rows = []
    for d in wide.index:
        others = wide.drop(index=d)
        m = min(MARGINS, key=lambda m: gmean(others[labels[m]]))
        r = sub[(sub.dataset == d) & (sub.method == labels[m])].iloc[0].to_dict()
        rows.append(dict(r, method=conservative_label(default, "LOO"), choice=f"{r['choice']} (margin {m:.0%})"))
    return pd.DataFrame(rows)


def summarize(rel: pd.DataFrame) -> pd.DataFrame:
    """Methods over the datasets that have validation windows, so every method covers the same datasets."""
    rel = rel[rel.dataset.isin(rel[rel.method.str.startswith("backtest")].dataset)]
    ens = rel[rel.method == f"fixed: {ENSEMBLE}"].set_index("dataset").rel_crps
    rel = rel.assign(beats_ensemble=rel.rel_crps < rel.dataset.map(ens))
    g = rel.groupby("method")
    out = pd.DataFrame({
        "rel_crps": g.rel_crps.apply(gmean),
        "rel_mase": g.rel_mase.apply(gmean),
        "cov80": g.cov80.mean(),
        "beats_ensemble": g.beats_ensemble.sum(),
        "datasets": g.dataset.nunique(),
    })
    out["d_crps_vs_ensemble_pct"] = 100 * (out.rel_crps / out.loc[f"fixed: {ENSEMBLE}", "rel_crps"] - 1)
    return out.sort_values("rel_crps")


def main():
    rows = []
    for name in dataset_names():
        rows += score_dataset(name)
        print(name, flush=True)
    rel = relative(pd.DataFrame(rows))
    rel = pd.concat([rel] + [loo_margin(rel, d) for d in DEFAULTS], ignore_index=True)
    summary = summarize(rel)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rel.to_csv(RESULTS / "backtest_per_dataset.csv", index=False)
    summary.to_csv(RESULTS / "backtest_summary.csv")
    picks = rel[rel.method.str.startswith("backtest pick, ") | rel.method.str.startswith("oracle")
                | rel.method.str.endswith("margin LOO")]
    print(picks.pivot(index="dataset", columns="method", values="choice").to_string())
    with pd.option_context("display.width", 200):
        print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
