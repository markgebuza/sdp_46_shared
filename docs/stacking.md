# Forecast stacking

[Project overview](../README.md) · [Results index](../results/README.md)

This guide covers the pilot that tests whether Chronos-2, TimesFM 3.0 and Toto 2.0 make better forecasts when a small model learns how to combine them. All three foundation models stay frozen. The stacker is an opt-in experiment. The benchmark's existing defaults and archived results are unchanged.

**Pilot finding.** Stacking reduced aggregate relative CRPS by **0.66% against the median** and **0.58% against the mean** on four daily datasets. It beat both on three datasets and lost on US births. Both 95% intervals include zero. Keep the median as the reference while testing more datasets.

[Visual summary](../results/stacking/pilot/overview.html) · [Detailed results and limitations](../results/stacking/pilot/README.md) · [Learned weights and replay specifications](../results/stacking/pilot/fits.json) · [Implementation](../bench/stacking.py) · [Tests](../tests/test_stacking.py)

## What the model learns

Suppose the three forecasts for the same day and percentile are 90, 100 and 130.

| Method | Rule | Forecast |
| --- | --- | ---: |
| Median | Take the middle value | 100 |
| Mean | Give each model one third | 106.67 |
| Linear stack with illustrative weights | 0.50 × 90 + 0.30 × 100 + 0.20 × 130 | 101 |

A [voting regressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingRegressor.html) averages numerical forecasts with uniform or supplied weights. In [stacking](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingRegressor.html), another model learns the combination from predictions made on held-out examples. Here the second model is a constrained linear regression without an intercept. Its inputs are the models' forecasts, and the observed values supply the training targets.

The key distinction from inverse-error weighting is **whose error we minimize**. Two models can each be accurate but often miss in the same direction. The stacker can favor a third model when its errors offset theirs. It measures the loss of the combined prediction for each candidate set of weights. The [complementary forecasts test](../tests/test_stacking.py) recovers a known 50/30/20 blend.

## Run the experiment

Use Python 3.12 from the repository root. The following PowerShell commands create a fresh CPU environment. An existing environment with these packages can run the module commands directly.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-stacking.txt
.\.venv\Scripts\python.exe -m pytest -q
```

For a fresh checkout, prepare the four pilot datasets and their forecasts once. The [pilot helper](../bench/cache_stacking_pilot.py) fetches about 3.05 GB of public model weights, checks the data, configuration and checkpoint hashes, and invokes the existing runner for one model at a time with four CPU threads. The Arrow inputs, checkpoints and forecast caches are ignored by Git. Review the model terms for your intended use.

```powershell
.\.venv\Scripts\python.exe -m bench.cache_stacking_pilot
```

With the forecasts already cached, run just the comparison. This command keeps the checked-in pilot untouched.

```powershell
.\.venv\Scripts\python.exe -m bench.stacking --datasets ett1_D jena_weather_D saugeenday_D us_births_D --out results/preds/stacking-replay
```

For other GIFT-Eval Arrow inputs, put each file at `data/<name>.arrow`. Run the following on a clean cache. Both commands also accept `--datasets` followed by specific names. The runner uses the model wrappers' default checkpoints for this general workflow.

```powershell
.\.venv\Scripts\python.exe -m bench.run --presets ctx2048
.\.venv\Scripts\python.exe -m bench.stacking --out results/stacking/full
```

The existing runner also caches the 1,024-step base run and reuses it for tasks whose inputs are identical. A 2,048-step context is a maximum. Shorter series supply all available history. All three methods use the same forecasts.

**Cache caution.** The existing cache validates the series and start indices of validation windows. Test files do not carry the equivalent index or input and model hashes. Start with a separate clean cache if datasets, checkpoints, task order or split settings change. Archived CSV scores cannot reconstruct the per-window forecasts.

## Fitting and evaluation

1. [Build rolling windows](../bench/data.py) for each series. The pilot forecasts 30 days at a time. Validation uses up to three non-overlapping horizons immediately before the test region, on up to 50 tested series per dataset. Each base forecast sees only the series prefix before its own origin. See [rolling-origin evaluation](https://otexts.com/fpp3/tscv.html).
2. Fit one vector of three nonnegative weights summing to one per dataset. Use it for all series, leads and nine quantiles from 0.1 through 0.9. This preserves ordering when the input curves are ordered. Weights represent contributions, not probabilities that a model will win.
3. Let `L(w)` be [the benchmark's CRPS approximation](../bench/metrics.py) on validation forecasts and `u = (1/3, 1/3, 1/3)`. Starting at `u`, SciPy SLSQP minimizes `L(w) / L(u) + 0.05 × sum((w - u)²)`. The ratio gives a comparable scale across datasets. The preset penalty limits extreme weights with little evidence. It was fixed before the pilot and has not been tuned. The largest penalty, for putting all weight on one model, is 0.0333.
4. The loss averages twice the pinball loss over the nine quantiles, sums over valid targets and divides by the sum of absolute target values. This rewards both central forecasts and useful uncertainty bands. High-magnitude series can dominate the pooled score. Each dataset gets equal weight in the final geometric mean.
5. Freeze the weights before scoring test targets. Later test origins may use newly observed history. The stacker stays fixed. Report test CRPS, MASE, MAE, RMSE, 80% interval coverage and quantile crossing frequency. MAE and RMSE pool valid errors of the 0.5 quantile in source units. MASE averages valid task scores using each task's historical seasonal scale.
6. Divide dataset CRPS and MASE by the corresponding seasonal-naive scores. For each metric, aggregate only datasets with finite positive ratios for **all three** methods. The summary reports the retained counts. Relative scores below 1 beat seasonal naive. Coverage is a simple average of available dataset coverages. Paired intervals resample whole datasets 10,000 times with seed 0. Negative percentage changes favor the row method. Single-dataset runs omit interval bounds.

No validation windows, an undefined validation denominator or an unsuccessful optimization leads to a recorded median fallback. A perfect equal mix is retained. Missing or stale validation files, invalid forecast shapes, nonfinite forecasts and overlapping validation windows stop the comparison. Missing target values are excluded. A fallback row represents what the policy actually used.

## Inspect and replay

The command writes `fits.json`, `per_dataset.csv` and `summary.csv` under `--out` (default `results/stacking`). Reusing an output directory replaces these three files. The JSON includes the fit status, validation counts and scores, time, model order and full pipeline specification. The CSV files give per-dataset scores and paired comparisons against both controls.

```python
import json
from pathlib import Path
from bench.data import load_dataset
from bench.pipeline import forecast, from_json
from bench.stacking import fit_stacker

ds = load_dataset("ett1_D")
fit = fit_stacker(ds)                  # Reads validation predictions and labels only.
print(fit.status, fit.spec.weights)
saved = json.loads(Path("results/stacking/pilot/fits.json").read_text())
spec = from_json(saved["fits"][ds.name]["spec"])
q = forecast(spec, ds)                 # Cached test forecasts, shape (tasks, horizon, 9).
```

The saved specification uses the ordinary [weighted mean ensemble](../bench/pipeline.py). Training and scoring require no changes to a base model. This interface evaluates cached forecast windows. Forecasting beyond the end of a new series remains a separate runner task.

## Original pilot branch decision

All four remote heads were compared on December 11, 2026. The three topic branches descend separately from `main`.

| Branch and revision | Contribution | Decision |
| --- | --- | --- |
| `main` · `b1b9da2` | Initial model and preprocessing benchmark | Lacks the reusable ensemble and validation cache interfaces |
| `Anna` · `20092c5` | Reorganized benchmark and two-model preprocessing experiments | Keep independent of this three-model comparison |
| `feature/top-k-retrieval` · `69ceed0` | Research memory and rankings of archived pipelines | Useful for shortlisting configurations later |
| `Mark` · `bb02781` | Rolling validation, forecast caches, weighted JSON specifications, ensemble baselines and paired bootstrap | Base of `feature/quantile-stacking` |

The [earlier 41-dataset study](../results/v2/ensemble_summary.csv) already evaluated inverse validation CRPS weights and a global leave-one-dataset-out grid. At 2,048 steps the median scored 0.53016, inverse weighting 0.53384, the global grid 0.53417 and the mean 0.53418. Those controls remain useful. The new fit learns directly from each dataset's combined validation forecasts. Compare it only on matched rows. The [integration record](repository-integration.md) explains how the pilot and the other studies were combined.
