# Results index

These are separate studies with different datasets, test splits, and scoring protocols. Compare methods within the same study and matched inputs.

| Study | Scope | Recorded outputs |
| --- | --- | --- |
| Original GIFT-Eval benchmark | 18 dataset configurations. This is also the historical input to the retrieval importer. | [Overview PDF](key_takeaways.pdf), [aggregate scores](summary.csv), [per-dataset metrics](metrics_per_dataset.csv), [relative scores](relative_per_dataset.csv), [runtime](runtime.csv), [figures](figures/) |
| Expanded GIFT-Eval benchmark | 41 configurations. Includes preprocessing comparisons and ensemble variants. | [Overview PDF](v2/results_overview.pdf), [aggregate scores](v2/summary.csv), [per-dataset metrics](v2/metrics_per_dataset.csv), [ensemble comparison](v2/ensemble_summary.csv), [backtests](v2/backtest_summary.csv), [figures](v2/figures/) |
| Adaptive preprocessing | 103 forecasts across 17 synthetic series types and four real datasets, as reported in the notebook. | [Study guide](../experiments/preprocessing/README.md) and [original report](../experiments/preprocessing/results/Preprocessing_Results_Compact.pdf) |
| Dataset retrieval | 18 configurations. Evaluates candidate recommendations using archived scores. | [Replay guide](../experiments/retrieval/README.md), [saved memory](real_research_memory.json), [retrieval comparison](retrieval_summary.csv), [budget-matched baselines](baseline_summary.csv), [nested evaluation](nested_summary.csv), [ablation](ablation_summary.csv) |
| Learned stacking pilot | Four daily datasets with a temporal holdout. The uncertainty intervals include zero. | [Report](stacking/pilot/README.md), [summary PDF](../output/pdf/stacking-pilot-summary.pdf), [aggregate scores](stacking/pilot/summary.csv), [per-dataset scores](stacking/pilot/per_dataset.csv), [weights and replay specs](stacking/pilot/fits.json) |

The results above preserve their original protocols. A new run should use a separate output directory. Forecast caches under `results/preds/` are local and ignored by Git.
