# Adaptive preprocessing for TimesFM 3.0 and Chronos-2

Anna’s study compares raw forecasts with model-specific rules, then applies a historical validation gate. The notebook covers 17 synthetic series types and four real datasets. Its recorded CPU run reports about 1% lower geometric-mean MASE for TimesFM 3.0 and about 2% lower for Chronos-2. The largest gains came from a small number of series types, particularly exponential growth.

- [Original notebook](notebooks/Preprocessing_Pipeline_TimesFM_Chronos2.ipynb)
- [Compact results PDF](results/Preprocessing_Results_Compact.pdf)
- [Per-series results](results/preprocessing_outputs/per_series_results.csv)
- [Chronos-2 summary](results/preprocessing_outputs/summary_chronos-2.csv) and [TimesFM summary](results/preprocessing_outputs/summary_timesfm.csv)

## Rerun the notebook

Open the notebook in a Python 3.12 Jupyter kernel and run it top to bottom. Its setup cell lists notebook dependencies. The data cells generate synthetic series with seed 46 and fetch AirPassengers, monthly sunspots, daily minimum temperatures, and ETTh1 from the original public source URLs. The notebook uses historical horizons inside each context to select preprocessing before scoring the forecast. It supports CPU or CUDA and writes new files into `preprocessing_outputs/` relative to the kernel’s working directory. Use a writable scratch directory for a replay.

The notebook retains its original package constraints, checkpoint names, dataset URLs, and stored output. Some sources are mutable, and an exact fresh download may differ from the archived run. The original notebook and all ten result files were imported unchanged from `20092c5`. This study uses a separate protocol from the [GIFT-Eval ensemble comparisons](../../results/README.md).
