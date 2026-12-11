# Four-dataset stacking pilot

December 11, 2026 · [Visual summary](overview.html) · [PDF summary](../../../output/pdf/stacking-pilot-summary.pdf) · [How to reproduce](../../../docs/stacking.md) · [All scores](per_dataset.csv) · [Paired comparisons](summary.csv) · [Replayable fits](fits.json)

**Decision.** Keep the median as a reference and test the stack on a broader panel before adopting it. The stack improved the aggregated score, but on US births it gave almost two thirds of the weight to Toto and lost to both simple combinations. A better historical fit can fail to transfer.

## Held-out scores

Lower relative CRPS and MASE are better. The denominator is the seasonal-naive score on the same dataset. The last column measures how often the true observation was between the 10th and 90th percentiles.

| Combination | Relative CRPS | Relative MASE | 80% coverage |
| --- | ---: | ---: | ---: |
| Median | 0.43623 | 0.54709 | 80.34% |
| Equal mean | 0.43589 | 0.55172 | 80.72% |
| Learned stack | **0.43334** | **0.54433** | 81.02% |

| Daily series | Median relative CRPS | Mean relative CRPS | Stack relative CRPS | Stack vs median | Stack vs mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETT1 | 0.67100 | 0.65837 | **0.65529** | −2.34% | −0.47% |
| Jena weather | 0.55775 | 0.56654 | **0.54567** | −2.17% | −3.68% |
| Saugeen river flow | 0.70867 | 0.71114 | **0.70720** | −0.21% | −0.55% |
| US births | 0.13654 | **0.13610** | 0.13945 | +2.13% | +2.46% |

The paired 95% bootstrap interval for the stack's aggregate CRPS change against the median was **−2.25% to +1.04%** around an estimate of −0.66%. Against the mean it was **−2.89% to +1.70%** around −0.58%. Both include zero. There are only four dataset-level observations for the bootstrap. The 103 test windows are dependent within datasets.

## Learned shares and samples

The model fit all four datasets without a fallback. Percentages are rounded. Tasks count series and forecast origins together.

| Dataset ID | Chronos-2 | TimesFM 3.0 | Toto 2.0 | Validation tasks | Test tasks |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ett1_D` | 57.92% | 28.94% | 13.15% | 21 | 21 |
| `jena_weather_D` | 34.33% | 65.67% | 0.00% | 63 | 42 |
| `saugeenday_D` | 70.75% | 29.25% | 0.00% | 3 | 20 |
| `us_births_D` | 0.72% | 35.84% | 63.44% | 3 | 20 |

On births, the validation CRPS approximation fell from 0.01297 with the equal mean to 0.01261 with the stack. On test windows it rose from 0.01616 to 0.01656. Only 90 observations across three historical periods informed these weights. The result illustrates why fitting and scoring need separate time periods.

## Protocol and checks

- Four public daily configurations from [GIFT-Eval](https://huggingface.co/datasets/Salesforce/GiftEval/tree/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0) were selected for a small CPU run across distinct domains. They also appear in the historical benchmark. This is a temporal holdout on familiar datasets. It does not establish performance on unseen dataset families.
- The 30-day horizon gave 2,700 validation and 3,090 test target values. The context cap was 2,048. ETT1 and Jena had fewer than 1,024 available steps, so the runner reused their base forecasts. Each member supplied the same nine quantile levels. The penalty was 0.05 throughout. No thresholds or hyperparameters were selected on the four test scores.
- Models were `amazon/chronos-2`, `google/timesfm-3.0-pytorch` and `Datadog/Toto-2.0-313m`. The [cache helper](../../../bench/cache_stacking_pilot.py) records exact revisions and SHA-256 digests. The pilot ran on Windows with Python 3.12.16, PyTorch 2.15.0+cpu, batch size 64 and four CPU threads. See [dependencies](../../../requirements-stacking.txt).
- The runner logged 28.38 seconds for Chronos, 43.72 for TimesFM and 44.60 for Toto across base and changed-context forecasts, including validation. These timings exclude downloads and loading. Fitting all four stacks from cached forecasts took about 0.09 seconds in the saved run. All three models ran even for datasets where the stack assigned a near-zero weight.
- Median and mean CRPS, MASE, relative scores and coverage matched the corresponding [archived 2,048-step rows](../../v2/ensemble_per_dataset.csv) within 0.000001. A second scoring pass reproduced the per-dataset table. Replaying the saved JSON specifications reproduced all four stack CRPS scores.
- The wrappers can return crossing quantiles. The stack had six affected steps on Jena and one on Saugeen, 7 of 3,090 in total. No method sorted its quantiles in this comparison, preserving agreement with the archived controls. Verify a common sorting policy across all methods before using the intervals downstream.

## Next evaluation

Keep this configuration fixed for the full 41-dataset comparison. Include the existing inverse-validation-error method on matching inputs. Report paired changes and losses by domain and frequency. Use separate development families for any later penalty or window-count tuning. Reserve fresh dataset families for the final decision and account for related resampled datasets when estimating uncertainty.
