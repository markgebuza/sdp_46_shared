# AutoTime

AutoTime is the UConn Senior Design Team 46 research project on selecting time-series forecasting pipelines. It benchmarks forecasting and ensemble methods, tests adaptive preprocessing, and retrieves relevant prior experiments from research memory.

## Find the studies

| Study | Where to start |
| --- | --- |
| Forecasting benchmark | [Original 18-dataset scores](results/summary.csv) and [expanded 41-dataset overview](results/v2/results_overview.pdf) |
| Adaptive preprocessing | [Notebook, findings, and rerun instructions](experiments/preprocessing/README.md) |
| Dataset retrieval | [Research memory, evaluation, and replay instructions](experiments/retrieval/README.md) |
| Learned stacking | [Pilot results](results/stacking/pilot/README.md), [summary PDF](output/pdf/stacking-pilot-summary.pdf), and [fitting and replay guide](docs/stacking.md) |

The [results index](results/README.md) explains which study produced each result. The [system design notes](docs/autotime-pipeline-design.pdf) describe the broader project. The [integration record](docs/repository-integration.md) maps the source branches and records what was verified.

## Set up and check the repository

From the repository root, use Python 3.12. The commands below use PowerShell. The requirements file pins the shared benchmark environment and supports the retrieval tests. The preprocessing notebook declares its own additional notebook dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-stacking.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Try the retrieval demo with synthetic inputs and mock experiment scores. It needs no datasets or model weights.

```powershell
.\.venv\Scripts\python.exe demo_retrieval.py
```

To rebuild the four-dataset stacking pilot, cache the pinned inputs and forecasts first. The initial download includes about 3 GB of model weights. Skip the cache command if matching forecasts are already present. The replay output below goes in the ignored cache directory so the published results stay intact.

```powershell
.\.venv\Scripts\python.exe -m bench.cache_stacking_pilot
.\.venv\Scripts\python.exe -m bench.stacking --datasets ett1_D jena_weather_D saugeenday_D us_births_D --out results/preds/stacking-replay
```

## Repository layout

| Path | Contents |
| --- | --- |
| [`bench/`](bench/) | Shared model runners, metrics, backtests, and ensembles |
| [`retrieval/`](retrieval/) | Statistical profiles, similarity scoring, and research memory |
| [`experiments/`](experiments/) | Study notebooks and instructions. Existing retrieval commands still run from their original paths. |
| [`results/`](results/README.md) | Recorded scores, fitted weights, plots, and benchmark reports |
| [`docs/`](docs/) | Design notes, the stacking guide, and integration decisions |
| [`tests/`](tests/) | Benchmark, stacking, and retrieval tests |

## Add a new experiment

Start from `main` on a short-lived branch. Give the study a named folder. Record the source commit, dataset and checkpoint revisions where available, environment, split and forecast settings, exact command, metrics, and limitations. Save small summaries and useful plots or fitted ensemble weights. Keep source datasets, checkpoints, virtual environments, and raw forecast caches in the ignored local paths. Run the tests and link the study from the results index when opening a pull request.
