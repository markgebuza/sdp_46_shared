# Dataset retrieval and research memory

The [retrieval package](../../retrieval/) profiles datasets and ranks similar datasets in memory. The archived study used 18 benchmark configurations and compared Euclidean and cosine similarity, candidate budgets, and nested selection. For example, fixed cosine retrieved the best archived pipeline for 10 of 18 configurations in the nested evaluation table. The scores describe reuse of historical experiment results.

| Artifact | Purpose |
| --- | --- |
| [Original benchmark scores](../../results/metrics_per_dataset.csv) | Historical input to the memory importer |
| [Saved research memory](../../results/real_research_memory.json) | Dataset profiles and archived experiments |
| [Top-k evaluation](../../results/retrieval_summary.csv) | Coverage, regret, and hit rate by method and k |
| [Baseline comparison](../../results/baseline_summary.csv) | Budget-matched retrieval and other selection policies |
| [Nested evaluation](../../results/nested_summary.csv), [ablation](../../results/ablation_summary.csv), [bootstrap intervals](../../results/bootstrap_summary.csv) | Checks on the archived evaluation |

## Replay from the saved memory

From the repository root, use the Python environment from the [setup guide](../../README.md). The [demo](../../demo_retrieval.py) uses mock scores. The real-data evaluation commands need the archived memory JSON and can replay without re-running the forecasters. Their output paths are relative to the working directory. PowerShell example using the ignored forecast-cache directory for new outputs.

```powershell
$root = (Get-Location).Path
$python = Join-Path $root '.venv/Scripts/python.exe'
$replay = Join-Path $root 'results/preds/retrieval-replay'
New-Item -ItemType Directory -Path (Join-Path $replay 'results') -Force | Out-Null
Copy-Item -LiteralPath 'results/real_research_memory.json' -Destination (Join-Path $replay 'results')
Push-Location -LiteralPath $replay
try {
    & $python (Join-Path $root 'evaluate_retrieval.py')
    & $python (Join-Path $root 'evaluate_baselines.py')
    & $python (Join-Path $root 'evaluate_advanced.py')
} finally {
    Pop-Location
}
```

To rebuild memory in a separate checkout, use [the original dataset downloader](../../download_datasets.py) and [memory importer](../../import_benchmarks.py). The importer reads the original 18-configuration table at `results/metrics_per_dataset.csv` and writes `results/real_research_memory.json`. The downloader resolves the dataset revision at runtime. Use the checked-in memory for replaying the recorded evaluation. The expanded 41-configuration table uses a different study protocol.
