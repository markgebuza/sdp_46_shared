# Repository integration

The repository keeps shared code in `bench/` and `retrieval/`, research instructions and notebooks in `experiments/`, and published benchmark outputs accessible through the [results index](../results/README.md). Each source branch’s commits are retained in the integration history.

| Source | Revision | Integration decision |
| --- | --- | --- |
| `main` | `b1b9da2` | Keep the original benchmark tables and existing shared paths. |
| `Mark` | `bb02781` | Included through the stacking branch. Keep rolling validation, candidate selection, ensembles, and the 41-configuration benchmark. |
| `feature/quantile-stacking` | `4255ec6` | Keep the stacker, replay tools, tests, and published four-dataset pilot at their existing paths. Move the original project README’s stacking detail into the [stacking guide](stacking.md). |
| `feature/top-k-retrieval` | `69ceed0` | Merge the package, commands, tests, and 18-configuration evaluation. Keep the archived score table and the retrieval commands at the paths the existing workflow uses. |
| `Anna` | `20092c5` | Import the original notebook and all ten outputs into [the preprocessing study](../experiments/preprocessing/README.md). Keep the canonical root benchmark and test directories when resolving Anna’s relocation of the older copies to `gift-eval_bench/`. |

## Verification

- All 92 combined Python tests passed in the pinned project environment. The test suite exercised the shared benchmark, stacking, and retrieval.
- The four-dataset pilot was replayed from the verified local forecast caches in a separate output directory. It reproduced the archived weights, score tables, and coverage.
- The synthetic retrieval demo ran. All nine archived retrieval CSVs reproduced against the saved 18-configuration memory, within a numerical tolerance of 1e-12.
- The preprocessing notebook and all ten result files matched Anna’s Git objects byte for byte. Its 14 Python code cells compiled. The notebook uses its own public source URLs and notebook dependencies. A full new model inference run was outside this integration check.
- All 101 local links in the project, study, and pilot documentation resolved.

The expanded 41-configuration benchmark was retained as published. The integration does not expand the stacking pilot to 41 configurations or change the default benchmark ensemble.

## Branch workflow

Review the integration PR against `main`. A merge commit preserves the source-branch ancestry. After verifying the studies and results on `main`, the team can retire topic branches once any dependent work has moved. For subsequent experiments, branch from `main` and use the [experiment checklist](../README.md#add-a-new-experiment) before opening a PR.
