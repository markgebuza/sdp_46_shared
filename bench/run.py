"""Compute and cache the model runs that pipeline specs need (see bench.pipeline).

Usage: python -m bench.run [--models ...] [--presets ...] [--spec FILE.json ...] [--datasets ...]

--presets runs named specs from bench.pipeline.PRESETS for every --models entry (default: all presets).
--spec adds specs from JSON files, each holding one spec or a list of specs; --models does not apply to them.

Every run forecasts the test tasks and the validation (backtest) windows. A run that changes the model
input only re-runs the tasks whose input actually changes; all other tasks reuse the base run (same model
and parameters, default context, no preprocessing), so results are identical where a technique is a no-op.
Cached runs whose validation forecasts are missing or stale (other validation windows) get only those redone.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from bench.data import Dataset, Task, dataset_names, load_dataset
from bench.models import MODELS
from bench.pipeline import PRED_DIR, PRESETS, Pipeline, from_json, has_val, prepare, task_index


def changed(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape != b.shape or not np.array_equal(a, b, equal_nan=True)


def forecast(model, ds: Dataset, tasks: list[Task], p: Pipeline, base_q: np.ndarray | None) -> tuple[np.ndarray, int]:
    contexts, inverses, todo = [], [], []
    for k, task in enumerate(tasks):
        ctx, inv = prepare(ds.history(task), ds.season, p)
        if base_q is None or changed(ctx, ds.history(task)[-p.base.ctx :]):
            contexts.append(ctx)
            inverses.append(inv)
            todo.append(k)
    out = np.empty((len(tasks), ds.horizon, 9)) if base_q is None else base_q.copy()
    if todo:
        q = model.predict(contexts, ds.horizon, **dict(p.params))
        for row, (k, inv) in enumerate(zip(todo, inverses)):
            r = q[row]
            for f in reversed(inv):
                r = f(r)
            out[k] = r
    return out, len(todo)


def load_specs(paths: list[str]) -> list:
    specs = []
    for path in paths:
        data = json.loads(Path(path).read_text())
        specs += [from_json(d) for d in (data if isinstance(data, list) else [data])]
    return specs


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--presets", nargs="*", default=None, help="default: all presets, unless --spec is given")
    parser.add_argument("--spec", nargs="+", default=[], help="JSON files with one spec or a list of specs")
    parser.add_argument("--datasets", nargs="+", default=dataset_names())
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")
    torch.set_num_threads(args.threads)

    presets = args.presets if args.presets is not None else ([] if args.spec else list(PRESETS))
    specs = [PRESETS[name](m) for name in presets for m in args.models] + load_specs(args.spec)
    runs = set().union(*(s.runs() for s in specs)) if specs else set()
    runs |= {p.base for p in runs}
    unknown = {p.model for p in runs} - set(MODELS)
    if unknown:
        raise SystemExit(f"unknown model(s) {sorted(unknown)}; expected one of {list(MODELS)}")
    # Base runs first, since the others reuse them.
    ordered = sorted(runs, key=lambda p: (p.model, p != p.base, p.run_key))

    datasets = {name: load_dataset(name) for name in args.datasets}
    timing_path = PRED_DIR / "timing.jsonl"
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    model, model_name = None, None
    for p in ordered:
        for name, ds in datasets.items():
            path = PRED_DIR / p.run_key / p.model / f"{name}.npz"
            arrays = dict(np.load(path)) if path.exists() else {}
            need_test = "test" not in arrays
            need_val = bool(ds.val_tasks) and not has_val(arrays, ds)
            if not (need_test or need_val):
                continue
            if model_name != p.model:
                model, model_name = MODELS[p.model](), p.model
            base = None if p == p.base else np.load(PRED_DIR / p.base.run_key / p.model / f"{name}.npz")
            t0 = time.perf_counter()
            n_run = 0
            if need_test:
                arrays["test"], n = forecast(model, ds, ds.tasks, p, None if base is None else base["test"])
                n_run += n
            if need_val:
                arrays["val"], n = forecast(model, ds, ds.val_tasks, p, None if base is None else base["val"])
                arrays["val_tasks"] = task_index(ds.val_tasks)
                n_run += n
            seconds = time.perf_counter() - t0
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **arrays)
            record = dict(model=p.model, config=p.run_key, dataset=name, n_run=n_run, seconds=seconds)
            with timing_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"{p.model:12s} {p.run_key:24s} {name:28s} ran={n_run:4d} {seconds:7.1f}s", flush=True)


if __name__ == "__main__":
    main()
