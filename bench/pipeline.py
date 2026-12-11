"""Pipeline specs: preprocessing chain -> model + inference parameters -> post-processing chain.

A Pipeline's model input (model, ctx, pre, params) names one cached model run,
results/preds/<run_key>/<model>/<dataset>.npz, stored on the data scale (preprocessing inverses
already applied). Post-processing is applied when a forecast is loaded, so changing it never needs
the model again. An Ensemble combines member specs per quantile, then applies its own post steps.

JSON form (steps are a name or {"name": ..., **params}):
    {"model": "TimesFM-3.0", "ctx": 2048, "pre": ["impute"], "params": {"use_symmetric_averaging": true},
     "post": ["sort", {"name": "cap", "factor": 10}]}
    {"ensemble": "median", "members": [{"model": "Chronos-2"}, {"model": "Toto-2.0"}], "post": ["clip0"]}
    {"ensemble": "mean", "members": [...], "weights": [0.7, 0.3]}  (weights: mean only, normalised to sum 1)
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Union

import numpy as np

from bench.data import Dataset, Task
from bench.features import guerrero_lambda
from bench.metrics import crps
from bench.transforms import (
    boxcox,
    can_log,
    cap_to_history,
    clip_nonneg,
    hampel_clip,
    impute_linear,
    inv_boxcox,
    is_integer_valued,
    median_ensemble,
    round_counts,
    scale_spread,
    sort_quantiles,
    undifference,
)

PRED_DIR = Path(__file__).resolve().parent.parent / "results" / "preds"
RAW_CTX = 1024
CALIB_GRID = np.round(np.arange(0.5, 2.51, 0.05), 2)

Inverse = Callable[[np.ndarray], np.ndarray]


def _negate(ctx, season):
    return -ctx, lambda q: -q[..., ::-1]  # quantile a of -Y is -(quantile 1-a of Y)


def _log1p(ctx, season):
    return (np.log1p(ctx), np.expm1) if can_log(ctx) else (ctx, None)


def _boxcox(ctx, season, lam=None):
    """Box-Cox on strictly positive contexts; lam defaults to Guerrero's estimate, kept within [0, 1]
    because negative lambdas make the back-transform blow up on forecasts near the top of its range."""
    finite = ctx[np.isfinite(ctx)]
    if finite.size == 0 or finite.min() <= 0:
        return ctx, None
    if lam is None:
        lam = float(np.clip(guerrero_lambda(impute_linear(ctx), season), 0.0, 1.0))
    return boxcox(ctx, lam), lambda q: inv_boxcox(q, lam)


def _diff(ctx, season, lag=1):
    if len(ctx) <= lag:
        return ctx, None
    return ctx[lag:] - ctx[:-lag], lambda q: undifference(q, ctx, lag)


# name -> fn(context, season, **params) -> (new context, inverse for the forecast or None)
PRE_STEPS = {
    "impute": lambda ctx, season: (impute_linear(ctx), None),
    "hampel": lambda ctx, season, **kw: (hampel_clip(ctx, season, **kw), None),
    "log1p": _log1p,
    "boxcox": _boxcox,
    "diff": _diff,
    "negate": _negate,
}
POST_STEPS = ("sort", "clip0", "round", "cap", "calib")
COMBINE = {"median": median_ensemble, "mean": lambda qs: np.mean(np.stack(qs), axis=0)}

Step = tuple[str, tuple[tuple[str, object], ...]]


def _params(params) -> tuple[tuple[str, object], ...]:
    items = tuple(sorted(dict(params).items()))
    for k, v in items:
        if not isinstance(v, (bool, int, float, str)):
            raise ValueError(f"parameter {k!r} must be a JSON scalar, got {v!r}")
    return items


def _step(step, allowed) -> Step:
    if isinstance(step, str):
        name, params = step, {}
    elif isinstance(step, dict):
        params = dict(step)
        name = params.pop("name")
    else:
        name, params = step
    if name not in allowed:
        raise ValueError(f"unknown step {name!r}; expected one of {sorted(allowed)}")
    return name, _params(params)


def _fmt(step: Step) -> str:
    name, params = step
    return name if not params else f"{name}({','.join(f'{k}={v}' for k, v in params)})"


def _step_json(step: Step):
    name, params = step
    return name if not params else {"name": name, **dict(params)}


@dataclass(frozen=True)
class Pipeline:
    model: str
    ctx: int = RAW_CTX
    pre: tuple = ()
    params: tuple = ()
    post: tuple = ()

    def __post_init__(self):
        if self.ctx < 1:
            raise ValueError(f"ctx must be positive, got {self.ctx}")
        object.__setattr__(self, "pre", tuple(_step(s, PRE_STEPS) for s in self.pre))
        object.__setattr__(self, "params", _params(self.params))
        object.__setattr__(self, "post", tuple(_step(s, POST_STEPS) for s in self.post))

    @property
    def run_key(self) -> str:
        parts = [f"ctx{self.ctx}"] if self.ctx != RAW_CTX else []
        parts += [_fmt(s) for s in self.pre] + [f"{k}={v}" for k, v in self.params]
        return "+".join(parts) or "raw"

    @property
    def base(self) -> "Pipeline":
        """Same model and parameters on the unchanged default context: tasks whose input is unchanged reuse it."""
        return Pipeline(self.model, params=self.params)

    def runs(self) -> set["Pipeline"]:
        return {replace(self, post=())}


@dataclass(frozen=True)
class Ensemble:
    members: tuple
    combine: str = "median"
    post: tuple = ()
    weights: tuple = ()

    def __post_init__(self):
        if self.combine not in COMBINE:
            raise ValueError(f"unknown combine {self.combine!r}; expected one of {sorted(COMBINE)}")
        if not self.members:
            raise ValueError("an ensemble needs at least one member")
        object.__setattr__(self, "members", tuple(self.members))
        if len(self.weights):
            w = np.asarray(self.weights, dtype=float)
            if self.combine != "mean" or len(w) != len(self.members) or (w < 0).any() or not w.sum() > 0:
                raise ValueError("weights need combine='mean', one non-negative weight per member and a positive sum")
            object.__setattr__(self, "weights", tuple(float(x) for x in w / w.sum()))
        object.__setattr__(self, "post", tuple(_step(s, POST_STEPS) for s in self.post))

    def runs(self) -> set[Pipeline]:
        return set().union(*(m.runs() for m in self.members))


Spec = Union[Pipeline, Ensemble]


def from_json(d: dict) -> Spec:
    if "ensemble" in d:
        return Ensemble([from_json(m) for m in d["members"]], d["ensemble"], d.get("post", ()), d.get("weights", ()))
    return Pipeline(d["model"], d.get("ctx", RAW_CTX), d.get("pre", ()), d.get("params", {}), d.get("post", ()))


def to_json(spec: Spec) -> dict:
    if isinstance(spec, Ensemble):
        out = {"ensemble": spec.combine, "members": [to_json(m) for m in spec.members]}
        if spec.weights:
            out["weights"] = list(spec.weights)
    else:
        out = {"model": spec.model, "ctx": spec.ctx, "pre": [_step_json(s) for s in spec.pre],
               "params": dict(spec.params)}
    out["post"] = [_step_json(s) for s in spec.post]
    return out


# Named specs per model, as reported by bench.analyze.
PRESETS: dict[str, Callable[[str], Spec]] = {
    "raw": lambda m: Pipeline(m),
    "impute": lambda m: Pipeline(m, pre=["impute"]),
    "log1p": lambda m: Pipeline(m, pre=["log1p"]),
    # The cap keeps one exploding back-transformed forecast from dominating pooled CRPS.
    "log1p_cap": lambda m: Pipeline(m, pre=["log1p"], post=["cap"]),
    "hampel": lambda m: Pipeline(m, pre=["hampel"]),
    "ctx256": lambda m: Pipeline(m, ctx=256),
    "ctx2048": lambda m: Pipeline(m, ctx=2048),
    "flip": lambda m: Ensemble([Pipeline(m), Pipeline(m, pre=["negate"])], combine="mean"),
    "sort": lambda m: Pipeline(m, post=["sort"]),
    "clip0": lambda m: Pipeline(m, post=["clip0"]),
    "round": lambda m: Pipeline(m, post=["round"]),
    "calib": lambda m: Pipeline(m, post=["sort", "calib"]),
    "calib_widen": lambda m: Pipeline(m, post=["sort", {"name": "calib", "widen_only": True}]),
    "boxcox": lambda m: Pipeline(m, pre=["boxcox"]),
    "boxcox_cap": lambda m: Pipeline(m, pre=["boxcox"], post=["cap"]),
    "diff": lambda m: Pipeline(m, pre=["diff"]),
    "post_all": lambda m: Pipeline(m, post=["sort", "calib", "clip0"]),
}


def prepare(history: np.ndarray, season: int, p: Pipeline) -> tuple[np.ndarray, list[Inverse]]:
    """Model context for one task, and the inverses to apply (in reverse order) to its forecast."""
    ctx = history[-p.ctx :]
    inverses = []
    for name, params in p.pre:
        ctx, inv = PRE_STEPS[name](ctx, season, **dict(params))
        if inv is not None:
            inverses.append(inv)
    return ctx, inverses


def _tasks(ds: Dataset, split: str):
    return ds.tasks if split == "test" else ds.val_tasks


def task_index(tasks: list[Task]) -> np.ndarray:
    """(n, 2) series and start of each task, stored with validation forecasts to detect stale ones."""
    return np.array([(t.series, t.start) for t in tasks], dtype=np.int64).reshape(-1, 2)


def has_val(arrays, ds: Dataset) -> bool:
    return "val_tasks" in arrays and np.array_equal(arrays["val_tasks"], task_index(ds.val_tasks))


def load_run(p: Pipeline, ds: Dataset, split: str = "test") -> np.ndarray:
    path = PRED_DIR / p.run_key / p.model / f"{ds.name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"no cached run {p.run_key!r} for {p.model} on {ds.name}; run bench.run first")
    arrays = np.load(path)
    if split == "val" and not has_val(arrays, ds):
        raise FileNotFoundError(f"run {p.run_key!r} for {p.model} on {ds.name} has no forecasts for the current "
                                "validation windows; run bench.run first")
    return arrays[split]


def fit_spread(spec: Spec, ds: Dataset, widen_only: bool = False) -> float:
    """Interval-width factor that minimises CRPS of spec's forecasts on the validation windows (1.0 if none)."""
    if not ds.val_tasks:
        return 1.0
    grid = CALIB_GRID[CALIB_GRID >= 1.0] if widen_only else CALIB_GRID
    val_y = np.stack([ds.target(t) for t in ds.val_tasks])
    val_q = sort_quantiles(forecast(spec, ds, "val"))
    scores = [crps(val_y, scale_spread(val_q, f)) for f in grid]
    return float(grid[int(np.nanargmin(scores))])


def _post(spec: Spec, q: np.ndarray, ds: Dataset, split: str) -> np.ndarray:
    histories = [ds.history(t) for t in _tasks(ds, split)]
    for i, (name, params) in enumerate(spec.post):
        params = dict(params)
        if name == "sort":
            q = sort_quantiles(q)
        elif name == "clip0":
            q = clip_nonneg(q, np.array([np.nanmin(h, initial=0.0) >= 0 for h in histories]))
        elif name == "round":
            q = round_counts(q, np.array([is_integer_valued(h) for h in histories]))
        elif name == "cap":
            nonneg = np.array([np.nanmin(h, initial=0.0) >= 0 for h in histories])
            hist_max = np.array([np.nanmax(h, initial=0.0) for h in histories])
            q = np.where(nonneg[:, None, None], cap_to_history(q, hist_max, **params), q)
        elif name == "calib":
            q = scale_spread(q, fit_spread(replace(spec, post=spec.post[:i]), ds, **params))
    return q


def forecast(spec: Spec, ds: Dataset, split: str = "test") -> np.ndarray:
    """Quantile forecasts (n_tasks, horizon, 9) of a spec on a dataset's test or val tasks, from the cache."""
    if isinstance(spec, Ensemble):
        qs = [forecast(m, ds, split) for m in spec.members]
        q = np.tensordot(spec.weights, np.stack(qs), axes=1) if spec.weights else COMBINE[spec.combine](qs)
    else:
        q = load_run(spec, ds, split)
    return _post(spec, q, ds, split)
