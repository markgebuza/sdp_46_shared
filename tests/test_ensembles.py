import numpy as np
import pandas as pd

from bench.ensembles import loo_global, simplex_grid
from bench.metrics import paired_bootstrap


def test_simplex_grid_covers_every_weighting_that_sums_to_one():
    grid = simplex_grid(3, 0.1)
    assert len(grid) == 66
    np.testing.assert_allclose(grid.sum(axis=1), 1.0)
    assert (grid >= 0).all()
    assert any(np.allclose(g, [1, 0, 0]) for g in grid)


def test_paired_bootstrap_is_deterministic_and_centred_on_the_gmean_ratio():
    rng = np.random.default_rng(0)
    b = rng.uniform(0.3, 0.9, 40)
    est, lo, hi = paired_bootstrap(b * 0.95, b)
    assert np.allclose([est, lo, hi], -5.0)
    noisy = b * rng.uniform(0.9, 1.05, 40)
    assert paired_bootstrap(noisy, b) == paired_bootstrap(noisy, b)
    est, lo, hi = paired_bootstrap(noisy, b)
    assert lo < est < hi


def test_paired_bootstrap_drops_pairs_with_non_finite_scores():
    est, _, _ = paired_bootstrap([0.5, np.inf, 0.5], [1.0, 0.5, 1.0])
    assert np.isclose(est, -50.0)


def test_loo_global_picks_weights_from_the_other_datasets():
    grid = np.array([[1.0, 0.0], [0.0, 1.0]])
    scores = {"d1": (0.5, 0.9), "d2": (0.5, 0.9), "d3": (0.9, 0.1)}
    rows = [dict(dataset=d, g=g, rel_crps=s, rel_mase=s, mase=0.0, crps=0.0, cov80=0.0)
            for d, pair in scores.items() for g, s in enumerate(pair)]
    out = loo_global(pd.DataFrame(rows), grid).set_index("dataset")
    assert out.loc["d3", "rel_crps"] == 0.9  # d1 and d2 prefer weights [1, 0]
    assert out.loc["d3", "weights"] == [1.0, 0.0]
    assert "g" not in out.columns
