"""Build the autotuning-features PDF from results/meta_eval_splits.csv and the cached feature table.

Usage: python -m bench.meta_eval && python -m bench.meta_report
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer

from bench.analyze import FIG_DIR, GRID, INK, INK_2, MUTED, RESULTS, SURFACE, style
from bench.meta_eval import CONFIGS, METRICS, TABLE_PATH, split_scores, summarize
from bench.report import pct, table

FIXED = "fixed best on train"
ORACLE = "oracle (best option per task)"
SELECTORS = ["kNN on all features", "kNN on series features", "kNN on landmarks"]
FIGURE = FIG_DIR / "autotune_selector.png"

FEATURES = [
    ("Context", "log history length, log cycles seen, log history / horizon, log season, season-unidentifiable flag"),
    ("Trend / season", "trend and seasonal strength from a moving-average decomposition, trend slope and curvature, "
                       "remainder lag-1 autocorrelation"),
    ("Autocorrelation", "ACF at lag 1 and at the season, lag-1 ACF of the differenced series, spectral entropy, "
                        "dominant periodogram period / season"),
    ("Stationarity", "KPSS statistic, largest jump between adjacent block means"),
    ("Distribution", "fraction zero / missing, integer and non-negative flags, coefficient of variation, skew, "
                     "kurtosis, Guerrero Box-Cox lambda, block-variance heteroscedasticity"),
    ("Quality", "Hampel outlier rate (same clip as the preprocessing step), longest flat run"),
    ("Intermittency", "average demand interval (ADI), CV<super>2</super> of non-zero values"),
    ("Landmarks", "log MASE of naive, seasonal naive, drift, mean and simple exponential smoothing when forecasting "
                  "the last horizon of the history from the points before it"),
]


def left_aligned(t):
    t.setStyle([("ALIGN", (0, 0), (-1, -1), "LEFT"), ("VALIGN", (0, 0), (-1, -1), "TOP")])
    return t


def left_columns(t, n: int):
    t.setStyle([("ALIGN", (0, 0), (n - 1, -1), "LEFT")])
    return t


def per_dataset_gain(results: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, geometric-mean % change vs the fixed choice over the splits where it was a test dataset."""
    w = results.pivot_table(index=["split", "dataset"], columns="method", values="rel")
    out = pd.DataFrame({
        m: 100 * (np.exp(np.log(w[m] / w[FIXED]).groupby("dataset").mean()) - 1) for m in (SELECTORS[0], ORACLE)
    })
    return out.sort_values(SELECTORS[0])


def change_vs_fixed(results: pd.DataFrame) -> pd.DataFrame:
    wide = split_scores(results)
    return 100 * (wide.div(wide[FIXED], axis=0) - 1)


def make_figure(by_metric: dict[str, pd.DataFrame]) -> tuple[float, float]:
    n_datasets = by_metric[METRICS[0]].dataset.nunique()
    size = (11, max(4.4, 0.13 * n_datasets + 1.4) * len(METRICS))
    fig, axes = plt.subplots(len(METRICS), 2, figsize=size, facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1, 1.3]})
    rng = np.random.default_rng(0)
    for (ax1, ax2), metric in zip(axes, METRICS):
        results = by_metric[metric]
        change = change_vs_fixed(results)
        name = metric.upper()
        for i, m in enumerate(SELECTORS):
            v = change[m].to_numpy()
            ax1.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=12, color=INK_2, alpha=0.45, linewidths=0)
            ax1.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, linewidth=2.2)
        ax1.axvline(0, color=MUTED, linewidth=1)
        ax1.set_yticks(range(len(SELECTORS)),
                       [f"{m.replace('kNN on ', '')}\nmean {pct(change[m].mean())}" for m in SELECTORS])
        ax1.invert_yaxis()
        ax1.set_xlabel(f"% change in relative {name} vs fixed choice (negative = better)", fontsize=8, color=INK_2)
        ax1.set_title(f"{name}: per split (50 random train/test splits)", fontsize=10, color=INK, loc="left")
        style(ax1, grid_axis="x")

        gain = per_dataset_gain(results)
        y = np.arange(len(gain))
        ax2.barh(y + 0.2, gain[ORACLE], height=0.4, color=GRID, label="Best option per task (hindsight)")
        ax2.barh(y - 0.2, gain[SELECTORS[0]], height=0.4, color=INK_2, label="kNN selector, all features")
        ax2.axvline(0, color=MUTED, linewidth=1)
        ax2.set_yticks(y, gain.index, fontsize=7)
        ax2.invert_yaxis()
        ax2.set_xlabel(f"% change in {name} vs fixed choice when the dataset is held out", fontsize=8, color=INK_2)
        ax2.set_title(f"{name}: per test dataset", fontsize=10, color=INK, loc="left")
        ax2.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
                   labelcolor=INK_2)
        style(ax2, grid_axis="x")
    fig.tight_layout(h_pad=3)
    fig.savefig(FIGURE, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return size


def fixed_choices(results: pd.DataFrame) -> str:
    counts = results.drop_duplicates("split").fixed_option.value_counts()
    return ", ".join(f"{o} ({c} split{'s' if c > 1 else ''})" for o, c in counts.items())


def main():
    results = pd.read_csv(RESULTS / "meta_eval_splits.csv")
    by_metric = {m: results[results.metric == m] for m in METRICS}
    summary = {m: summarize(r) for m, r in by_metric.items()}
    gain = {m: per_dataset_gain(r)[SELECTORS[0]] for m, r in by_metric.items()}
    features = pd.read_csv(TABLE_PATH)
    dropped = {m: int((~np.isfinite(features[[c for c in features if c.startswith(f"{m}::")] + [f"snaive_{m}"]]))
                      .any(axis=1).sum()) for m in METRICS}
    fig_w, fig_h = make_figure(by_metric)

    n_splits = results.split.nunique()
    n_test = results[(results.metric == "mase") & (results.split == 0)].dataset.nunique()
    n_datasets = features.dataset.nunique()
    s_mase, s_crps = summary["mase"], summary["crps"]

    def headline(m: str) -> str:
        s = summary[m]
        return (f"{pct(s.loc[SELECTORS[0]].pct_vs_fixed)} "
                f"({s.loc[SELECTORS[0]].mean_rel:.3f} vs {s.loc[FIXED].mean_rel:.3f}), better in "
                f"{s.loc[SELECTORS[0]].win_rate_vs_fixed:.0%} of splits")

    setup = (
        f"Goal: describe each forecasting task by a vector of scale-free features so that an autotuner can choose "
        f"a model and preprocessing per task. Options: 3 models (Chronos-2, TimesFM-3.0, Toto-2.0) x "
        f"{len(CONFIGS)} input setups ({', '.join(CONFIGS)}) = {3 * len(CONFIGS)} options, scored with the cached "
        f"forecasts from bench.run. log1p_cap is the log transform with forecasts capped at 10x the history maximum, "
        f"as in key_takeaways.pdf. {len(features):,} test tasks from {n_datasets} GIFT-Eval datasets. Features use "
        f"only each task's history (last 1,024 points), never its forecast window. Evaluation: {n_splits} random "
        f"splits of the datasets into {n_datasets - n_test} train and {n_test} test datasets, so no dataset is in "
        f"both groups. A k-nearest-neighbour selector (k = 50, standardized features) picks, for each test task, "
        f"the option with the lowest mean log loss among its 50 nearest training tasks. It is trained separately "
        f"for each metric: MASE of the median, and CRPS (quantile loss scaled by horizon x seasonal error of the "
        f"history, like MASE). Scores are relative to Seasonal Naive per dataset (pooled CRPS as in "
        f"bench.analyze, matching it exactly), geometric mean over test datasets."
    )
    takeaways = [
        f"<b>With {n_datasets} datasets the selector no longer beats one fixed choice.</b> Using all features: MASE "
        f"{headline('mase')}; CRPS {headline('crps')}. The earlier run on 18 datasets (12 train / 6 test per split) "
        f"gave -1.2% MASE and -4.6% CRPS; with more and more varied datasets that gain is within split-to-split "
        f"noise.",
        "<b>It helps on some datasets and hurts on others.</b> Largest CRPS gains when held out: "
        + ", ".join(f"{d} ({pct(v)})" for d, v in gain["crps"].sort_values().head(4).items())
        + ". covid_deaths, which drove most of the gain in the 18-dataset run, is now among the losses below.",
        f"<b>Most of the possible gain is still untaken.</b> Picking the best option per task with hindsight gives "
        f"{pct(s_mase.loc[ORACLE].pct_vs_fixed)} MASE and {pct(s_crps.loc[ORACLE].pct_vs_fixed)} CRPS. This bound "
        f"is optimistic (part of the per-task spread is noise), but it shows room for a better selector.",
        f"<b>No feature group stands out.</b> All features: {pct(s_mase.loc[SELECTORS[0]].pct_vs_fixed)} MASE, "
        f"{pct(s_crps.loc[SELECTORS[0]].pct_vs_fixed)} CRPS. Series features alone: "
        f"{pct(s_mase.loc[SELECTORS[1]].pct_vs_fixed)} MASE, {pct(s_crps.loc[SELECTORS[1]].pct_vs_fixed)} CRPS. "
        f"Baseline errors (landmarks) alone: {pct(s_mase.loc[SELECTORS[2]].pct_vs_fixed)} MASE, "
        f"{pct(s_crps.loc[SELECTORS[2]].pct_vs_fixed)} CRPS.",
        "<b>Where it hurts:</b> the selector is worse than the fixed choice on "
        + ", ".join(f"{d} ({pct(v)})" for d, v in gain["crps"][gain["crps"] > 2].sort_values(ascending=False).items())
        + " for CRPS, and on "
        + ", ".join(f"{d} ({pct(v)})" for d, v in gain["mase"][gain["mase"] > 2].sort_values(ascending=False).items())
        + " for MASE. Datasets that look unlike any training dataset get neighbours that do not transfer.",
        f"<b>The fixed baseline differs by metric.</b> Best single option on the training datasets, MASE: "
        f"{fixed_choices(by_metric['mase'])}. CRPS: {fixed_choices(by_metric['crps'])}. The log transform appears "
        f"because the target is mean log loss, which rewards many small wins.",
        "<b>Why log1p is capped here:</b> with the uncapped transform, TimesFM-3.0 explodes on one covid_deaths "
        "series (relative CRPS around 6e7). The selector's training loss is clipped at 1e3, so it underrates that "
        "risk, and the pooled score is then decided by a single forecast. Capping (already a variant in "
        "bench.analyze) removes that; no relative score above 3 remains.",
        "<b>Bug fixed along the way:</b> is_integer_valued used np.allclose with its default relative tolerance, "
        "so any value above about 50,000 counted as a whole number (electricity_W was flagged as integer data on "
        "58% of tasks; now 0%). Re-running bench.analyze changed only the Round-counts rows for electricity_W, "
        "by about 1e-6, so the earlier takeaways stand.",
        "<b>More neighbours help, but not enough.</b> With all features, k = 10 gives +0.0% MASE / +2.8% CRPS "
        "(better than fixed in 54% / 32% of splits) and k = 200 gives -0.8% MASE / -1.1% CRPS (68% / 66%). "
        "Larger k averages out per-task noise. k = 50 is reported because it was chosen before looking at test "
        "results; tuning k properly needs a validation split inside the training datasets.",
        f"<b>Caveats and next steps:</b> one selector type; tasks whose history has zero seasonal variation cannot be "
        f"scaled and are left out ({dropped['mase']} for MASE, {dropped['crps']} for CRPS); up to 600 tasks per "
        "dataset. Next: a gradient-boosted selector (needs scikit-learn or LightGBM), a risk-aware target that "
        "penalises rare blow-ups, and foundation-model embeddings as features.",
    ]

    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["Normal"], fontSize=9, leading=12, spaceAfter=3)
    small = ParagraphStyle("small", parent=body, fontSize=7.5, leading=10, textColor=colors.HexColor("#52514e"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10, spaceAfter=0)

    rows = [["Metric", "Method", "Relative score", "Std over splits", "vs fixed", "Better than fixed in"]]
    for metric in METRICS:
        for method, r in summary[metric].iterrows():
            rows.append([metric.upper(), method, f"{r.mean_rel:.3f}", f"{r.std_rel:.3f}", pct(r.pct_vs_fixed),
                         "-" if method == FIXED else f"{r.win_rate_vs_fixed:.0%} of splits"])
    feature_rows = [["Group", "Features"]] + [[g, Paragraph(d, cell)] for g, d in FEATURES]

    story = [
        Paragraph("Task features for autotuning: can they pick the model and preprocessing?", styles["Title"]),
        Paragraph(setup, small),
        Paragraph("Key takeaways", h2),
        *[Paragraph(f"&bull; {t}", body) for t in takeaways],
        Paragraph("Results (lower is better; Seasonal Naive = 1.000)", h2),
        left_columns(table(rows, [0.6 * inch, 2.1 * inch, 1.0 * inch, 1.05 * inch, 0.75 * inch, 1.4 * inch]), 2),
        PageBreak(),
        Image(str(FIGURE), width=7.2 * inch, height=7.2 * inch * fig_h / fig_w),
        Paragraph("Feature vector (36 values per task, implemented in bench/features.py)", h2),
        left_aligned(table(feature_rows, [1.2 * inch, 6.0 * inch])),
        Spacer(1, 6),
        Paragraph(
            "Reproduce: python -m bench.meta_eval [--rebuild] then python -m bench.meta_report. Full numbers: "
            "results/meta_eval_summary.csv, results/meta_eval_splits.csv (one row per metric, split, method and "
            "test dataset). Tests: tests/test_features.py checks the features on synthetic series with known "
            "answers, the selector on synthetic datasets split into train and test groups for both metrics, and "
            "that the pooled CRPS ratio equals the CRPS definition.", small),
    ]
    doc = SimpleDocTemplate(str(RESULTS / "autotune_features.pdf"), pagesize=letter,
                            leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.5 * inch, bottomMargin=0.5 * inch,
                            title="Task features for autotuning")
    doc.build(story)


if __name__ == "__main__":
    main()
