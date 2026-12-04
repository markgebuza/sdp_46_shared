"""Build the short key-takeaways PDF from results/v2/summary.csv.

Usage: python -m bench.report
"""

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from bench.analyze import FIG_DIR, RESULTS, VARIANTS
from bench.models import MODELS

TAKEAWAYS = [
    "<b>TimesFM-3.0 is the most accurate single model on raw data</b>: relative MASE 0.701 / CRPS 0.539, vs "
    "Toto-2.0 0.714 / 0.552 and Chronos-2 0.712 / 0.559. It has the best CRPS on 20 of 41 datasets (Chronos-2 13, "
    "Toto-2.0 8). The models beat Seasonal Naive by about 45% in CRPS on average, and on every dataset except "
    "Chronos-2 on bitbrains_fast_storage (1.01x), so the gaps between models (1-4%) are small next to their gap "
    "to the baseline.",
    "<b>A median ensemble of the three models is the best option overall</b>: relative MASE 0.695 / CRPS 0.534 "
    "(about -1% CRPS vs TimesFM-3.0), with 81.1% interval coverage. It beats TimesFM-3.0 on 26 of 41 datasets and "
    "the best single model on 14. It costs the sum of all three models' inference time.",
    "<b>Intervals:</b> TimesFM-3.0 (80.9%) and Toto-2.0 (80.4%) cover close to the nominal 80%; Chronos-2 is "
    "slightly too narrow (77.2%). Toto-2.0 never outputs crossed quantiles; TimesFM-3.0 does on 4.9% of forecast "
    "steps and Chronos-2 on 2.4%, but sorting them changes CRPS by under 0.1%.",
    "<b>Missing values are Chronos-2's weak spot.</b> On bitbrains_rnd (13% missing) its native NaN handling "
    "gives 0.94x baseline CRPS; linearly imputing the context first cuts CRPS by 30%. TimesFM-3.0 already "
    "interpolates internally and Toto-2.0 masks missing points, so imputation moves them by under 1%, except that "
    "back-filling <i>leading</i> gaps hurts TimesFM on electricity_W (+14%), since it normally drops them. Impute "
    "interior gaps only.",
    "<b>A blanket log1p transform is harmful for every model</b> (Chronos +37%, TimesFM +190%, Toto infinite "
    "CRPS): exponentiating the forecast back amplifies the upper tail. All three blow up by >1000% on bitbrains, "
    "TimesFM-3.0 also on covid_deaths, and Toto-2.0 overflows to infinity on a sparse car_parts series. Capping at "
    "10x the history maximum contains most of the damage (Chronos 0.0%, Toto +2.1%, TimesFM +6.0% CRPS) but still "
    "does not beat raw, and covid_deaths stays +71% to +1165%. The one exception is spiky bitbrains_fast_storage, "
    "where log1p + cap helps all three (-19% to -26%).",
    "<b>Box-Cox is the better variance-stabilising transform, but only per dataset.</b> With Guerrero's lambda "
    "kept in [0, 1] it is near neutral for TimesFM-3.0 (+0.03%) and Toto-2.0 (+1.9%), but one back-transformed "
    "Chronos-2 forecast on bitbrains_fast_storage explodes (+31% overall). With the same 10x cap as log1p it is "
    "neutral on average (Chronos -0.6%, Toto -0.2%, TimesFM 0.0% CRPS), clearly better than log1p + cap, and "
    "helps on 16 model-dataset pairs (bitbrains_rnd -15% for Chronos-2, jena_weather_D -6% to -9%, m4_monthly, "
    "us_births_M) while hurting 15 (restaurant +8% for TimesFM-3.0, m4_hourly +6% for Toto-2.0). Worth choosing "
    "per dataset, not applying everywhere.",
    "<b>First differencing is the most harmful step tested</b>: +205% to +217% CRPS and +20% to +29% MASE, with "
    "intervals far too wide (97% coverage). The models forecast levels much better than changes; rebuilding "
    "levels from forecast differences also compounds the error along the horizon (SZ_TAXI_H +900%). It helps "
    "only on covid_deaths (-21% to -50%), a cumulative count series.",
    "<b>Outlier clipping (Hampel) hurts all three by 3-4% CRPS and 4-5% MASE.</b> It removes real signal: with "
    "the daily seasonal period of 1 used by GIFT-Eval, it erased the weekly pattern in us_births_D (+120-170%). "
    "It helped only on spiky bitbrains (Chronos -8%, Toto -10%).",
    "<b>Context length is the biggest lever.</b> Cutting context from 1,024 to 256 costs +6% to +8% CRPS "
    "(up to +75-103% on bizitobs and +68% for TimesFM on electricity_D). Going to 2,048 gives a further -0.2% "
    "(TimesFM) to -0.8% (Chronos-2, Toto-2.0), up to -13% on bizitobs, though TimesFM gets worse on ett1_H (+7%). "
    "Give the models as much history as you can afford.",
    "<b>Cheap post-processing is safe but nearly free of benefit.</b> Clipping at zero and rounding count data "
    "improve CRPS by under 0.4%. Sign-flip averaging (forecast x and -x, average) helps Chronos-2 (-0.6%) and "
    "TimesFM-3.0 (-0.4%) at 2x compute and is neutral for Toto. Rescaling interval width on validation windows "
    "makes things <i>worse</i>: +1.0-1.5% CRPS when tuned on one window, +0.5-0.6% on three (hurting 25 of 123 "
    "model-dataset pairs, helping 1), with coverage down to 77-79%. A widen-only version keeps coverage at 80-83% "
    "but still costs +0.3-0.4%. The raw intervals are already well calibrated; skip this step.",
    "<b>Choosing a config per dataset from its own backtest does not beat the fixed ensemble.</b> Scoring 19 "
    "options (3 models x 6 configs, plus the ensemble) on the 3 windows before the test period and taking the "
    "best gives 0.544 relative CRPS, +1.9% worse than always using the ensemble (0.534); picking only the model "
    "(+1.5%), the median of the top 3 (+1.8%) and adding calibration (+2.2%) are no better. Validation ranks "
    "options only loosely like the test does (median rank correlation 0.43; 0.40 with one window). The option "
    "that wins validation beats the ensemble there by a median 1.9% but loses to it on test by 1.4%: the gaps "
    "between options are about the size of window-to-window noise, so the pick mostly chases noise. Even a "
    "perfect per-dataset choice (oracle) would gain only 3.2% over the ensemble. Keep the ensemble as the "
    "default; a choice needs a large validation margin (switching only above ~5% was roughly break-even) "
    "or evidence pooled across similar datasets.",
    "<b>Overall sensitivity:</b> no model is clearly more robust than the others. Chronos-2 is the most "
    "sensitive to how missing data is presented, and TimesFM-3.0 the most sensitive to the log transform. All "
    "three models share the same four harmful steps: differencing, short context, log transform, outlier clipping.",
    "<b>Caveats:</b> up to 600 sampled windows per dataset, one seed, univariate mode only, CPU inference "
    "(Chronos-2 55 ms, TimesFM-3.0 60 ms, Toto-2.0 603 ms per series). Differences under ~1-2% should be read as "
    "ties, which includes the ensemble's average gain; its per-dataset win rate is the stronger evidence. "
    "TimesFM-3.0 weights are licensed for non-commercial use only.",
]
SETUP = (
    "41 GIFT-Eval datasets (hourly to monthly, 96,000+ univariate series, 13,980 test windows). GIFT-Eval "
    "protocol: horizon 48 (H), 30 (D), 8 (W), 12 (M); rolling non-overlapping test windows over the last 10% of "
    "each series (max 20). Multivariate sets are split into univariate series. Up to 600 test windows per dataset "
    "(fixed seed). Validation (for calibration and selection): the 3 horizons before the test region on up to "
    "50 series per dataset. Context = last 1,024 points. Models: Chronos-2 (120M), TimesFM-3.0 (331M), Toto-2.0-313m, CPU, "
    "zero-shot, plus a per-quantile median ensemble of the three. Scores are divided by Seasonal Naive per "
    "dataset, then combined with a geometric mean (lower is better; 1.0 = baseline). CRPS = mean weighted "
    "quantile loss over the 0.1-0.9 deciles; MASE uses the median."
)

INK = colors.HexColor("#0b0b0b")
GRID = colors.HexColor("#e1e0d9")
HEAD = colors.HexColor("#f0efec")


def pct(v: float) -> str:
    if v != v or abs(v) == float("inf"):
        return "inf"
    return "0.0%" if abs(v) < 0.05 else f"{v:+.1f}%"


def table(rows, col_widths):
    t = Table(rows, colWidths=col_widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
        ("BACKGROUND", (0, 0), (-1, 0), HEAD),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, GRID),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t


def main():
    summary = pd.read_csv(RESULTS / "summary.csv")
    runtime = pd.read_csv(RESULTS / "runtime.csv").set_index("model")
    models = list(MODELS)
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["Normal"], fontSize=9, leading=12)
    small = ParagraphStyle("small", parent=body, fontSize=7.5, leading=10, textColor=colors.HexColor("#52514e"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)

    story = [
        Paragraph("Zero-shot forecasting: TimesFM-3.0 vs Chronos-2 vs Toto-2.0", styles["Title"]),
        Paragraph(SETUP, small),
        Paragraph("Key takeaways", h2),
    ]
    story += [Paragraph(f"&bull; {t}", body) for t in TAKEAWAYS]

    raw = summary[summary.variant == "raw"].set_index("model")
    rows = [["Model", "Rel. MASE", "Rel. CRPS", "80% coverage", "Crossed quantiles", "CPU ms / series"]]
    ms = runtime.ms_per_series.to_dict()
    ms["Ensemble"] = sum(ms[m] for m in models)
    for m in models + ["Ensemble"]:
        r = raw.loc[m]
        rows.append([m, f"{r.rel_mase:.3f}", f"{r.rel_crps:.3f}", f"{r.cov80:.1%}", f"{r.crossing:.1%}",
                     f"{ms[m]:.0f}"])
    story += [Paragraph("Raw results (lower is better; Seasonal Naive = 1.000)", h2), table(rows, [1.3 * inch] + [1.05 * inch] * 5)]

    rows = [["Technique", "Type"] + [f"{m}\nMASE" for m in models] + [f"{m}\nCRPS" for m in models]]
    for v, (label, kind) in VARIANTS.items():
        if v == "raw":
            continue
        sub = summary[summary.variant == v].set_index("model")
        rows.append([label, kind] + [pct(sub.loc[m, "d_mase_pct"]) for m in models]
                    + [pct(sub.loc[m, "d_crps_pct"]) for m in models])
    bt = pd.read_csv(RESULTS / "backtest_summary.csv").set_index("method")
    labels = {
        "oracle (best test CRPS)": "Oracle: best option per dataset on test",
        "fixed: Ensemble/raw": "Fixed: median ensemble",
        "fixed: TimesFM-3.0/raw": "Fixed: TimesFM-3.0 raw",
        "backtest pick of model only (raw configs)": "Backtest pick: model only",
        "median of backtest top 3": "Backtest: median of top 3",
        "backtest pick, all windows": "Backtest pick: 3 windows",
        "backtest pick, 1 window": "Backtest pick: 1 window",
        "backtest pick + calibration": "Backtest pick + calibration",
    }
    rows = [["Choice per dataset", "Rel. CRPS", "Rel. MASE", "80% coverage", "vs ensemble", "Datasets better"]]
    for method, label in labels.items():
        r = bt.loc[method]
        rows.append([label, f"{r.rel_crps:.3f}", f"{r.rel_mase:.3f}", f"{r.cov80:.1%}",
                     pct(r.d_crps_vs_ensemble_pct), "-" if method == "fixed: Ensemble/raw" else
                     f"{r.beats_ensemble:.0f} / {r.datasets:.0f}"])
    story += [Paragraph("Choosing a config per dataset by backtest (19 options, 3 validation windows)", h2),
              table(rows, [2.3 * inch] + [0.95 * inch] * 5)]

    story += [
        Paragraph("Sensitivity: change vs raw in relative score (negative = better)", h2),
        table(rows, [1.45 * inch, 0.55 * inch] + [0.88 * inch] * 6),
        Spacer(1, 6),
        Image(str(FIG_DIR / "sensitivity_summary.png"), width=7.2 * inch, height=3.4 * inch),
        Paragraph(
            "Separate figures in results/v2/figures: dataset_forecasts.png (each dataset with each model's "
            "10-90% prediction range), raw_relative_scores.png, raw_per_dataset_heatmap.png, "
            "sensitivity_summary.png, sensitivity_per_dataset.png, interval_coverage.png. "
            "Full numbers: results/v2/summary.csv, results/v2/relative_per_dataset.csv, "
            "results/v2/backtest_summary.csv, results/v2/backtest_per_dataset.csv.", small),
    ]
    doc = SimpleDocTemplate(str(RESULTS / "key_takeaways.pdf"), pagesize=letter,
                            leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.5 * inch, bottomMargin=0.5 * inch,
                            title="TSFM evaluation: key takeaways")
    doc.build(story)


if __name__ == "__main__":
    main()
