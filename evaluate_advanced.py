
"""Nested cross-validation, ablation and uncertainty analysis."""

import numpy as np
import pandas as pd

from retrieval.memory import ResearchMemory
from retrieval.retriever import retrieve_top_k
from retrieval.similarity import FEATURE_KEYS

from evaluate_baselines import (
    get_scores,
    global_ranking,
    neighbor_ranking,
    hybrid_ranking,
    candidate_ranking,
    weighted_ranking,
    measure,
)


BUDGET = 5
SEED = 42
BOOTSTRAP_TRIALS = 10000

METHODS = [
    "global_best",
    "cosine",
    "euclidean",
    "hybrid",
] + [
    f"weighted_{method}_k{k}"
    for method in ["cosine", "euclidean"]
    for k in [3, 5, 10]
]


def recommend(query, refs, method):

    global_order = global_ranking(refs)

    if method == "global_best":
        return global_order[:BUDGET]

    if method == "hybrid":
        neighbors = hybrid_ranking(query, refs)

        return candidate_ranking(
            neighbors, global_order
        )[:BUDGET]

    if method.startswith("weighted_"):

        _, metric, k = method.split("_")

        return weighted_ranking(
            query,
            refs,
            method=metric,
            k=int(k[1:]),
        )[:BUDGET]

    neighbors = neighbor_ranking(
        query, refs, method
    )

    return candidate_ranking(
        neighbors, global_order
    )[:BUDGET]


def nested_evaluation(entries):

    results = []

    for i, query in enumerate(entries, 1):

        refs = [
            e for e in entries
            if e["dataset"] != query["dataset"]
        ]

        # Inner loop: select the method using
        # reference datasets only.
        performance = {}

        for method in METHODS:

            regrets = []

            for inner_query in refs:

                inner_refs = [
                    e for e in refs
                    if e["dataset"] != inner_query["dataset"]
                ]

                candidates = recommend(
                    inner_query,
                    inner_refs,
                    method,
                )

                result = measure(
                    candidates,
                    get_scores(inner_query),
                )

                regret = result["regret"]

                regrets.append(
                    regret if np.isfinite(regret)
                    else float("inf")
                )

            performance[method] = np.mean(regrets)

        selected = min(
            METHODS,
            key=lambda m: performance[m],
        )

        print(
            f"[{i}/{len(entries)}] "
            f"{query['dataset']} -> {selected}"
        )

        # Outer loop: evaluate on the held-out dataset.
        scores = get_scores(query)

        for label, method in [
            ("nested_selection", selected),
            ("global_best", "global_best"),
            ("fixed_cosine", "cosine"),
        ]:

            result = measure(
                recommend(query, refs, method),
                scores,
            )

            results.append({
                "dataset": query["dataset"],
                "strategy": label,
                "selected_method": method,
                **result,
            })

    return pd.DataFrame(results)


def ablation_evaluation(entries):

    results = []

    for removed in ["none", *FEATURE_KEYS]:

        for query in entries:

            refs = [
                e for e in entries
                if e["dataset"] != query["dataset"]
            ]

            # Set the removed feature to a constant
            # across all datasets and the query.
            def modified(entry):

                result = {
                    **entry,
                    "profile": entry["profile"].copy(),
                }

                if removed != "none":
                    result["profile"][removed] = 0.0

                return result

            modified_query = modified(query)
            modified_refs = [modified(e) for e in refs]

            candidates = recommend(
                modified_query,
                modified_refs,
                "cosine",
            )

            result = measure(
                candidates,
                get_scores(query),
            )

            results.append({
                "dataset": query["dataset"],
                "removed_feature": removed,
                **result,
            })

    return pd.DataFrame(results)


def bootstrap_comparison(df):

    pivot = df.pivot(
        index="dataset",
        columns="strategy",
        values="regret",
    )

    rng = np.random.default_rng(SEED)
    results = []

    for strategy in [
        "nested_selection",
        "fixed_cosine",
    ]:

        # Positive difference favors retrieval.
        differences = (
            pivot["global_best"] - pivot[strategy]
        ).dropna().to_numpy()

        if len(differences) == 0:
            continue

        samples = rng.choice(
            differences,
            size=(
                BOOTSTRAP_TRIALS,
                len(differences),
            ),
            replace=True,
        )

        means = samples.mean(axis=1)

        lower, upper = np.percentile(
            means, [2.5, 97.5]
        )

        results.append({
            "strategy": strategy,
            "datasets": len(differences),
            "mean_improvement_pp": differences.mean(),
            "ci_lower": lower,
            "ci_upper": upper,
            "ci_excludes_zero": (
                lower > 0 or upper < 0
            ),
        })

    return pd.DataFrame(results)


def summarize(df, group):

    summary = df.groupby(group).agg(
        datasets=("dataset", "count"),
        hit_rate=("hit", "mean"),
        coverage=("coverage", "mean"),
        mean_regret=("regret", "mean"),
        median_regret=("regret", "median"),
    ).reset_index()

    summary["hit_rate"] *= 100
    summary["coverage"] *= 100

    return summary


def main():

    entries = ResearchMemory(
        "results/real_research_memory.json"
    ).get_entries()

    print("\nNESTED CROSS-VALIDATION")
    print("=" * 70)

    nested = nested_evaluation(entries)
    nested_summary = summarize(nested, "strategy")

    print(nested_summary.round(4).to_string(index=False))

    print("\nSELECTED METHODS")

    print(
        nested[
            nested["strategy"] == "nested_selection"
        ]["selected_method"].value_counts()
    )

    print("\nFEATURE ABLATION")
    print("=" * 70)

    ablation = ablation_evaluation(entries)

    ablation_summary = summarize(
        ablation, "removed_feature"
    )

    print(ablation_summary.round(4).to_string(index=False))

    print("\nPAIRED BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 70)

    bootstrap = bootstrap_comparison(nested)

    print(bootstrap.round(4).to_string(index=False))

    nested.to_csv(
        "results/nested_evaluation.csv",
        index=False,
    )

    nested_summary.to_csv(
        "results/nested_summary.csv",
        index=False,
    )

    ablation.to_csv(
        "results/ablation_evaluation.csv",
        index=False,
    )

    ablation_summary.to_csv(
        "results/ablation_summary.csv",
        index=False,
    )

    bootstrap.to_csv(
        "results/bootstrap_summary.csv",
        index=False,
    )

    print("\nAdvanced evaluation completed successfully.")


if __name__ == "__main__":
    main()
