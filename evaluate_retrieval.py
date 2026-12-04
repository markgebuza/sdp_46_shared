
"""Leave-one-dataset-out retrieval evaluation."""

import numpy as np
import pandas as pd

from retrieval.memory import ResearchMemory
from retrieval.retriever import retrieve_top_k


def config_key(config):
    return config["model"], config["variant"]


def evaluate(entries, k, method):

    records = []

    for query in entries:

        # Held-out benchmark results are only used
        # for evaluation, never for retrieval.
        scores = {}

        for exp in query["experiments"]:

            key = config_key(exp["config"])
            mase = exp["metrics"]["mase"]

            scores[key] = min(
                scores.get(key, float("inf")),
                mase,
            )

        if not scores:
            continue

        oracle_mase = min(scores.values())

        # Include tied optimal configurations
        optimal = {
            key for key, score in scores.items()
            if np.isclose(
                score, oracle_mase,
                rtol=1e-9, atol=1e-12
            )
        }

        neighbors = retrieve_top_k(
            query["profile"],
            entries,
            k=k,
            method=method,
            query_name=query["dataset"],
        )

        # Deduplicate candidate configurations
        candidates = list(dict.fromkeys(
            config_key(n["best_pipeline"])
            for n in neighbors
            if n["best_pipeline"] is not None
        ))

        valid = [
            key for key in candidates
            if key in scores
        ]

        hit = any(
            key in optimal for key in valid
        )

        recommended_mase = (
            min(scores[key] for key in valid)
            if valid else np.nan
        )

        regret = recommended_mase - oracle_mase

        relative_regret = (
            100 * regret / oracle_mase
            if oracle_mase > 0 else np.nan
        )

        reduction = (
            100 * (1 - len(valid) / len(scores))
        )

        records.append({
            "dataset": query["dataset"],
            "method": method,
            "k": k,
            "hit": int(hit),
            "oracle_mase": oracle_mase,
            "recommended_mase": recommended_mase,
            "absolute_regret": regret,
            "relative_regret_pct": relative_regret,
            "candidate_configs": len(valid),
            "total_configs": len(scores),
            "search_reduction_pct": reduction,
            "covered": int(bool(valid)),
            "neighbors": ", ".join(
                n["dataset"] for n in neighbors
            ),
        })

    return records


def main():

    memory = ResearchMemory(
        "results/real_research_memory.json"
    )

    entries = memory.get_entries()

    if len(entries) < 2:
        raise ValueError("Not enough datasets")

    records = []

    for method in ["euclidean", "cosine"]:

        for k in [1, 3, 5, 10]:

            records.extend(
                evaluate(entries, k, method)
            )

    df = pd.DataFrame(records)

    summary = df.groupby(
        ["method", "k"]
    ).agg(
        datasets=("dataset", "count"),
        hit_rate=("hit", "mean"),
        coverage=("covered", "mean"),
        mean_mase=("recommended_mase", "mean"),
        mean_regret=("relative_regret_pct", "mean"),
        median_regret=("relative_regret_pct", "median"),
        avg_candidates=("candidate_configs", "mean"),
        search_reduction=("search_reduction_pct", "mean"),
    ).reset_index()

    summary["hit_rate"] *= 100
    summary["coverage"] *= 100

    df.to_csv(
        "results/retrieval_evaluation.csv",
        index=False,
    )

    summary.to_csv(
        "results/retrieval_summary.csv",
        index=False,
    )

    print("=" * 80)
    print("AUTOTIME: REAL DATASET RETRIEVAL EVALUATION")
    print("=" * 80)

    print(summary.round(4).to_string(index=False))

    print("\nTotal held-out evaluations:", len(df))

    print("\nResults saved to:")
    print("results/retrieval_evaluation.csv")
    print("results/retrieval_summary.csv")


if __name__ == "__main__":
    main()
