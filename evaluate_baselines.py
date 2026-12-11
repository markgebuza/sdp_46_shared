
"""Budget-matched evaluation of pipeline recommendation methods."""

from collections import defaultdict

import numpy as np
import pandas as pd

from retrieval.memory import ResearchMemory
from retrieval.retriever import retrieve_top_k


BUDGETS = [1, 3, 5, 10]
RANDOM_TRIALS = 1000
SEED = 42


def config_key(config):
    return config["model"], config["variant"]


def get_scores(entry):
    scores = {}

    for exp in entry["experiments"]:
        key = config_key(exp["config"])
        value = float(exp["metrics"]["mase"])

        if np.isfinite(value) and value >= 0:
            scores[key] = min(
                scores.get(key, float("inf")), value
            )

    return scores


def global_ranking(references):
    """Rank configurations using reference datasets only."""

    ranks = defaultdict(list)

    for entry in references:
        scores = get_scores(entry)

        if not scores:
            continue

        normalized = pd.Series(scores).rank(
            method="average", pct=True
        )

        for key, rank in normalized.items():
            ranks[key].append(float(rank))

    # Penalize missing reference results
    return sorted(
        ranks,
        key=lambda key: (
            (
                sum(ranks[key])
                + len(references) - len(ranks[key])
            ) / len(references),
            key,
        ),
    )


def neighbor_ranking(query, references, method):

    return retrieve_top_k(
        query["profile"],
        references,
        k=len(references),
        method=method,
        query_name=query["dataset"],
    )


def hybrid_ranking(query, references):
    """Combine two rankings using reciprocal rank fusion."""

    scores = defaultdict(float)
    entries = {}

    for method in ["euclidean", "cosine"]:

        neighbors = neighbor_ranking(
            query, references, method
        )

        for rank, neighbor in enumerate(neighbors, 1):

            name = neighbor["dataset"]
            scores[name] += 1.0 / (60 + rank)
            entries[name] = neighbor

    names = sorted(
        scores,
        key=lambda name: (-scores[name], name)
    )

    return [entries[name] for name in names]


def weighted_ranking(query, references,
                     method="cosine", k=5):
    """Rank all configurations using similar datasets."""

    neighbors = neighbor_ranking(
        query, references, method
    )[:k]

    reference_map = {
        entry["dataset"]: entry
        for entry in references
    }

    universe = global_ranking(references)

    weighted_scores = defaultdict(float)
    total_weight = 0.0

    for rank, neighbor in enumerate(neighbors, 1):

        entry = reference_map[neighbor["dataset"]]

        scores = get_scores(entry)

        if not scores:
            continue

        # Rank-based similarity weight
        weight = 1.0 / rank

        normalized = pd.Series(scores).rank(
            method="average",
            pct=True,
        )

        for config in universe:

            # Missing configurations receive
            # the worst percentile rank.
            config_rank = float(
                normalized.get(config, 1.0)
            )

            weighted_scores[config] += (
                weight * config_rank
            )

        total_weight += weight

    if total_weight == 0:
        return universe

    return sorted(
        universe,
        key=lambda config: (
            weighted_scores[config] / total_weight,
            config,
        ),
    )



def candidate_ranking(neighbors, global_order):
    """Deduplicate retrieved configurations.

    Fill remaining budget using the global ranking.
    """

    candidates = []

    for neighbor in neighbors:

        config = neighbor["best_pipeline"]

        if config is not None:
            candidates.append(config_key(config))

    return list(dict.fromkeys(
        candidates + global_order
    ))


def measure(candidates, scores):

    valid = [
        key for key in candidates
        if key in scores
    ]

    oracle = min(scores.values())

    if not valid:
        return {
            "hit": 0.0,
            "coverage": 0.0,
            "regret": np.nan,
            "evaluated": 0,
        }

    best = min(scores[key] for key in valid)

    return {
        "hit": float(np.isclose(
            best, oracle,
            rtol=1e-9,
            atol=1e-12,
        )),
        "coverage": 1.0,
        "regret": (
            100 * (best - oracle) / oracle
            if oracle > 0 else np.nan
        ),
        "evaluated": len(valid),
    }


def evaluate(entries):

    rng = np.random.default_rng(SEED)
    records = []

    for query in entries:

        name = query["dataset"]

        references = [
            entry for entry in entries
            if entry["dataset"] != name
        ]

        scores = get_scores(query)

        if not scores:
            continue

        global_order = global_ranking(references)

        # Candidate universe comes from reference data,
        # not the held-out benchmark scores.
        universe = sorted(set(global_order))

        rankings = {
            "global_best": global_order,
        }

        for method in ["euclidean", "cosine"]:

            neighbors = neighbor_ranking(
                query, references, method
            )

            rankings[method] = candidate_ranking(
                neighbors, global_order
            )

        rankings["hybrid"] = candidate_ranking(
            hybrid_ranking(query, references),
            global_order,
        )

        for method in ["cosine", "euclidean"]:

            for k in [3, 5, 10]:

                rankings[f"weighted_{method}_k{k}"] = (
                    weighted_ranking(
                        query,
                        references,
                        method=method,
                        k=k,
            )
        )


        for budget in BUDGETS:

            for method, ranking in rankings.items():

                candidates = ranking[:budget]

                result = measure(candidates, scores)

                records.append({
                    "dataset": name,
                    "method": method,
                    "budget": budget,
                    **result,
                })

            # Estimate expected random-search performance
            trials = []

            for _ in range(RANDOM_TRIALS):

                indices = rng.choice(
                    len(universe),
                    size=min(budget, len(universe)),
                    replace=False,
                )

                candidates = [
                    universe[i] for i in indices
                ]

                trials.append(
                    measure(candidates, scores)
                )

            averages = pd.DataFrame(trials).mean()

            records.append({
                "dataset": name,
                "method": "random",
                "budget": budget,
                **averages.to_dict(),
            })

    return pd.DataFrame(records)


def main():

    memory = ResearchMemory(
        "results/real_research_memory.json"
    )

    entries = memory.get_entries()

    df = evaluate(entries)

    summary = df.groupby(
        ["budget", "method"]
    ).agg(
        datasets=("dataset", "count"),
        hit_rate=("hit", "mean"),
        coverage=("coverage", "mean"),
        mean_regret=("regret", "mean"),
        median_regret=("regret", "median"),
        avg_evaluated=("evaluated", "mean"),
    ).reset_index()

    summary["hit_rate"] *= 100
    summary["coverage"] *= 100

    df.to_csv(
        "results/baseline_evaluation.csv",
        index=False,
    )

    summary.to_csv(
        "results/baseline_summary.csv",
        index=False,
    )

    print("=" * 80)
    print("AUTOTIME: BUDGET-MATCHED BASELINE COMPARISON")
    print("=" * 80)

    print(summary.round(4).to_string(index=False))

    print("\nDatasets:", len(entries))
    print("Random trials per dataset/budget:", RANDOM_TRIALS)
    print("Total random trials:",
          len(entries) * len(BUDGETS) * RANDOM_TRIALS)

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
