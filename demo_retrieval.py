
"""End-to-end demonstration of dataset retrieval."""

import json
import tempfile
from pathlib import Path

import numpy as np

from retrieval.profiler import profile_series
from retrieval.retriever import retrieve_top_k
from retrieval.memory import ResearchMemory


def main():

    rng = np.random.default_rng(42)
    t = np.arange(200)

    datasets = {
        "energy": 100 + 20 * np.sin(2 * np.pi * t / 24),
        "solar": 50 + 15 * np.sin(2 * np.pi * t / 24),
        "traffic": 80 + 10 * np.sin(2 * np.pi * t / 24),
        "sales": 20 + 0.5 * t,
        "weather": rng.normal(15, 5, len(t)),
    }

    # Example configurations, not real benchmark results
    configs = [
        {
            "model": "chronos2",
            "preprocessing": "none",
            "context_window": 256,
            "postprocessing": "none",
        },
        {
            "model": "chronos2",
            "preprocessing": "difference",
            "context_window": 256,
            "postprocessing": "none",
        },
        {
            "model": "timesfm",
            "preprocessing": "none",
            "context_window": 256,
            "postprocessing": "none",
        },
    ]

    # Mock scores for testing the recommendation logic
    mock_scores = {
        "energy": [0.90, 0.71, 0.85],
        "solar": [0.78, 0.89, 0.65],
        "traffic": [0.62, 0.80, 0.74],
        "sales": [0.91, 0.59, 0.87],
        "weather": [0.75, 0.82, 0.71],
    }

    with tempfile.TemporaryDirectory() as folder:

        path = Path(folder) / "demo_memory.json"
        memory = ResearchMemory(path)

        # Build research memory
        for name, series in datasets.items():

            profile = profile_series(series, season=24)

            memory.add_dataset(name, profile)

            for config, score in zip(
                configs, mock_scores[name]
            ):
                memory.add_experiment(
                    name,
                    config,
                    {"mase": score},
                )

        memory.save()

        # Reload saved research memory
        memory = ResearchMemory(path)

        # Generate an unseen dataset
        query = (
            90
            + 18 * np.sin(2 * np.pi * t / 24)
            + rng.normal(0, 1, len(t))
        )

        query_profile = profile_series(query, season=24)

        print("=" * 60)
        print("AUTOTIME: TOP-K RETRIEVAL DEMO")
        print("Synthetic data and mock experiment scores")
        print("=" * 60)

        for method in ["euclidean", "cosine"]:

            results = retrieve_top_k(
                query_profile,
                memory.get_entries(),
                k=3,
                method=method,
            )

            print(f"\nSimilarity method: {method}")

            for rank, result in enumerate(results, 1):

                print(f"\nRank {rank}: {result['dataset']}")
                print(f"Score: {result['score']:.4f}")
                print("Recommended pipeline:")
                print(json.dumps(
                    result["best_pipeline"], indent=2
                ))

        print("\nDemo completed successfully.")


if __name__ == "__main__":
    main()
