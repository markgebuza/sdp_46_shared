
"""Unit tests for the retrieval component."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from retrieval.profiler import profile_series
from retrieval.similarity import (
    euclidean_distance,
    cosine_similarity,
)
from retrieval.retriever import retrieve_top_k
from retrieval.memory import ResearchMemory


class TestRetrieval(unittest.TestCase):

    def test_profiler(self):
        profile = profile_series([1, 2, 3, 4, 5])

        self.assertEqual(profile["length"], 5)
        self.assertGreater(profile["trend"], 0)
        self.assertEqual(profile["missing_rate"], 0)

    def test_missing_values(self):
        profile = profile_series([1, np.nan, 3, 4])

        self.assertAlmostEqual(
            profile["missing_rate"], 0.25
        )

    def test_euclidean(self):
        self.assertAlmostEqual(
            euclidean_distance([1, 2], [1, 2]),
            0.0,
        )

    def test_cosine(self):
        self.assertAlmostEqual(
            cosine_similarity([1, 2], [2, 4]),
            1.0,
        )

    def test_top_k(self):
        query = profile_series([1, 2, 3, 4, 5])

        memory = [
            {
                "dataset": "similar",
                "profile": query.copy(),
                "best_pipeline": {"model": "chronos"},
            },
            {
                "dataset": "different",
                "profile": profile_series(
                    [5, 4, 3, 2, 1]
                ),
                "best_pipeline": None,
            },
        ]

        results = retrieve_top_k(query, memory, k=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["dataset"], "similar"
        )
        self.assertEqual(
            results[0]["best_pipeline"]["model"],
            "chronos",
        )

    def test_exclude_query(self):
        profile = profile_series([1, 2, 3])

        memory = [{
            "dataset": "query",
            "profile": profile,
            "best_pipeline": None,
        }]

        results = retrieve_top_k(
            profile, memory, query_name="query"
        )

        self.assertEqual(results, [])

    def test_research_memory(self):

        with tempfile.TemporaryDirectory() as folder:

            path = Path(folder) / "memory.json"
            memory = ResearchMemory(path)

            profile = profile_series([1, 2, 3, 4])

            memory.add_dataset("energy", profile)

            memory.add_experiment(
                "energy",
                {"model": "chronos"},
                {"mase": 0.9},
            )

            memory.add_experiment(
                "energy",
                {"model": "timesfm"},
                {"mase": 0.7},
            )

            memory.save()

            loaded = ResearchMemory(path)

            entry = loaded.get_entries()[0]

            self.assertEqual(
                entry["best_pipeline"]["model"],
                "timesfm",
            )

            self.assertEqual(
                len(entry["experiments"]), 2
            )

            results = retrieve_top_k(
                profile, loaded.get_entries(), k=1
            )

            self.assertEqual(
                results[0]["best_pipeline"]["model"],
                "timesfm",
            )


if __name__ == "__main__":
    unittest.main()
