
"""Top-k similar dataset retrieval."""

import numpy as np

from .similarity import (
    feature_vector,
    standardize_features,
    euclidean_distance,
    cosine_similarity,
)


def retrieve_top_k(
    query_profile,
    memory,
    k=3,
    method="euclidean",
    query_name=None,
):
    """Retrieve the k most similar historical datasets."""

    if k < 1:
        raise ValueError("k must be positive")

    if method not in ("euclidean", "cosine"):
        raise ValueError(f"Unknown method: {method}")

    # Exclude the query dataset itself
    candidates = [
        entry for entry in memory
        if entry["dataset"] != query_name
    ]

    if not candidates:
        return []

    # Convert profiles into feature vectors
    query = feature_vector(query_profile)

    reference = np.array([
        feature_vector(entry["profile"])
        for entry in candidates
    ])

    # Standardize using historical datasets
    reference, query = standardize_features(
        reference, query
    )

    results = []

    for entry, vector in zip(candidates, reference):

        if method == "euclidean":
            score = euclidean_distance(query, vector)
        else:
            score = cosine_similarity(query, vector)

        results.append({
            "dataset": entry["dataset"],
            "score": score,
            "best_pipeline": entry.get("best_pipeline"),
        })

    # Euclidean: smaller is better
    # Cosine: larger is better
    results.sort(
        key=lambda item: item["score"],
        reverse=(method == "cosine"),
    )

    return results[:k]
