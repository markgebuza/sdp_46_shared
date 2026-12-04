
"""Similarity measures for dataset retrieval."""

import numpy as np


FEATURE_KEYS = (
    "length",
    "trend",
    "seasonality",
    "missing_rate",
    "outlier_rate",
    "variability",
)


def feature_vector(profile):
    """Convert a dataset profile into a numeric vector."""
    return np.array(
        [profile[key] for key in FEATURE_KEYS],
        dtype=float,
    )


def standardize_features(reference, query):
    """Standardize using statistics from reference datasets."""
    reference = np.asarray(reference, dtype=float)
    query = np.asarray(query, dtype=float)

    mean = reference.mean(axis=0)
    std = reference.std(axis=0)

    std = np.where(std < 1e-8, 1.0, std)

    return (
        (reference - mean) / std,
        (query - mean) / std,
    )


def euclidean_distance(a, b):
    """Smaller distance means greater similarity."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    return float(np.linalg.norm(a - b))


def cosine_similarity(a, b):
    """Larger score means greater similarity."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator < 1e-8:
        return 0.0

    return float(np.dot(a, b) / denominator)
