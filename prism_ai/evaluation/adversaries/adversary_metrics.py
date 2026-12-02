"""

This module avoids heavy external dependencies and provides:

- vector validation
- cosine similarity
- AUROC
- numeric summaries
- ranking metrics
"""

from __future__ import annotations

from typing import Any

import numpy as np


def validate_vectors(vectors: np.ndarray, name: str = "vectors") -> np.ndarray:
    """Validate a 2D numeric NumPy matrix."""
    if not isinstance(vectors, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array, got {type(vectors)!r}")

    if vectors.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {vectors.shape}")

    if not np.issubdtype(vectors.dtype, np.number):
        raise TypeError(f"{name} must be numeric, got dtype {vectors.dtype}")

    if np.isnan(vectors).any():
        raise ValueError(f"{name} contains NaN values")

    if np.isinf(vectors).any():
        raise ValueError(f"{name} contains Inf values")

    return vectors


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix."""
    a = validate_vectors(a, name="a").astype(np.float64, copy=False)
    b = validate_vectors(b, name="b").astype(np.float64, copy=False)

    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)

    a_norm[a_norm == 0.0] = 1.0
    b_norm[b_norm == 0.0] = 1.0

    return (a / a_norm) @ (b / b_norm).T


def summarize_numeric(values: list[float]) -> dict[str, float | int | None]:
    """Summarize numeric values."""
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]

    if not clean:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
        }

    arr = np.asarray(clean, dtype=np.float64)

    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
    }


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """
    Average-rank implementation for AUROC.

    Ranks are 1-based.
    Tied values receive the average of their rank positions.
    """
    values = np.asarray(values, dtype=np.float64)

    order = np.argsort(values)
    sorted_values = values[order]

    ranks = np.empty(values.shape[0], dtype=np.float64)

    i = 0
    n = len(values)

    while i < n:
        j = i + 1

        while j < n and sorted_values[j] == sorted_values[i]:
            j += 1

        average_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = average_rank
        i = j

    return ranks


def binary_auroc(
    positive_scores: list[float],
    negative_scores: list[float],
) -> float | None:
    """
    Compute AUROC using rank statistics.

    Higher score is assumed to mean stronger evidence of the positive class.
    """
    if not positive_scores or not negative_scores:
        return None

    pos = np.asarray(positive_scores, dtype=np.float64)
    neg = np.asarray(negative_scores, dtype=np.float64)

    scores = np.concatenate([pos, neg])
    labels = np.concatenate(
        [
            np.ones(pos.shape[0], dtype=np.int32),
            np.zeros(neg.shape[0], dtype=np.int32),
        ]
    )

    ranks = rankdata_average(scores)

    pos_rank_sum = float(np.sum(ranks[labels == 1]))

    n_pos = float(pos.shape[0])
    n_neg = float(neg.shape[0])

    u_statistic = pos_rank_sum - (n_pos * (n_pos + 1.0) / 2.0)

    return float(u_statistic / (n_pos * n_neg))


def distinguishing_advantage_from_auroc(auroc: float | None) -> float | None:
    """
    Convert AUROC to a simple distinguishing-advantage proxy.

    AUROC = 0.5 means random-like.
    AUROC = 1.0 means perfect distinction.
    """
    if auroc is None:
        return None

    return float(abs(auroc - 0.5) * 2.0)


def topk_rate(ranks: list[int], k: int) -> float | None:
    """Compute success@k from 1-based ranks."""
    if not ranks:
        return None

    return float(sum(1 for rank in ranks if rank <= k) / len(ranks))


def mean_reciprocal_rank(ranks: list[int]) -> float | None:
    """Compute mean reciprocal rank from 1-based ranks."""
    if not ranks:
        return None

    return float(np.mean([1.0 / rank for rank in ranks]))


__all__ = [
    "validate_vectors",
    "cosine_similarity_matrix",
    "summarize_numeric",
    "rankdata_average",
    "binary_auroc",
    "distinguishing_advantage_from_auroc",
    "topk_rate",
    "mean_reciprocal_rank",
]