"""Clustering metrics: accuracy under the optimal label permutation, and NMI."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """ACC via the Hungarian algorithm on the contingency matrix."""
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    y_pred = np.asarray(y_pred).astype(np.int64).ravel()
    assert y_true.size == y_pred.size
    n = max(y_pred.max(), y_true.max()) + 1
    counts = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        counts[p, t] += 1
    row, col = linear_sum_assignment(-counts)
    return counts[row, col].sum() / y_true.size


def evaluate(y_true, y_pred) -> dict:
    return {
        "ACC": 100.0 * clustering_accuracy(y_true, y_pred),
        "NMI": 100.0 * normalized_mutual_info_score(y_true, y_pred),
        "ARI": 100.0 * adjusted_rand_score(y_true, y_pred),
    }
