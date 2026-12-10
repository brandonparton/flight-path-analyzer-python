"""Exploratory partitions of comparable flight summaries in standardized feature space."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

# Pairwise algorithms and silhouette have quadratic costs. Report which flights were sampled.
PAIRWISE_LIMIT = 1000


def _sample(n, limit):
    if n <= limit:
        return np.arange(n)
    return np.sort(np.random.default_rng(27).choice(n, limit, replace=False))


def _evaluate(x, labels, settings):
    retained = np.flatnonzero(labels >= 0)
    clusters, counts = np.unique(labels[retained], return_counts=True)
    score = None
    if len(clusters) >= 2 and np.all(counts >= 2):
        selected = retained[_sample(len(retained), PAIRWISE_LIMIT)]
        # Preserve at least two examples per cluster when sampling for silhouette.
        selected = np.unique(
            np.concatenate([selected] + [np.flatnonzero(labels == c)[:2] for c in clusters])
        )
        score = float(silhouette_score(x[selected], labels[selected]))
    return {
        "parameters": settings,
        "clusters": len(clusters),
        "evaluated_flights": len(x),
        "noise_flights": len(x) - len(retained),
        "silhouette": score,
    }


def evaluate_partitions(x):
    """Return assignments aligned with x; None means unsampled or no supported partition."""
    results = {}
    sampled = _sample(len(x), PAIRWISE_LIMIT)
    for name in ("kmeans", "ward", "dbscan"):
        indices = np.arange(len(x)) if name == "kmeans" else sampled
        data = x[indices]
        distinct = len(np.unique(data, axis=0))
        candidates = []
        if name == "dbscan":
            min_samples = min(5, max(2, len(data) // 10))
            radii = NearestNeighbors(n_neighbors=min_samples).fit(data).kneighbors(data)[0][:, -1]
            for eps in np.unique(np.maximum(np.quantile(radii, [0.5, 0.75, 0.9]), 1e-9)):
                assigned = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(data)
                candidates.append(({"eps": float(eps), "min_samples": min_samples}, assigned))
        else:
            for k in range(2, min(5, distinct, len(data) // 2) + 1):
                estimator = (
                    KMeans(n_clusters=k, random_state=27, n_init=10)
                    if name == "kmeans"
                    else AgglomerativeClustering(n_clusters=k, linkage="ward")
                )
                candidates.append(({"n_clusters": k}, estimator.fit_predict(data)))
        trials = [
            (_evaluate(data, assigned, settings), assigned) for settings, assigned in candidates
        ]
        supported = [(trial, labels) for trial, labels in trials if trial["silhouette"] is not None]
        labels_out: list[int | None] = [None] * len(x)
        # Within DBSCAN, charge an additive noise fraction penalty to selective partitions.
        if supported:
            best, labels = max(
                supported,
                key=lambda item: item[0]["silhouette"] - item[0]["noise_flights"] / len(data),
            )
            for idx, label in zip(indices, labels):
                labels_out[int(idx)] = int(label)
        else:
            best = None
        results[name] = {
            "selected": best,
            "trials": [trial for trial, _ in trials],
            "assignments": labels_out,
        }
    return results
