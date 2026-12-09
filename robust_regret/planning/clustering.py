"""
MIT License

Copyright (c) 2026 Kasper Engelen, Sebastian Junges, Marnix Suilen, Guillermo A.
Pérez.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the “Software”), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
from dataclasses import dataclass

import numpy as np

from robust_regret.array_mdp import Policy


@dataclass
class ClusteringMetrics:
    inertia: float
    silhouette: float
    calinski_harabasz: float
    davies_bouldin: float
    min_cluster_size: int
    max_cluster_size: int


def _compute_clustering_metrics(
    performance_matrix: np.ndarray,
    labels: np.ndarray,
    inertia: float,
    num_policies_k: int,
) -> ClusteringMetrics:
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

    cluster_sizes = np.bincount(labels, minlength=num_policies_k)
    num_distinct_labels = int(np.count_nonzero(cluster_sizes))
    num_rows = performance_matrix.shape[0]

    if 2 <= num_distinct_labels <= num_rows - 1:
        silhouette = float(silhouette_score(performance_matrix, labels))
        davies_bouldin = float(davies_bouldin_score(performance_matrix, labels))

        deviations = performance_matrix - performance_matrix.mean(axis=0)
        total_dispersion = float(np.sum(deviations**2))
        if inertia <= max(total_dispersion, 1.0) * 1e-9:
            calinski_harabasz = float("nan")
        else:
            calinski_harabasz = float(calinski_harabasz_score(performance_matrix, labels))
    else:
        silhouette = float("nan")
        calinski_harabasz = float("nan")
        davies_bouldin = float("nan")

    return ClusteringMetrics(
        inertia=float(inertia),
        silhouette=silhouette,
        calinski_harabasz=calinski_harabasz,
        davies_bouldin=davies_bouldin,
        min_cluster_size=int(cluster_sizes.min()),
        max_cluster_size=int(cluster_sizes.max()),
    )


def cluster_k_policies(
    performance_matrix: np.ndarray,
    policies: list[Policy],
    num_clusters: int,
    clustering_seed: int,
) -> tuple[np.ndarray, list[Policy], ClusteringMetrics]:
    num_rows = performance_matrix.shape[0]
    if num_rows < num_clusters:
        no_fit_metrics = ClusteringMetrics(
            inertia=float("nan"),
            silhouette=float("nan"),
            calinski_harabasz=float("nan"),
            davies_bouldin=float("nan"),
            min_cluster_size=0,
            max_cluster_size=0,
        )
        return performance_matrix, list(policies), no_fit_metrics

    from sklearn.cluster import KMeans

    kmeans = KMeans(n_clusters=num_clusters, random_state=clustering_seed, n_init="auto")
    labels = kmeans.fit_predict(performance_matrix)
    centers = kmeans.cluster_centers_
    metrics = _compute_clustering_metrics(performance_matrix, labels, kmeans.inertia_, num_clusters)

    selected_rows: list[int] = []
    for cluster_idx in range(num_clusters):
        member_indices = np.flatnonzero(labels == cluster_idx)
        if member_indices.size == 0:
            continue
        distances = np.linalg.norm(
            performance_matrix[member_indices] - centers[cluster_idx], axis=1
        )
        selected_rows.append(int(member_indices[np.argmin(distances)]))

    selected_policies = [policies[i] for i in selected_rows]
    return performance_matrix[selected_rows], selected_policies, metrics
