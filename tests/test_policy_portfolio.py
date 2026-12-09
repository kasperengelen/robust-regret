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
import math

import numpy as np
import pytest

from robust_regret.benchmarks import get_single_coin
from robust_regret.planning.candidates import (
    evaluate_candidate_policies_subset,
    get_candidate_policies,
)
from robust_regret.planning.clustering import cluster_k_policies
from robust_regret.planning.policy_filter import filter_policies_antichain
from robust_regret.planning.policy_portfolio_synthesis import (
    EvaluatedCandidatePolicies,
    PortfolioStats,
)

GAMMA = 0.9
TOL = 1e-10


def test_filter_removes_exact_duplicate_rows() -> None:
    perf_matrix = np.array(
        [
            [1.0, 2.0],
            [1.0, 2.0],
            [5.0, 0.5],
        ]
    )
    policies = [np.array([0]), np.array([1]), np.array([2])]

    filtered_matrix, filtered_policies = filter_policies_antichain(
        perf_matrix, policies, higher_is_better=True
    )

    assert filtered_matrix.shape[0] == 2
    unique_rows = {tuple(row) for row in filtered_matrix}
    assert unique_rows == {(1.0, 2.0), (5.0, 0.5)}
    assert len(filtered_policies) == 2


def test_filter_treats_near_duplicate_rows_within_tolerance_as_duplicates() -> None:
    perf_matrix = np.array(
        [
            [1.0, 3.0],
            [1.0 + 5e-10, 3.0 - 5e-10],
            [5.0, 0.5],
        ]
    )
    policies = [np.array([0]), np.array([1]), np.array([2])]

    filtered_matrix, filtered_policies = filter_policies_antichain(
        perf_matrix, policies, higher_is_better=True
    )

    assert filtered_matrix.shape[0] == 2
    assert len(filtered_policies) == 2


def test_filter_does_not_merge_rows_outside_tolerance() -> None:
    perf_matrix = np.array(
        [
            [1.0, 3.0],
            [1.001, 2.999],
        ]
    )
    policies = [np.array([0]), np.array([1])]

    filtered_matrix, filtered_policies = filter_policies_antichain(
        perf_matrix, policies, higher_is_better=True
    )

    assert filtered_matrix.shape[0] == 2
    assert len(filtered_policies) == 2


def test_dominance_truth_table_value_mode() -> None:
    perf_matrix = np.array(
        [
            [3.0, 3.0],
            [2.0, 2.0],
            [1.0, 4.0],
        ]
    )
    policies = [np.array([0]), np.array([1]), np.array([2])]

    _filtered_matrix, filtered_policies = filter_policies_antichain(
        perf_matrix, policies, higher_is_better=True
    )

    kept_ids = {p.item() for p in filtered_policies}
    assert kept_ids == {0, 2}


def test_dominance_truth_table_regret_mode() -> None:
    perf_matrix = np.array(
        [
            [3.0, 3.0],
            [2.0, 2.0],
            [1.0, 4.0],
        ]
    )
    policies = [np.array([0]), np.array([1]), np.array([2])]

    _filtered_matrix, filtered_policies = filter_policies_antichain(
        perf_matrix, policies, higher_is_better=False
    )

    kept_ids = {p.item() for p in filtered_policies}
    assert kept_ids == {1, 2}


def test_cluster_determinism_under_fixed_seed() -> None:
    rng = np.random.default_rng(0)
    matrix = rng.uniform(size=(8, 3))
    policies = [np.array([i]) for i in range(8)]

    matrix1, policies1, metrics1 = cluster_k_policies(
        matrix, policies, num_clusters=3, clustering_seed=42
    )
    matrix2, policies2, metrics2 = cluster_k_policies(
        matrix, policies, num_clusters=3, clustering_seed=42
    )

    assert np.array_equal(matrix1, matrix2)
    assert [p.item() for p in policies1] == [p.item() for p in policies2]
    assert metrics1.inertia == pytest.approx(metrics2.inertia)
    assert metrics1.min_cluster_size == metrics2.min_cluster_size
    assert metrics1.max_cluster_size == metrics2.max_cluster_size
    assert metrics1.min_cluster_size >= 0
    assert metrics1.min_cluster_size + metrics1.max_cluster_size <= 8


def test_cluster_fewer_rows_than_k_returns_all() -> None:
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    policies = [np.array([0]), np.array([1])]

    selected_matrix, selected_policies, metrics = cluster_k_policies(
        matrix, policies, num_clusters=5, clustering_seed=0
    )

    assert selected_matrix.shape[0] == 2
    assert len(selected_policies) == 2
    assert np.array_equal(selected_matrix, matrix)
    assert math.isnan(metrics.silhouette)
    assert metrics.min_cluster_size == 0
    assert metrics.max_cluster_size == 0


def test_cluster_duplicate_rows_gives_finite_calinski_harabasz() -> None:
    rng = np.random.default_rng(0)
    unique_rows = rng.uniform(size=(8, 3))
    duplicated = unique_rows[rng.integers(0, 8, size=200)]
    policies = [np.array([i]) for i in range(200)]

    _, _, metrics = cluster_k_policies(
        duplicated, policies, num_clusters=10, clustering_seed=0
    )

    assert math.isnan(metrics.calinski_harabasz)


def test_single_coin_k2_portfolio_is_gamble_and_fair() -> None:
    bench = get_single_coin()
    model, domain = bench.model, bench.domain

    constructed = get_candidate_policies(
        model,
        domain,
        num_bins=4,
        discount=GAMMA,
        vi_tol=TOL,
    )
    candidates = EvaluatedCandidatePolicies(
        cells=constructed.cells,
        policies=constructed.candidate_policies,
        performance_matrix=evaluate_candidate_policies_subset(
            model,
            constructed.candidate_policies,
            constructed.cells,
            list(range(len(constructed.cells))),
            constructed.cell_opt_policy_vals,
            use_regret=False,
            discount=GAMMA,
            tol=TOL,
        ),
        opt_policy_vals=constructed.cell_opt_policy_vals,
    )
    _, portfolio, metrics = cluster_k_policies(
        candidates.performance_matrix, candidates.policies, num_clusters=2, clustering_seed=0
    )
    stats = PortfolioStats(
        num_cells=len(candidates.cells),
        num_candidates=len(candidates.policies),
        inertia=metrics.inertia,
        silhouette=metrics.silhouette,
        calinski_harabasz=metrics.calinski_harabasz,
        davies_bouldin=metrics.davies_bouldin,
        min_cluster_size=metrics.min_cluster_size,
        max_cluster_size=metrics.max_cluster_size,
    )

    assert stats.num_candidates == 4
    assert len(portfolio) == 2

    mdp = model.instantiate({"p": 0.5})
    c1 = mdp.state_by_label["c1"]
    action_labels = set()
    for policy in portfolio:
        label = next(
            lbl for (state, lbl), idx in mdp.action_by_label.items()
            if state == c1 and idx == policy[c1]
        )
        action_labels.add(label)

    assert action_labels == {"gamble", "fair"}


def test_single_coin_k2_portfolio_is_gamble_and_fair_without_antichain() -> None:
    bench = get_single_coin()
    model, domain = bench.model, bench.domain

    constructed = get_candidate_policies(
        model,
        domain,
        num_bins=4,
        discount=GAMMA,
        vi_tol=TOL,
    )
    candidates = EvaluatedCandidatePolicies(
        cells=constructed.cells,
        policies=constructed.candidate_policies,
        performance_matrix=evaluate_candidate_policies_subset(
            model,
            constructed.candidate_policies,
            constructed.cells,
            list(range(len(constructed.cells))),
            constructed.cell_opt_policy_vals,
            use_regret=False,
            discount=GAMMA,
            tol=TOL,
        ),
        opt_policy_vals=constructed.cell_opt_policy_vals,
    )
    _, portfolio, metrics = cluster_k_policies(
        candidates.performance_matrix, candidates.policies, num_clusters=2, clustering_seed=0
    )
    stats = PortfolioStats(
        num_cells=len(candidates.cells),
        num_candidates=len(candidates.policies),
        inertia=metrics.inertia,
        silhouette=metrics.silhouette,
        calinski_harabasz=metrics.calinski_harabasz,
        davies_bouldin=metrics.davies_bouldin,
        min_cluster_size=metrics.min_cluster_size,
        max_cluster_size=metrics.max_cluster_size,
    )

    assert stats.num_candidates == 4
    assert len(portfolio) == 2

    mdp = model.instantiate({"p": 0.5})
    c1 = mdp.state_by_label["c1"]
    action_labels = set()
    for policy in portfolio:
        label = next(
            lbl for (state, lbl), idx in mdp.action_by_label.items()
            if state == c1 and idx == policy[c1]
        )
        action_labels.add(label)

    assert action_labels == {"gamble", "fair"}
