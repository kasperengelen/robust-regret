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
from unittest.mock import patch

import numpy as np
import pytest
from stormvogel.parametric.region import RectangularRegion, to_interval_mdp

from robust_regret.array_mdp import IntervalMDP
from robust_regret.benchmarks import (
    get_appendix_b_model,
    get_benchmark,
    is_big_benchmark,
    list_benchmarks,
)
from robust_regret.domain import midpoint
from robust_regret.planning import sparse_solvers
from robust_regret.planning.candidates import (
    evaluate_candidate_policies_subset,
    get_candidate_policies,
)
from robust_regret.planning.policy_portfolio_synthesis import PolicyPortfolio
from robust_regret.planning.solvers import _inner_min_batch
from robust_regret.planning.solvers import classic_policy_eval as dense_classic_policy_eval
from robust_regret.planning.solvers import classic_value_iter as dense_classic_value_iter
from robust_regret.planning.solvers import robust_eval_value_iter as dense_robust_eval_value_iter
from robust_regret.planning.sparse_solvers import (
    _inner_min_batch_sparse,
    classic_policy_eval_sparse,
    classic_value_iter_sparse,
    robust_eval_value_iter_sparse,
)
from robust_regret.portfolio_evaluation.regret_sampling import sample_empirical_regret
from robust_regret.sparse_array_mdp import SparseIntervalMDP

VI_TOL = 1e-10

_BIG_UAV_SIZES: frozenset[str] = frozenset({"uav-large", "uav-huge"})


def _benchmark_names(exclude: frozenset[str] = frozenset()) -> list:
    return [
        pytest.param(n, marks=pytest.mark.big) if is_big_benchmark(n) else n
        for n in list_benchmarks()
        if n not in exclude
    ]


@pytest.mark.parametrize("name", _benchmark_names(exclude=_BIG_UAV_SIZES))
def test_sparse_array_mdp_matches_dense_representation(name: str) -> None:
    benchmark = get_benchmark(name)
    valuation = midpoint(benchmark.domain)
    dense = benchmark.model.instantiate(valuation)
    sparse = benchmark.model.instantiate_sparse(valuation)

    max_actions = dense.reward.shape[1]
    dense_flat = dense.transition_prob.reshape(dense.num_states * max_actions, dense.num_states)

    assert sparse.num_states == dense.num_states
    assert sparse.initial_state == dense.initial_state
    assert sparse.max_actions == max_actions
    assert np.allclose(sparse.transition_prob.toarray(), dense_flat)
    assert np.array_equal(sparse.reward, dense.reward)
    assert sparse.state_by_label == dense.state_by_label
    assert sparse.action_by_label == dense.action_by_label


@pytest.mark.parametrize(
    "name",
    _benchmark_names(exclude=_BIG_UAV_SIZES | {"asymmetric-reward"}),
)
def test_sparse_interval_mdp_matches_dense_representation(name: str) -> None:
    benchmark = get_benchmark(name)
    if not benchmark.domain.bounds:
        pytest.skip("benchmark has no parameters to build a nontrivial interval region from")

    imdp_model = to_interval_mdp(benchmark.model.model, benchmark.domain)
    dense = IntervalMDP.from_stormvogel(imdp_model)
    sparse = SparseIntervalMDP.from_stormvogel(imdp_model)

    max_actions = dense.reward.shape[1]
    dense_lo_flat = dense.lo.reshape(dense.num_states * max_actions, dense.num_states)
    dense_hi_flat = dense.hi.reshape(dense.num_states * max_actions, dense.num_states)

    assert sparse.num_states == dense.num_states
    assert sparse.initial_state == dense.initial_state
    assert np.allclose(sparse.lo.toarray(), dense_lo_flat)
    assert np.allclose(sparse.hi.toarray(), dense_hi_flat)
    assert np.array_equal(sparse.reward, dense.reward)
    assert sparse.state_by_label == dense.state_by_label
    assert sparse.action_by_label == dense.action_by_label


def test_sparse_array_mdp_equality() -> None:
    benchmark = get_benchmark("appendix-b")
    valuation = midpoint(benchmark.domain)
    a = benchmark.model.instantiate_sparse(valuation)
    b = benchmark.model.instantiate_sparse(valuation)
    assert a == b
    assert a is not b


@pytest.mark.parametrize("name", _benchmark_names(exclude=_BIG_UAV_SIZES))
def test_sparse_classic_value_iter_matches_dense(name: str) -> None:
    benchmark = get_benchmark(name)
    valuation = midpoint(benchmark.domain)
    dense_mdp = benchmark.model.instantiate(valuation)
    sparse_mdp = benchmark.model.instantiate_sparse(valuation)

    dense_policy, dense_values = dense_classic_value_iter(dense_mdp, benchmark.discount, VI_TOL)
    sparse_policy, sparse_values = classic_value_iter_sparse(
        sparse_mdp, benchmark.discount, VI_TOL
    )

    assert np.array_equal(dense_policy, sparse_policy)
    assert sparse_values == pytest.approx(dense_values, abs=1e-6)
    assert sparse_mdp.initial_state == dense_mdp.initial_state


@pytest.mark.parametrize("name", _benchmark_names(exclude=_BIG_UAV_SIZES))
def test_sparse_classic_policy_eval_matches_dense(name: str) -> None:
    benchmark = get_benchmark(name)
    valuation = midpoint(benchmark.domain)
    dense_mdp = benchmark.model.instantiate(valuation)
    sparse_mdp = benchmark.model.instantiate_sparse(valuation)

    policy, _ = dense_classic_value_iter(dense_mdp, benchmark.discount, VI_TOL)

    dense_values = dense_classic_policy_eval(dense_mdp, policy, benchmark.discount)
    sparse_values = classic_policy_eval_sparse(sparse_mdp, policy, benchmark.discount)

    assert sparse_values == pytest.approx(dense_values, abs=1e-6)


def test_sparse_classic_policy_eval_vi_fallback_matches_dense() -> None:
    benchmark = get_appendix_b_model()
    valuation = midpoint(benchmark.domain)
    dense_mdp = benchmark.model.instantiate(valuation)
    sparse_mdp = benchmark.model.instantiate_sparse(valuation)
    policy, _ = dense_classic_value_iter(dense_mdp, discount=0.9, tol=VI_TOL)
    dense_values = dense_classic_policy_eval(dense_mdp, policy, discount=0.9)

    real_gmres = sparse_solvers.gmres

    def _always_nonconverged(*args: object, **kwargs: object) -> tuple[np.ndarray, int]:
        values, _info = real_gmres(*args, **kwargs)
        return values, 1

    with patch.object(sparse_solvers, "gmres", _always_nonconverged):
        fallback_values = classic_policy_eval_sparse(sparse_mdp, policy, discount=0.9)

    assert fallback_values == pytest.approx(dense_values, abs=1e-8)


GAMMA_APPENDIX_B = 0.5


def _v0_formula(p: float) -> float:
    return (8 * p + 4) / (7 * p + 8)


def _w0_formula(p: float) -> float:
    return (-4 * p - 8) / (3 * p + 4)


@pytest.mark.parametrize(
    "bounds,formula",
    [
        ((0.0, 1.0), _v0_formula),
        ((0.2, 0.8), _v0_formula),
        ((0.0, 1.0), _w0_formula),
        ((0.3, 0.6), _w0_formula),
    ],
)
def test_sparse_robust_eval_matches_dense_and_closed_form(bounds, formula) -> None:
    action = "b" if formula is _v0_formula else "a"
    region = RectangularRegion({"p": bounds})
    parametric_mdp = get_appendix_b_model().model
    imdp_model = to_interval_mdp(parametric_mdp.model, region)

    dense_imdp = IntervalMDP.from_stormvogel(imdp_model)
    sparse_imdp = SparseIntervalMDP.from_stormvogel(imdp_model)

    s0 = dense_imdp.state_by_label["s0"]
    s1 = dense_imdp.state_by_label["s1"]
    s2 = dense_imdp.state_by_label["s2"]
    policy = np.zeros(dense_imdp.num_states, dtype=int)
    policy[s0] = dense_imdp.action_by_label[(s0, action)]
    policy[s1] = dense_imdp.action_by_label[(s1, "a")]
    policy[s2] = dense_imdp.action_by_label[(s2, "a")]

    dense_value = dense_robust_eval_value_iter(dense_imdp, policy, GAMMA_APPENDIX_B, tol=1e-12)
    sparse_value = robust_eval_value_iter_sparse(sparse_imdp, policy, GAMMA_APPENDIX_B, tol=1e-12)

    grid = np.linspace(bounds[0], bounds[1], 20001)
    grid_min = min(formula(p) for p in grid)

    assert sparse_value == pytest.approx(dense_value, abs=1e-8)
    assert sparse_value == pytest.approx(grid_min, abs=1e-4)


def test_sparse_robust_eval_matches_dense_on_uav_small() -> None:
    benchmark = get_benchmark("uav-small")
    from robust_regret.domain import split_grid

    cell = split_grid(benchmark.domain, num_bins=2)[0]
    dense_mdp = benchmark.model.instantiate(midpoint(cell))
    policy, _ = dense_classic_value_iter(dense_mdp, benchmark.discount, VI_TOL)

    dense_imdp = benchmark.model.instantiate_interval(cell)
    sparse_imdp = benchmark.model.instantiate_sparse_interval(cell)

    dense_value = dense_robust_eval_value_iter(dense_imdp, policy, benchmark.discount, tol=1e-10)
    sparse_value = robust_eval_value_iter_sparse(
        sparse_imdp, policy, benchmark.discount, tol=1e-10
    )
    assert sparse_value == pytest.approx(dense_value, abs=1e-6)


@pytest.mark.parametrize("seed", range(20))
def test_inner_min_batch_sparse_matches_dense_single_row(seed: int) -> None:
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(seed)
    num_succ = 4
    lo = rng.uniform(0.0, 1.0 / num_succ, size=num_succ)
    hi = np.minimum(lo + rng.uniform(0.0, 1.0 - lo.max(), size=num_succ), 1.0)
    if not (lo.sum() <= 1.0 <= hi.sum()):
        pytest.skip("randomly generated infeasible polytope")
    values = rng.uniform(-5, 5, size=num_succ)

    dense_val = _inner_min_batch(lo[np.newaxis, :], hi[np.newaxis, :], values)[0]
    sparse_val = _inner_min_batch_sparse(
        csr_matrix(lo[np.newaxis, :]), csr_matrix(hi[np.newaxis, :]), values
    )[0]
    assert sparse_val == pytest.approx(dense_val, abs=1e-8)


def test_inner_min_batch_sparse_matches_dense_batched_ragged_rows() -> None:
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(0)
    num_states = 6
    values = rng.uniform(-5, 5, size=num_states)
    batch = 5
    lo_dense = np.zeros((batch, num_states))
    hi_dense = np.zeros((batch, num_states))
    for b in range(batch):
        succ = rng.choice(num_states, size=3, replace=False)
        lo_row = rng.uniform(0, 1 / 3, size=3)
        hi_row = np.minimum(lo_row + rng.uniform(0, 1 - lo_row.max(), size=3), 1.0)
        if not (lo_row.sum() <= 1.0 <= hi_row.sum()):
            hi_row = np.minimum(hi_row + 0.5, 1.0)
        lo_dense[b, succ] = lo_row
        hi_dense[b, succ] = hi_row

    dense_batch = _inner_min_batch(lo_dense, hi_dense, values)
    sparse_batch = _inner_min_batch_sparse(csr_matrix(lo_dense), csr_matrix(hi_dense), values)
    assert sparse_batch == pytest.approx(dense_batch, abs=1e-8)


def test_inner_min_batch_sparse_rejects_mismatched_sparsity_patterns() -> None:
    from scipy.sparse import csr_matrix

    lo = csr_matrix(np.array([[0.1, 0.0, 0.2]]))
    hi = csr_matrix(np.array([[0.0, 0.3, 0.4]]))
    with pytest.raises(AssertionError):
        _inner_min_batch_sparse(lo, hi, np.array([1.0, 2.0, 3.0]))


def test_sparse_candidate_construction_matches_dense_on_uav_small() -> None:
    benchmark = get_benchmark("uav-small")

    raw_d = get_candidate_policies(
        benchmark.model, benchmark.domain, num_bins=2, discount=benchmark.discount, vi_tol=VI_TOL
    )
    raw_s = get_candidate_policies(
        benchmark.model,
        benchmark.domain,
        num_bins=2,
        discount=benchmark.discount,
        vi_tol=VI_TOL,
        sparse=True,
    )
    cells_d, policies_d, opt_vals_d = (
        raw_d.cells,
        raw_d.candidate_policies,
        raw_d.cell_opt_policy_vals,
    )
    cells_s, policies_s, opt_vals_s = (
        raw_s.cells,
        raw_s.candidate_policies,
        raw_s.cell_opt_policy_vals,
    )

    assert cells_d == cells_s
    assert all(np.array_equal(p, q) for p, q in zip(policies_d, policies_s, strict=True))
    assert opt_vals_s == pytest.approx(opt_vals_d, abs=1e-6)

    perf_d = evaluate_candidate_policies_subset(
        benchmark.model,
        policies_d,
        cells_d,
        list(range(len(cells_d))),
        opt_vals_d,
        use_regret=True,
        discount=benchmark.discount,
        tol=VI_TOL,
    )
    perf_s = evaluate_candidate_policies_subset(
        benchmark.model,
        policies_d,
        cells_d,
        list(range(len(cells_d))),
        opt_vals_d,
        use_regret=True,
        discount=benchmark.discount,
        tol=VI_TOL,
        sparse=True,
    )
    assert perf_s == pytest.approx(perf_d, abs=1e-5)


def test_sparse_sample_empirical_regret_matches_dense() -> None:
    benchmark = get_appendix_b_model()
    valuation = midpoint(benchmark.domain)
    dense_mdp = benchmark.model.instantiate(valuation)
    policy, _ = dense_classic_value_iter(dense_mdp, discount=0.9, tol=VI_TOL)
    portfolio: PolicyPortfolio = [policy]

    dense_results = sample_empirical_regret(
        benchmark.model,
        benchmark.domain,
        portfolio,
        seeds=(0,),
        num_samples=5,
        discount=0.9,
        vi_tolerance=VI_TOL,
    )
    sparse_results = sample_empirical_regret(
        benchmark.model,
        benchmark.domain,
        portfolio,
        seeds=(0,),
        num_samples=5,
        discount=0.9,
        vi_tolerance=VI_TOL,
        sparse=True,
    )

    for dense_result, sparse_result in zip(dense_results, sparse_results, strict=True):
        assert sparse_result.optimal_value == pytest.approx(dense_result.optimal_value, abs=1e-8)
        assert sparse_result.portfolio_value == pytest.approx(
            dense_result.portfolio_value, abs=1e-8
        )
