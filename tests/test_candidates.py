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
import numpy as np
import pytest

from robust_regret.benchmarks import get_single_coin, get_two_state_chain
from robust_regret.domain import midpoint
from robust_regret.planning.candidates import (
    evaluate_candidate_policies_subset,
    get_candidate_policies,
)
from robust_regret.planning.solvers import classic_policy_eval

GAMMA = 0.9
TOL = 1e-10


def test_matrix_shape_is_n_by_n() -> None:
    bench = get_two_state_chain()
    model, domain = bench.model, bench.domain
    num_bins = 4
    raw_candidates = get_candidate_policies(model, domain, num_bins, GAMMA, TOL)
    cells, policies, opt_policy_vals = (
        raw_candidates.cells,
        raw_candidates.candidate_policies,
        raw_candidates.cell_opt_policy_vals,
    )

    num_cells = num_bins ** 1

    assert len(cells) == num_cells
    assert len(policies) == num_cells
    assert opt_policy_vals.shape == (num_cells,)

    performance_matrix = evaluate_candidate_policies_subset(
        model,
        policies,
        cells,
        list(range(len(cells))),
        opt_policy_vals,
        use_regret=False,
        discount=GAMMA,
        tol=TOL,
    )
    assert performance_matrix.shape == (num_cells, num_cells)


def test_regret_equals_opt_minus_value() -> None:
    bench = get_two_state_chain()
    model, domain = bench.model, bench.domain
    raw_candidates = get_candidate_policies(
        model, domain, num_bins=4, discount=GAMMA, vi_tol=TOL
    )
    cells, policies, opt_policy_vals = (
        raw_candidates.cells,
        raw_candidates.candidate_policies,
        raw_candidates.cell_opt_policy_vals,
    )

    value_matrix = evaluate_candidate_policies_subset(
        model,
        policies,
        cells,
        list(range(len(cells))),
        opt_policy_vals,
        use_regret=False,
        discount=GAMMA,
        tol=TOL,
    )
    regret_matrix = evaluate_candidate_policies_subset(
        model,
        policies,
        cells,
        list(range(len(cells))),
        opt_policy_vals,
        use_regret=True,
        discount=GAMMA,
        tol=TOL,
    )

    expected_regret = opt_policy_vals[np.newaxis, :] - value_matrix
    assert np.allclose(regret_matrix, expected_regret)


def test_single_coin_policies_split_at_half() -> None:
    bench = get_single_coin()
    model, domain = bench.model, bench.domain
    raw_candidates = get_candidate_policies(
        model, domain, num_bins=2, discount=GAMMA, vi_tol=TOL
    )
    cells, policies = raw_candidates.cells, raw_candidates.candidate_policies

    for cell, policy in zip(cells, policies, strict=True):
        lo, hi = cell.bounds["p"]
        assert (lo + hi) / 2 != 0.5
        mdp = model.instantiate(midpoint(cell))
        c1 = mdp.state_by_label["c1"]
        expected_label = "gamble" if (lo + hi) / 2 >= 0.5 else "fair"
        assert policy[c1] == mdp.action_by_label[(c1, expected_label)]


def test_use_regret_flag_selects_regret_vs_value_semantics() -> None:
    bench = get_single_coin()
    model, domain = bench.model, bench.domain
    raw_candidates = get_candidate_policies(
        model, domain, num_bins=2, discount=GAMMA, vi_tol=TOL
    )
    cells, policies, opt_policy_vals = (
        raw_candidates.cells,
        raw_candidates.candidate_policies,
        raw_candidates.cell_opt_policy_vals,
    )

    value_matrix = evaluate_candidate_policies_subset(
        model, policies, cells, list(range(len(cells))), opt_policy_vals,
        use_regret=False, discount=GAMMA, tol=TOL,
    )
    regret_matrix = evaluate_candidate_policies_subset(
        model, policies, cells, list(range(len(cells))), opt_policy_vals,
        use_regret=True, discount=GAMMA, tol=TOL,
    )

    assert not np.allclose(value_matrix, regret_matrix)
    slack = 2 * TOL / (1 - GAMMA)
    assert regret_matrix.min() >= -slack


def test_candidate_policies_attain_optimal_value() -> None:
    bench = get_two_state_chain()
    model, domain = bench.model, bench.domain
    raw_candidates = get_candidate_policies(
        model, domain, num_bins=4, discount=GAMMA, vi_tol=TOL
    )
    cells, policies, opt_policy_vals = (
        raw_candidates.cells,
        raw_candidates.candidate_policies,
        raw_candidates.cell_opt_policy_vals,
    )
    for cell, policy, opt in zip(cells, policies, opt_policy_vals, strict=True):
        mdp = model.instantiate(midpoint(cell))
        value = classic_policy_eval(mdp, policy, GAMMA)[mdp.initial_state]
        assert value == pytest.approx(opt)
