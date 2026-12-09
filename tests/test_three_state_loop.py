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
import itertools

import numpy as np
import pytest

from robust_regret.array_mdp import ArrayMDP
from robust_regret.benchmarks import get_three_state_loop_benchmark
from robust_regret.planning.solvers import classic_policy_eval, classic_value_iter


def _array_mdp() -> ArrayMDP:
    return get_three_state_loop_benchmark().model.instantiate({})


def _indices(array_mdp: ArrayMDP):
    s0 = array_mdp.state_by_label["s0"]
    s1 = array_mdp.state_by_label["s1"]
    s2 = array_mdp.state_by_label["s2"]
    sT = array_mdp.state_by_label["sT"]
    a = {
        (s0, "L"): array_mdp.action_by_label[(s0, "L")],
        (s0, "R"): array_mdp.action_by_label[(s0, "R")],
        (s1, "L"): array_mdp.action_by_label[(s1, "L")],
        (s1, "R"): array_mdp.action_by_label[(s1, "R")],
        (s2, "L"): array_mdp.action_by_label[(s2, "L")],
        (s2, "R"): array_mdp.action_by_label[(s2, "R")],
        (sT, "terminal"): array_mdp.action_by_label[(sT, "terminal")],
    }
    return s0, s1, s2, sT, a


def _policy(
    array_mdp: ArrayMDP, s0: int, s1: int, s2: int, sT: int, a: dict, c0: str, c1: str, c2: str
) -> np.ndarray:
    policy = np.zeros(array_mdp.num_states, dtype=int)
    policy[s0] = a[(s0, c0)]
    policy[s1] = a[(s1, c1)]
    policy[s2] = a[(s2, c2)]
    policy[sT] = a[(sT, "terminal")]
    return policy


def test_transition_probabilities_sum_to_one() -> None:
    array_mdp = _array_mdp()
    real_action = array_mdp.reward > -np.inf
    row_sums = array_mdp.transition_prob.sum(axis=2)
    assert row_sums[real_action] == pytest.approx(np.ones(real_action.sum()))


def test_terminal_state_has_zero_value_under_every_policy() -> None:
    bench = get_three_state_loop_benchmark()
    array_mdp = _array_mdp()
    s0, s1, s2, sT, a = _indices(array_mdp)
    for choices in itertools.product(["L", "R"], repeat=3):
        policy = _policy(array_mdp, s0, s1, s2, sT, a, *choices)
        V = classic_policy_eval(array_mdp, policy, discount=bench.discount)
        assert V[sT] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("gamma", [0.5, 0.9, 0.99])
def test_policy_LLL_matches_closed_form(gamma: float) -> None:
    array_mdp = _array_mdp()
    s0, s1, s2, sT, a = _indices(array_mdp)

    r0L = array_mdp.reward[s0, a[(s0, "L")]]
    r1L = array_mdp.reward[s1, a[(s1, "L")]]
    r2L = array_mdp.reward[s2, a[(s2, "L")]]
    p1L_1 = array_mdp.transition_prob[s1, a[(s1, "L")], s1]
    p2L_2 = array_mdp.transition_prob[s2, a[(s2, "L")], s2]
    p0L_1 = array_mdp.transition_prob[s0, a[(s0, "L")], s1]
    p0L_2 = array_mdp.transition_prob[s0, a[(s0, "L")], s2]

    y = r1L / (1 - p1L_1 * gamma)
    z = r2L / (1 - p2L_2 * gamma)
    x = r0L + gamma * (p0L_1 * y + p0L_2 * z)

    policy = _policy(array_mdp, s0, s1, s2, sT, a, "L", "L", "L")
    V = classic_policy_eval(array_mdp, policy, discount=gamma)
    assert V[s0] == pytest.approx(x)
    assert V[s1] == pytest.approx(y)
    assert V[s2] == pytest.approx(z)


@pytest.mark.parametrize("gamma", [0.5, 0.9, 0.99])
def test_policy_LLR_matches_closed_form(gamma: float) -> None:
    array_mdp = _array_mdp()
    s0, s1, s2, sT, a = _indices(array_mdp)

    r0L = array_mdp.reward[s0, a[(s0, "L")]]
    r1L = array_mdp.reward[s1, a[(s1, "L")]]
    r2R = array_mdp.reward[s2, a[(s2, "R")]]
    p1L_1 = array_mdp.transition_prob[s1, a[(s1, "L")], s1]
    p0L_1 = array_mdp.transition_prob[s0, a[(s0, "L")], s1]
    p0L_2 = array_mdp.transition_prob[s0, a[(s0, "L")], s2]
    p2R_0 = array_mdp.transition_prob[s2, a[(s2, "R")], s0]

    y = r1L / (1 - p1L_1 * gamma)
    x = (r0L + gamma * p0L_1 * y + gamma * p0L_2 * r2R) / (1 - gamma**2 * p0L_2 * p2R_0)
    z = r2R + gamma * p2R_0 * x

    policy = _policy(array_mdp, s0, s1, s2, sT, a, "L", "L", "R")
    V = classic_policy_eval(array_mdp, policy, discount=gamma)
    assert V[s0] == pytest.approx(x)
    assert V[s1] == pytest.approx(y)
    assert V[s2] == pytest.approx(z)


@pytest.mark.parametrize("gamma", [0.5, 0.9, 0.99])
def test_policy_RLR_matches_closed_form(gamma: float) -> None:
    array_mdp = _array_mdp()
    s0, s1, s2, sT, a = _indices(array_mdp)

    r0R = array_mdp.reward[s0, a[(s0, "R")]]
    r1L = array_mdp.reward[s1, a[(s1, "L")]]
    r2R = array_mdp.reward[s2, a[(s2, "R")]]
    p1L_1 = array_mdp.transition_prob[s1, a[(s1, "L")], s1]
    p0R_1 = array_mdp.transition_prob[s0, a[(s0, "R")], s1]
    p0R_2 = array_mdp.transition_prob[s0, a[(s0, "R")], s2]
    p2R_0 = array_mdp.transition_prob[s2, a[(s2, "R")], s0]

    y = r1L / (1 - p1L_1 * gamma)
    x = (r0R + gamma * p0R_1 * y + gamma * p0R_2 * r2R) / (1 - gamma**2 * p0R_2 * p2R_0)
    z = r2R + gamma * p2R_0 * x

    policy = _policy(array_mdp, s0, s1, s2, sT, a, "R", "L", "R")
    V = classic_policy_eval(array_mdp, policy, discount=gamma)
    assert V[s0] == pytest.approx(x)
    assert V[s1] == pytest.approx(y)
    assert V[s2] == pytest.approx(z)


@pytest.mark.parametrize("gamma", [0.5, 0.9, 0.99])
def test_policy_RRR_matches_closed_form(gamma: float) -> None:
    array_mdp = _array_mdp()
    s0, s1, s2, sT, a = _indices(array_mdp)

    r0R = array_mdp.reward[s0, a[(s0, "R")]]
    r1R = array_mdp.reward[s1, a[(s1, "R")]]
    r2R = array_mdp.reward[s2, a[(s2, "R")]]
    p0R_1 = array_mdp.transition_prob[s0, a[(s0, "R")], s1]
    p0R_2 = array_mdp.transition_prob[s0, a[(s0, "R")], s2]
    p1R_0 = array_mdp.transition_prob[s1, a[(s1, "R")], s0]
    p2R_0 = array_mdp.transition_prob[s2, a[(s2, "R")], s0]

    x = (r0R + gamma * p0R_1 * r1R + gamma * p0R_2 * r2R) / (
        1 - gamma**2 * (p0R_1 * p1R_0 + p0R_2 * p2R_0)
    )
    y = r1R + gamma * p1R_0 * x
    z = r2R + gamma * p2R_0 * x

    policy = _policy(array_mdp, s0, s1, s2, sT, a, "R", "R", "R")
    V = classic_policy_eval(array_mdp, policy, discount=gamma)
    assert V[s0] == pytest.approx(x)
    assert V[s1] == pytest.approx(y)
    assert V[s2] == pytest.approx(z)


def test_value_iteration_matches_best_of_all_enumerated_policies() -> None:
    bench = get_three_state_loop_benchmark()
    array_mdp = _array_mdp()
    s0, s1, s2, sT, a = _indices(array_mdp)

    policy_values = [
        classic_policy_eval(
            array_mdp, _policy(array_mdp, s0, s1, s2, sT, a, *choices), discount=bench.discount
        )
        for choices in itertools.product(["L", "R"], repeat=3)
    ]
    brute_force_best = np.max(np.stack(policy_values), axis=0)

    vi_policy, vi_values = classic_value_iter(array_mdp, discount=bench.discount, tol=1e-12)
    assert vi_values == pytest.approx(brute_force_best, abs=1e-9)

    vi_policy_values = classic_policy_eval(array_mdp, vi_policy, discount=bench.discount)
    assert vi_policy_values == pytest.approx(brute_force_best, abs=1e-9)


def test_value_iteration_selects_L_at_s1_despite_R_routing_back_to_s0() -> None:
    bench = get_three_state_loop_benchmark()
    array_mdp = _array_mdp()
    s0, s1, s2, sT, a = _indices(array_mdp)

    vi_policy, _ = classic_value_iter(array_mdp, discount=bench.discount, tol=1e-12)
    assert vi_policy[s1] == a[(s1, "L")]


def test_value_iteration_optimal_policy_is_RLR() -> None:
    bench = get_three_state_loop_benchmark()
    array_mdp = _array_mdp()
    s0, s1, s2, sT, a = _indices(array_mdp)

    vi_policy, _ = classic_value_iter(array_mdp, discount=bench.discount, tol=1e-12)

    def label_at(state: int) -> str:
        return "L" if vi_policy[state] == a[(state, "L")] else "R"

    assert (label_at(s0), label_at(s1), label_at(s2)) == ("R", "L", "R")
