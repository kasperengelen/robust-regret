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

from robust_regret.array_mdp import IntervalMDP
from robust_regret.benchmarks import get_interval_benchmark
from robust_regret.planning.solvers import (
    robust_eval_suilen_interval,
    robust_eval_value_iter,
    robust_value_iter,
)


def _imdp() -> IntervalMDP:
    return get_interval_benchmark("risk-recovery").interval_mdp


def _indices(imdp: IntervalMDP):
    s0 = imdp.state_by_label["s0"]
    s1 = imdp.state_by_label["s1"]
    s2 = imdp.state_by_label["s2"]
    s3 = imdp.state_by_label["s3"]
    a = {
        (s0, "safe"): imdp.action_by_label[(s0, "safe")],
        (s0, "risky"): imdp.action_by_label[(s0, "risky")],
        (s1, "stay"): imdp.action_by_label[(s1, "stay")],
        (s1, "exit"): imdp.action_by_label[(s1, "exit")],
        (s2, "repair"): imdp.action_by_label[(s2, "repair")],
        (s2, "abandon"): imdp.action_by_label[(s2, "abandon")],
        (s3, "absorb"): imdp.action_by_label[(s3, "absorb")],
    }
    return s0, s1, s2, s3, a


def _policy(imdp: IntervalMDP, s0, s1, s2, s3, a, c0, c1, c2) -> np.ndarray:
    policy = np.zeros(imdp.num_states, dtype=int)
    policy[s0] = a[(s0, c0)]
    policy[s1] = a[(s1, c1)]
    policy[s2] = a[(s2, c2)]
    policy[s3] = a[(s3, "absorb")]
    return policy


def _worst_case_alloc(lo_row: np.ndarray, hi_row: np.ndarray, order: np.ndarray) -> np.ndarray:
    alloc = lo_row.copy()
    remaining = 1.0 - alloc.sum()
    for i in np.argsort(order):
        take = min(hi_row[i] - lo_row[i], remaining)
        alloc[i] += take
        remaining -= take
        if remaining <= 1e-15:
            break
    return alloc


def _closed_form(imdp: IntervalMDP, gamma: float):
    s0, s1, s2, s3, a = _indices(imdp)

    order = np.zeros(imdp.num_states)
    order[s0], order[s1], order[s2], order[s3] = 3.0, 2.0, 1.0, 0.0

    def alloc(state, action):
        idx = a[(state, action)]
        return _worst_case_alloc(imdp.lo[state, idx], imdp.hi[state, idx], order)

    v3 = imdp.reward[s3, a[(s3, "absorb")]] / (1 - gamma)

    stay = alloc(s1, "stay")
    q1_stay = (imdp.reward[s1, a[(s1, "stay")]] + gamma * stay[s3] * v3) / (1 - gamma * stay[s1])
    q1_exit = imdp.reward[s1, a[(s1, "exit")]] + gamma * (alloc(s1, "exit") @ _v3_vec(imdp, s3, v3))
    v1 = max(q1_stay, q1_exit)

    rep = alloc(s2, "repair")
    q2_repair = (
        imdp.reward[s2, a[(s2, "repair")]] + gamma * (rep[s1] * v1 + rep[s3] * v3)
    ) / (1 - gamma * rep[s2])
    q2_abandon = imdp.reward[s2, a[(s2, "abandon")]] + gamma * (
        alloc(s2, "abandon") @ _v3_vec(imdp, s3, v3)
    )
    v2 = max(q2_repair, q2_abandon)

    vvec = np.zeros(imdp.num_states)
    vvec[s1], vvec[s2], vvec[s3] = v1, v2, v3

    q0_safe = imdp.reward[s0, a[(s0, "safe")]] + gamma * (alloc(s0, "safe") @ vvec)
    q0_risky = imdp.reward[s0, a[(s0, "risky")]] + gamma * (alloc(s0, "risky") @ vvec)
    v0 = max(q0_safe, q0_risky)

    values = np.zeros(imdp.num_states)
    values[s0], values[s1], values[s2], values[s3] = v0, v1, v2, v3
    policy = (
        "safe" if q0_safe >= q0_risky else "risky",
        "stay" if q1_stay >= q1_exit else "exit",
        "repair" if q2_repair >= q2_abandon else "abandon",
    )
    q = {"q0_safe": q0_safe, "q0_risky": q0_risky, "q1_stay": q1_stay, "q1_exit": q1_exit,
         "q2_repair": q2_repair, "q2_abandon": q2_abandon}
    return values, policy, q


def _v3_vec(imdp: IntervalMDP, s3: int, v3: float) -> np.ndarray:
    vec = np.zeros(imdp.num_states)
    vec[s3] = v3
    return vec


def _closed_form_policy(imdp: IntervalMDP, gamma: float, c0: str, c1: str, c2: str) -> float:
    s0, s1, s2, s3, a = _indices(imdp)
    order = np.zeros(imdp.num_states)
    order[s0], order[s1], order[s2], order[s3] = 3.0, 2.0, 1.0, 0.0

    def alloc(state, action):
        idx = a[(state, action)]
        return _worst_case_alloc(imdp.lo[state, idx], imdp.hi[state, idx], order)

    v3 = imdp.reward[s3, a[(s3, "absorb")]] / (1 - gamma)

    if c1 == "stay":
        stay = alloc(s1, "stay")
        v1 = (imdp.reward[s1, a[(s1, "stay")]] + gamma * stay[s3] * v3) / (1 - gamma * stay[s1])
    else:
        v1 = imdp.reward[s1, a[(s1, "exit")]] + gamma * v3

    if c2 == "repair":
        rep = alloc(s2, "repair")
        v2 = (imdp.reward[s2, a[(s2, "repair")]] + gamma * (rep[s1] * v1 + rep[s3] * v3)) / (
            1 - gamma * rep[s2]
        )
    else:
        v2 = imdp.reward[s2, a[(s2, "abandon")]] + gamma * v3

    vvec = np.zeros(imdp.num_states)
    vvec[s1], vvec[s2], vvec[s3] = v1, v2, v3
    return imdp.reward[s0, a[(s0, c0)]] + gamma * (alloc(s0, c0) @ vvec)


def _bisect(f, lo: float, hi: float, tol: float = 1e-12) -> float:
    flo = f(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fmid = f(mid)
        if abs(fmid) < tol or (hi - lo) < tol:
            return mid
        if (flo > 0) != (fmid > 0):
            hi = mid
        else:
            lo, flo = mid, fmid
    return 0.5 * (lo + hi)


_LABEL_AT = {"s0": ("safe", "risky"), "s1": ("stay", "exit"), "s2": ("repair", "abandon")}


def _vi_policy_labels(imdp: IntervalMDP, gamma: float) -> tuple[str, str, str]:
    s0, s1, s2, s3, a = _indices(imdp)
    vi_policy, _ = robust_value_iter(imdp, gamma, tol=1e-13)
    out = []
    for state, name in [(s0, "s0"), (s1, "s1"), (s2, "s2")]:
        first, second = _LABEL_AT[name]
        out.append(first if vi_policy[state] == a[(state, first)] else second)
    return tuple(out)


def test_interval_rows_are_feasible() -> None:
    imdp = _imdp()
    real_action = imdp.reward > -np.inf
    lo_sums = imdp.lo.sum(axis=2)[real_action]
    hi_sums = imdp.hi.sum(axis=2)[real_action]
    assert np.all(lo_sums <= 1.0 + 1e-9)
    assert np.all(hi_sums >= 1.0 - 1e-9)


def test_s3_is_absorbing_point_mass() -> None:
    imdp = _imdp()
    s0, s1, s2, s3, a = _indices(imdp)
    absorb = a[(s3, "absorb")]
    assert imdp.lo[s3, absorb, s3] == pytest.approx(1.0)
    assert imdp.hi[s3, absorb, s3] == pytest.approx(1.0)


_GAMMAS = [0.2, 0.5, 0.65, 0.75, 0.85, 0.95]


@pytest.mark.parametrize("gamma", _GAMMAS)
def test_robust_value_iteration_matches_closed_form(gamma: float) -> None:
    imdp = _imdp()
    expected_values, expected_policy, _ = _closed_form(imdp, gamma)

    vi_policy, vi_values = robust_value_iter(imdp, gamma, tol=1e-13)
    assert vi_values == pytest.approx(expected_values, abs=1e-9)
    assert _vi_policy_labels(imdp, gamma) == expected_policy


@pytest.mark.parametrize("gamma", _GAMMAS)
def test_optimal_value_ordering_holds(gamma: float) -> None:
    imdp = _imdp()
    s0, s1, s2, s3, _ = _indices(imdp)
    _, vi_values = robust_value_iter(imdp, gamma, tol=1e-13)
    assert vi_values[s1] > vi_values[s2] > vi_values[s3]


def _brute_force_min(lo: np.ndarray, hi: np.ndarray, values: np.ndarray) -> float:
    n = len(lo)
    best = np.inf
    for free in range(n):
        others = [i for i in range(n) if i != free]
        for bits in range(2 ** len(others)):
            q = np.zeros(n)
            for pos, i in enumerate(others):
                q[i] = hi[i] if (bits >> pos) & 1 else lo[i]
            q[free] = 1.0 - q[others].sum()
            if lo[free] - 1e-9 <= q[free] <= hi[free] + 1e-9:
                best = min(best, float(q @ values))
    return best


def test_worst_case_allocation_is_the_true_polytope_minimum() -> None:
    imdp = _imdp()
    s0, s1, s2, s3, a = _indices(imdp)
    gamma = 0.9
    _, vi_values = robust_value_iter(imdp, gamma, tol=1e-13)

    for state, action in [(s0, "safe"), (s0, "risky"), (s1, "stay"), (s2, "repair")]:
        idx = a[(state, action)]
        lo, hi = imdp.lo[state, idx], imdp.hi[state, idx]
        greedy = _worst_case_alloc(lo, hi, vi_values)

        assert greedy.sum() == pytest.approx(1.0)
        assert np.all(greedy >= lo - 1e-12)
        assert np.all(greedy <= hi + 1e-12)
        assert greedy @ vi_values == pytest.approx(_brute_force_min(lo, hi, vi_values), abs=1e-9)


def test_action_switch_points_ordered_and_vi_flips_across_them() -> None:
    imdp = _imdp()

    switch_s0 = _bisect(lambda g: _closed_form(imdp, g)[2]["q0_safe"]
                        - _closed_form(imdp, g)[2]["q0_risky"], 0.4, 0.8)
    switch_s1 = _bisect(lambda g: _closed_form(imdp, g)[2]["q1_stay"]
                        - _closed_form(imdp, g)[2]["q1_exit"], 0.7, 0.95)

    assert switch_s0 < switch_s1

    assert _vi_policy_labels(imdp, switch_s0 - 0.02)[0] == "risky"
    assert _vi_policy_labels(imdp, switch_s0 + 0.02)[0] == "safe"
    assert _vi_policy_labels(imdp, switch_s1 - 0.02)[1] == "exit"
    assert _vi_policy_labels(imdp, switch_s1 + 0.02)[1] == "stay"


@pytest.mark.parametrize("gamma", _GAMMAS)
def test_repair_dominates_abandon(gamma: float) -> None:
    imdp = _imdp()
    _, _, q = _closed_form(imdp, gamma)
    assert q["q2_repair"] > q["q2_abandon"]


_POLICIES = list(itertools.product(["safe", "risky"], ["stay", "exit"], ["repair", "abandon"]))


@pytest.mark.parametrize("gamma", [0.3, 0.7, 0.9])
@pytest.mark.parametrize("choices", _POLICIES)
def test_robust_policy_eval_matches_closed_form(gamma: float, choices) -> None:
    imdp = _imdp()
    s0, s1, s2, s3, a = _indices(imdp)
    policy = _policy(imdp, s0, s1, s2, s3, a, *choices)

    expected = _closed_form_policy(imdp, gamma, *choices)
    rvi = robust_eval_value_iter(imdp, policy, gamma, tol=1e-13)
    suilen = robust_eval_suilen_interval(imdp, policy, gamma)

    assert rvi == pytest.approx(expected, abs=1e-8)
    assert suilen == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("gamma", [0.3, 0.7, 0.9])
@pytest.mark.parametrize("choices", _POLICIES)
def test_rvi_and_suilen_agree(gamma: float, choices) -> None:
    imdp = _imdp()
    s0, s1, s2, s3, a = _indices(imdp)
    policy = _policy(imdp, s0, s1, s2, s3, a, *choices)

    rvi = robust_eval_value_iter(imdp, policy, gamma, tol=1e-13)
    suilen = robust_eval_suilen_interval(imdp, policy, gamma)
    assert rvi == pytest.approx(suilen, abs=1e-6)


@pytest.mark.parametrize("gamma", _GAMMAS)
def test_vi_optimal_policy_evaluates_to_vi_value(gamma: float) -> None:
    imdp = _imdp()
    vi_policy, vi_values = robust_value_iter(imdp, gamma, tol=1e-13)

    rvi = robust_eval_value_iter(imdp, vi_policy, gamma, tol=1e-13)
    suilen = robust_eval_suilen_interval(imdp, vi_policy, gamma)
    assert rvi == pytest.approx(vi_values[imdp.initial_state], abs=1e-8)
    assert suilen == pytest.approx(vi_values[imdp.initial_state], abs=1e-6)
