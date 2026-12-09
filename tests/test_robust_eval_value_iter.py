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
from stormvogel.parametric.region import RectangularRegion, to_interval_mdp

from robust_regret.array_mdp import IntervalMDP
from robust_regret.benchmarks import get_appendix_b_model
from robust_regret.planning.solvers import robust_eval_value_iter

GAMMA = 0.5


def v0_formula(p: float) -> float:
    return (8 * p + 4) / (7 * p + 8)


def w0_formula(p: float) -> float:
    return (-4 * p - 8) / (3 * p + 4)


def _robust_value(policy_action_at_s0: str, region: RectangularRegion) -> float:
    parametric_mdp = get_appendix_b_model().model
    imdp_model = to_interval_mdp(parametric_mdp.model, region)
    interval_mdp = IntervalMDP.from_stormvogel(imdp_model)
    s0 = interval_mdp.state_by_label["s0"]
    s1 = interval_mdp.state_by_label["s1"]
    s2 = interval_mdp.state_by_label["s2"]

    policy = np.zeros(interval_mdp.num_states, dtype=int)
    policy[s0] = interval_mdp.action_by_label[(s0, policy_action_at_s0)]
    policy[s1] = interval_mdp.action_by_label[(s1, "a")]
    policy[s2] = interval_mdp.action_by_label[(s2, "a")]

    return robust_eval_value_iter(interval_mdp, policy, GAMMA, tol=1e-12)


@pytest.mark.parametrize(
    "bounds,formula",
    [
        ((0.0, 1.0), v0_formula),
        ((0.2, 0.8), v0_formula),
        ((0.0, 1.0), w0_formula),
        ((0.3, 0.6), w0_formula),
    ],
)
def test_robust_eval_matches_dense_grid_minimum(bounds, formula) -> None:
    action = "b" if formula is v0_formula else "a"
    region = RectangularRegion({"p": bounds})
    robust_value = _robust_value(action, region)

    grid = np.linspace(bounds[0], bounds[1], 20001)
    grid_min = min(formula(p) for p in grid)

    assert robust_value == pytest.approx(grid_min, abs=1e-4)


def test_robust_regret_difference_at_p_star() -> None:
    p_star = (-4 + 12 * math.sqrt(2)) / 17
    difference = v0_formula(p_star) - w0_formula(p_star)
    assert difference == pytest.approx(11 - 6 * math.sqrt(2), abs=1e-8)


def test_interval_bounds_match_vertex_evaluation() -> None:
    parametric_mdp = get_appendix_b_model().model
    region = RectangularRegion({"p": (0.2, 0.7)})
    imdp_model = to_interval_mdp(parametric_mdp.model, region)
    interval_mdp = IntervalMDP.from_stormvogel(imdp_model)
    s1 = interval_mdp.state_by_label["s1"]
    a_idx = interval_mdp.action_by_label[(s1, "a")]

    vertex_rows = []
    for vertex in region.vertices():
        array_mdp = parametric_mdp.instantiate(vertex)
        vertex_s1 = array_mdp.state_by_label["s1"]
        vertex_a_idx = array_mdp.action_by_label[(vertex_s1, "a")]
        vertex_rows.append(array_mdp.transition_prob[vertex_s1, vertex_a_idx])
    vertex_rows = np.stack(vertex_rows)

    assert interval_mdp.lo[s1, a_idx] == pytest.approx(vertex_rows.min(axis=0))
    assert interval_mdp.hi[s1, a_idx] == pytest.approx(vertex_rows.max(axis=0))


def _random_interval_row(rng: np.random.Generator, num_succ: int) -> tuple[np.ndarray, np.ndarray]:
    lo = rng.uniform(0.0, 1.0 / num_succ, size=num_succ)
    hi = lo + rng.uniform(0.0, 1.0 - lo.max(), size=num_succ)
    hi = np.minimum(hi, 1.0)
    return lo, hi


def _brute_force_min(lo: np.ndarray, hi: np.ndarray, values: np.ndarray) -> float:
    n = len(lo)
    best = math.inf
    for free_idx in range(n):
        others = [i for i in range(n) if i != free_idx]
        for bits in range(2 ** len(others)):
            q = np.zeros(n)
            for bit_pos, i in enumerate(others):
                q[i] = hi[i] if (bits >> bit_pos) & 1 else lo[i]
            q[free_idx] = 1.0 - q[others].sum()
            if lo[free_idx] - 1e-9 <= q[free_idx] <= hi[free_idx] + 1e-9:
                best = min(best, float(np.dot(q, values)))
    return best


@pytest.mark.parametrize("seed", range(20))
def test_inner_min_matches_brute_force_over_vertices(seed: int) -> None:
    from robust_regret.planning.solvers import _inner_min

    rng = np.random.default_rng(seed)
    num_succ = 4
    lo, hi = _random_interval_row(rng, num_succ)
    if not (lo.sum() <= 1.0 <= hi.sum()):
        pytest.skip("randomly generated infeasible polytope")

    values = rng.uniform(-5, 5, size=num_succ)

    greedy = _inner_min(lo, hi, values)
    brute_force = _brute_force_min(lo, hi, values)

    assert greedy == pytest.approx(brute_force, abs=1e-6)
