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
from stormvogel.parametric.region import to_interval_mdp

from robust_regret.array_mdp import ArrayMDP, IntervalMDP
from robust_regret.benchmarks import get_data_center_climate_benchmark
from robust_regret.planning.solvers import robust_value_iter

pytestmark = pytest.mark.big


def _array_mdp() -> ArrayMDP:
    return get_data_center_climate_benchmark().model.instantiate({"p_c": 0.7, "p_e": 0.4})


def _spec_energy(action: str) -> float:
    return {
        "cool_high": -4.0,
        "cool_low": -2.0,
        "hold": -1.0,
        "heat": -2.0,
        "dehumidify": -3.0,
    }[action]


def _spec_temperature(t: int) -> float:
    if t <= 7:
        return 0.0
    if t in (8, 9):
        return -20.0
    return -50.0


def _spec_humidity(h: int) -> float:
    if h <= 3:
        return 0.0
    if h == 4:
        return -15.0
    return -40.0


def _spec_queue(q: int) -> float:
    return -10.0 if q == 4 else 0.0


def test_state_space_has_330_states() -> None:
    assert _array_mdp().num_states == 330


def test_initial_state_is_5_2_2() -> None:
    array_mdp = _array_mdp()
    assert array_mdp.initial_state == array_mdp.state_by_label["T5_H2_L2"]


def test_transition_probabilities_sum_to_one() -> None:
    array_mdp = _array_mdp()
    real_action = array_mdp.reward > -np.inf
    row_sums = array_mdp.transition_prob.sum(axis=2)
    assert row_sums[real_action] == pytest.approx(np.ones(real_action.sum()))


@pytest.mark.parametrize(
    ("t", "h", "q"),
    [(5, 2, 2), (0, 0, 0), (10, 5, 4), (7, 3, 4), (8, 4, 0), (9, 5, 3)],
)
def test_reward_matches_spec_formula(t: int, h: int, q: int) -> None:
    array_mdp = _array_mdp()
    state = array_mdp.state_by_label[f"T{t}_H{h}_L{q}"]
    base = _spec_temperature(t) + _spec_humidity(h) + _spec_queue(q)
    for action in ["cool_high", "cool_low", "hold", "heat", "dehumidify"]:
        a = array_mdp.action_by_label[(state, action)]
        assert array_mdp.reward[state, a] == pytest.approx(_spec_energy(action) + base)


def test_reward_bounds_match_the_extreme_rewards_of_the_spec_formula() -> None:
    spec_rewards = [
        _spec_energy(action) + _spec_temperature(t) + _spec_humidity(h) + _spec_queue(q)
        for action in ["cool_high", "cool_low", "hold", "heat", "dehumidify"]
        for t in range(11)
        for h in range(6)
        for q in range(5)
    ]
    bench = get_data_center_climate_benchmark()
    assert bench.r_max == pytest.approx(max(spec_rewards))
    assert bench.r_min == pytest.approx(min(spec_rewards))


def test_affine_transitions_convert_to_interval_mdp_without_error() -> None:
    bench = get_data_center_climate_benchmark()
    imdp = to_interval_mdp(bench.model.model, bench.domain)
    interval_mdp = IntervalMDP.from_stormvogel(imdp)
    assert interval_mdp.num_states == 330


def test_robust_value_iteration_converges_over_full_domain() -> None:
    bench = get_data_center_climate_benchmark()
    imdp = to_interval_mdp(bench.model.model, bench.domain)
    interval_mdp = IntervalMDP.from_stormvogel(imdp)
    policy, values = robust_value_iter(interval_mdp, discount=bench.discount, tol=1e-6)
    assert np.all(np.isfinite(values))
    assert np.all(values <= 1e-9)
