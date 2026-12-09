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
from collections.abc import Mapping

import numpy as np
import pytest
import stormvogel.model as stormvogel_model
from stormvogel.parametric.region import RectangularRegion

from robust_regret.array_mdp import ParametricArrayMDP
from robust_regret.benchmarks import Benchmark, get_single_coin
from robust_regret.experiments.results import PortfolioUCBEvalResult
from robust_regret.experiments.ucb_plot import _pickup_regret_mean_band
from robust_regret.planning.policy_portfolio_synthesis import PolicyPortfolio
from robust_regret.portfolio_evaluation.ucb_evaluation import (
    PickupCounters,
    ucb_portfolio_evaluation,
)

GAMMA = 0.9


def _single_coin_gamble_fair_counters(
    num_samples: int, seed: int = 3, sparse: bool = False, fixed_p: float | None = None
) -> PickupCounters:
    benchmark = get_single_coin()
    if fixed_p is not None:
        benchmark.sample_valuation = lambda rng: {"p": fixed_p}
    model = benchmark.model
    mdp = model.instantiate({"p": 0.9})
    c1 = mdp.state_by_label["c1"]
    policy_gamble = np.zeros(mdp.num_states, dtype=int)
    policy_gamble[c1] = mdp.action_by_label[(c1, "gamble")]
    policy_fair = np.zeros(mdp.num_states, dtype=int)
    policy_fair[c1] = mdp.action_by_label[(c1, "fair")]
    portfolio = _dummy_portfolio([policy_gamble, policy_fair])

    return ucb_portfolio_evaluation(
        benchmark=benchmark,
        portfolio=portfolio,
        seed=seed,
        num_samples=num_samples,
        horizon=2,
        discount=GAMMA,
        ucb_error=0.1,
        ucb_max_steps=50_000,
        sparse=sparse,
    )


def _counters_to_result(counters: PickupCounters) -> PortfolioUCBEvalResult:
    return PortfolioUCBEvalResult(
        k=counters.k,
        seed=counters.seed,
        ucb_num_samples=counters.num_samples,
        ucb_horizon=2,
        ucb_error=0.1,
        ucb_max_steps=50_000,
        total_deployed_correct=counters.total_deployed_correct,
        total_deployed_regret_vs_best_sum=counters.total_deployed_regret_vs_best_sum,
        total_deployed_regret_vs_best_sq_sum=counters.total_deployed_regret_vs_best_sq_sum,
        total_deployed_regret_vs_range_sum=counters.total_deployed_regret_vs_range_sum,
        total_deployed_regret_vs_range_sq_sum=counters.total_deployed_regret_vs_range_sq_sum,
        num_iterations_mean=counters.num_iterations_mean,
        num_iterations_max=counters.num_iterations_max,
        active=counters.active,
        pulled_correct=counters.pulled_correct,
        recommended_correct=counters.recommended_correct,
        deployed_at_active=counters.deployed_at_active,
        pulled_regret_vs_best_sum=counters.pulled_regret_vs_best_sum,
        recommended_regret_vs_best_sum=counters.recommended_regret_vs_best_sum,
        deployed_regret_vs_best_over_active_sum=counters.deployed_regret_vs_best_over_active_sum,
        pulled_regret_vs_best_sq_sum=counters.pulled_regret_vs_best_sq_sum,
        recommended_regret_vs_best_sq_sum=counters.recommended_regret_vs_best_sq_sum,
        deployed_regret_vs_best_sq_over_active_sum=(
            counters.deployed_regret_vs_best_sq_over_active_sum
        ),
        pulled_regret_vs_range_sum=counters.pulled_regret_vs_range_sum,
        recommended_regret_vs_range_sum=counters.recommended_regret_vs_range_sum,
        deployed_regret_vs_range_over_active_sum=(
            counters.deployed_regret_vs_range_over_active_sum
        ),
        pulled_regret_vs_range_sq_sum=counters.pulled_regret_vs_range_sq_sum,
        recommended_regret_vs_range_sq_sum=counters.recommended_regret_vs_range_sq_sum,
        deployed_regret_vs_range_sq_over_active_sum=(
            counters.deployed_regret_vs_range_sq_over_active_sum
        ),
    )


def _dummy_portfolio(policies: list[np.ndarray]) -> PolicyPortfolio:
    return policies


def test_pickup_counters_fold_pulled_and_recommended_correctness() -> None:
    benchmark = get_single_coin()
    model = benchmark.model
    mdp = model.instantiate({"p": 0.9})
    c1 = mdp.state_by_label["c1"]
    policy_gamble = np.zeros(mdp.num_states, dtype=int)
    policy_gamble[c1] = mdp.action_by_label[(c1, "gamble")]
    policy_fair = np.zeros(mdp.num_states, dtype=int)
    policy_fair[c1] = mdp.action_by_label[(c1, "fair")]
    portfolio = _dummy_portfolio([policy_gamble, policy_fair])

    horizon = 2
    counters = ucb_portfolio_evaluation(
        benchmark=benchmark,
        portfolio=portfolio,
        seed=3,
        num_samples=4,
        horizon=horizon,
        discount=GAMMA,
        ucb_error=0.1,
        ucb_max_steps=50_000,
    )

    assert counters.num_samples == 4
    length = counters.active.shape[0]
    assert counters.pulled_correct.shape == (length,)
    assert counters.recommended_correct.shape == (length,)
    assert counters.deployed_at_active.shape == (length,)
    assert length == counters.num_iterations_max

    assert int(counters.active[0]) == 4
    assert np.all(np.diff(counters.active) <= 0)
    assert np.all(counters.pulled_correct <= counters.active)
    assert np.all(counters.recommended_correct <= counters.active)
    assert np.all(counters.deployed_at_active <= counters.active)
    assert 0 <= counters.total_deployed_correct <= counters.num_samples

    frac = (
        counters.pulled_correct + counters.total_deployed_correct - counters.deployed_at_active
    ) / counters.num_samples
    assert np.all(frac >= 0.0)
    assert np.all(frac <= 1.0)


def test_pickup_counters_regret_matches_zero_one_correctness() -> None:
    counters = _single_coin_gamble_fair_counters(num_samples=1)

    pulled_is_best = counters.pulled_correct.astype(bool)
    assert np.all(counters.pulled_regret_vs_best_sum[pulled_is_best] == 0.0)
    assert np.all(counters.pulled_regret_vs_best_sum[~pulled_is_best] > 0.0)

    recommended_is_best = counters.recommended_correct.astype(bool)
    assert np.all(counters.recommended_regret_vs_best_sum[recommended_is_best] == 0.0)
    assert np.all(counters.recommended_regret_vs_best_sum[~recommended_is_best] > 0.0)

    if counters.total_deployed_correct == 1:
        assert counters.total_deployed_regret_vs_best_sum == 0.0
    else:
        assert counters.total_deployed_regret_vs_best_sum > 0.0


def test_pickup_counters_range_regret_matches_zero_one_correctness() -> None:
    counters = _single_coin_gamble_fair_counters(num_samples=1)

    pulled_is_best = counters.pulled_correct.astype(bool)
    assert np.all(counters.pulled_regret_vs_range_sum[pulled_is_best] == 0.0)
    assert np.all(counters.pulled_regret_vs_range_sum[~pulled_is_best] > 0.0)

    recommended_is_best = counters.recommended_correct.astype(bool)
    assert np.all(counters.recommended_regret_vs_range_sum[recommended_is_best] == 0.0)
    assert np.all(counters.recommended_regret_vs_range_sum[~recommended_is_best] > 0.0)

    if counters.total_deployed_correct == 1:
        assert counters.total_deployed_regret_vs_range_sum == 0.0
    else:
        assert counters.total_deployed_regret_vs_range_sum > 0.0


def test_pickup_counters_range_regret_is_zero_for_degenerate_equal_value_portfolio() -> None:
    benchmark = get_single_coin()
    model = benchmark.model
    mdp = model.instantiate({"p": 0.9})
    c1 = mdp.state_by_label["c1"]
    policy_gamble = np.zeros(mdp.num_states, dtype=int)
    policy_gamble[c1] = mdp.action_by_label[(c1, "gamble")]
    portfolio = _dummy_portfolio([policy_gamble, policy_gamble.copy()])

    counters = ucb_portfolio_evaluation(
        benchmark=benchmark,
        portfolio=portfolio,
        seed=3,
        num_samples=3,
        horizon=2,
        discount=GAMMA,
        ucb_error=0.1,
        ucb_max_steps=50_000,
    )

    assert np.all(counters.pulled_regret_vs_range_sum == 0.0)
    assert np.all(counters.recommended_regret_vs_range_sum == 0.0)
    assert np.all(counters.deployed_regret_vs_range_over_active_sum == 0.0)
    assert counters.total_deployed_regret_vs_range_sum == 0.0


def test_pickup_counters_sparse_matches_structural_invariants() -> None:
    counters = _single_coin_gamble_fair_counters(num_samples=4, sparse=True)

    assert counters.num_samples == 4
    length = counters.active.shape[0]
    assert counters.pulled_correct.shape == (length,)
    assert counters.recommended_correct.shape == (length,)
    assert counters.deployed_at_active.shape == (length,)
    assert length == counters.num_iterations_max

    assert int(counters.active[0]) == 4
    assert np.all(np.diff(counters.active) <= 0)
    assert np.all(counters.pulled_correct <= counters.active)
    assert np.all(counters.recommended_correct <= counters.active)
    assert np.all(counters.deployed_at_active <= counters.active)
    assert 0 <= counters.total_deployed_correct <= counters.num_samples

    frac = (
        counters.pulled_correct + counters.total_deployed_correct - counters.deployed_at_active
    ) / counters.num_samples
    assert np.all(frac >= 0.0)
    assert np.all(frac <= 1.0)


def test_pickup_counters_sparse_regret_is_bounded_in_unit_interval() -> None:
    counters = _single_coin_gamble_fair_counters(num_samples=6, sparse=True)
    active = counters.active

    mean_pulled = counters.pulled_regret_vs_best_sum / active
    mean_recommended = counters.recommended_regret_vs_best_sum / active
    mean_deployed_active = counters.deployed_regret_vs_best_over_active_sum / active
    mean_deployed_total = counters.total_deployed_regret_vs_best_sum / counters.num_samples

    for mean in (mean_pulled, mean_recommended, mean_deployed_active):
        assert np.all(mean >= 0.0)
        assert np.all(mean <= 1.0)
    assert 0.0 <= mean_deployed_total <= 1.0


def test_pickup_counters_regret_is_bounded_in_unit_interval() -> None:
    counters = _single_coin_gamble_fair_counters(num_samples=6)
    active = counters.active

    mean_pulled = counters.pulled_regret_vs_best_sum / active
    mean_recommended = counters.recommended_regret_vs_best_sum / active
    mean_deployed_active = counters.deployed_regret_vs_best_over_active_sum / active
    mean_deployed_total = counters.total_deployed_regret_vs_best_sum / counters.num_samples

    for mean in (mean_pulled, mean_recommended, mean_deployed_active):
        assert np.all(mean >= 0.0)
        assert np.all(mean <= 1.0)
    assert 0.0 <= mean_deployed_total <= 1.0


def test_regret_vs_best_is_divided_by_the_infinite_horizon_value_range() -> None:
    fair_regret = 0.036
    counters = _single_coin_gamble_fair_counters(num_samples=1, fixed_p=0.9)

    assert counters.pulled_regret_vs_best_sum[0] == pytest.approx(0.0)
    assert counters.pulled_regret_vs_best_sum[1] == pytest.approx(fair_regret)
    assert counters.pulled_regret_vs_best_sq_sum[1] == pytest.approx(fair_regret**2)
    for regret in (
        counters.pulled_regret_vs_best_sum,
        counters.recommended_regret_vs_best_sum,
        counters.deployed_regret_vs_best_over_active_sum,
    ):
        assert np.all(np.isclose(regret, 0.0) | np.isclose(regret, fair_regret))
    assert counters.total_deployed_regret_vs_best_sum in (
        pytest.approx(0.0),
        pytest.approx(fair_regret),
    )


def test_normalized_regret_definition_maps_worst_case_gap_to_one() -> None:
    v_max, v_min = 10.0, 0.0
    arm_value = np.array([v_max, v_min])
    best = int(np.argmax(arm_value))
    normalized = (arm_value[best] - arm_value) / (v_max - v_min)
    assert normalized[best] == 0.0
    assert normalized[1 - best] == 1.0


def test_normalized_range_regret_definition_maps_worst_arm_to_one() -> None:
    arm_value = np.array([1.9, -1.9])
    best = int(np.argmax(arm_value))
    value_range = float(arm_value[best] - arm_value.min())
    normalized = (arm_value[best] - arm_value) / value_range
    assert normalized[best] == 0.0
    assert normalized[1 - best] == 1.0


def test_pickup_regret_mean_band_pad_forward_matches_total_deployed_regret() -> None:
    counters = _single_coin_gamble_fair_counters(num_samples=4)
    result = _counters_to_result(counters)
    length = counters.active.shape[0]

    max_len = length + 5
    edges = np.array([0, length, max_len])
    mean, lower, upper = _pickup_regret_mean_band([result], "UCB", max_len, edges)

    expected_tail_mean = counters.total_deployed_regret_vs_best_sum / counters.num_samples
    assert mean[-1] == pytest.approx(expected_tail_mean)
    assert lower[-1] <= mean[-1] <= upper[-1]


_FIRST_TRANSITION = ("s0", "s1")
_SECOND_TRANSITION = ("s1", "s1")


def _hand_built_benchmark(rewards: Mapping[tuple[str, str], float], discount: float) -> Benchmark:
    model = stormvogel_model.new_mdp(create_initial_state=False)
    states = {name: model.new_state(labels=name) for name in ("s0", "s1")}
    states["s0"].add_label("init")
    action = model.action("a")
    model.set_choices(states["s0"], {action: [(1.0, states["s1"])]})
    model.set_choices(states["s1"], {action: [(1.0, states["s1"])]})
    reward_model = model.new_reward_model("reward")
    for (source, target), value in rewards.items():
        reward_model.set_transition_reward(states[source], action, states[target], value)
    return Benchmark(
        name="hand-built",
        model=ParametricArrayMDP.from_stormvogel(model),
        domain=RectangularRegion({}),
        discount=discount,
    )


def _forbid_sampling(benchmark: Benchmark, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(rng: np.random.Generator) -> dict[str, float]:
        raise AssertionError("A sample started before the input check raised ValueError.")

    monkeypatch.setattr(benchmark, "sample_valuation", fail)


def _evaluate_with_one_policy(benchmark: Benchmark, discount: float) -> PickupCounters:
    return ucb_portfolio_evaluation(
        benchmark=benchmark,
        portfolio=_dummy_portfolio([np.zeros(2, dtype=int)]),
        seed=3,
        num_samples=2,
        horizon=4,
        discount=discount,
        ucb_error=0.1,
        ucb_max_steps=50_000,
    )


def test_ucb_evaluation_rejects_a_discount_that_differs_from_the_benchmark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark = _hand_built_benchmark(
        rewards={_FIRST_TRANSITION: 1.5, _SECOND_TRANSITION: 0.5}, discount=0.35
    )
    _forbid_sampling(benchmark=benchmark, monkeypatch=monkeypatch)
    with pytest.raises(ValueError, match="discount"):
        _evaluate_with_one_policy(benchmark=benchmark, discount=0.65)


@pytest.mark.parametrize(
    "rewards",
    [
        pytest.param({}, id="no-reward-is-set"),
        pytest.param({_FIRST_TRANSITION: 1.5, _SECOND_TRANSITION: 1.5}, id="all-rewards-equal"),
    ],
)
def test_ucb_evaluation_rejects_an_empty_value_range_before_any_sample(
    rewards: Mapping[tuple[str, str], float], monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _hand_built_benchmark(rewards=rewards, discount=0.35)
    _forbid_sampling(benchmark=benchmark, monkeypatch=monkeypatch)
    with pytest.raises(ValueError):
        _evaluate_with_one_policy(benchmark=benchmark, discount=0.35)


def test_ucb_evaluation_rejects_discount_one_before_any_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark = _hand_built_benchmark(
        rewards={_FIRST_TRANSITION: 1.5, _SECOND_TRANSITION: 0.5}, discount=1.0
    )
    _forbid_sampling(benchmark=benchmark, monkeypatch=monkeypatch)
    with pytest.raises(ValueError, match="horizon"):
        _evaluate_with_one_policy(benchmark=benchmark, discount=1.0)
