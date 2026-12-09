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
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
import stormvogel.model as stormvogel_model
from stormvogel.model.model import Model
from stormvogel.parametric.region import RectangularRegion

from robust_regret.array_mdp import ParametricArrayMDP
from robust_regret.benchmarks import Benchmark, get_benchmark, is_big_benchmark, list_benchmarks

type Transitions = Mapping[str, Mapping[str, Sequence[tuple[Any, str]]]]
type Rewards = Mapping[tuple[str, str, str], float]

_NO_PARAMETERS = RectangularRegion({})

_TRANSITIONS: Transitions = {
    "s0": {"a": [(0.5, "s1"), (0.5, "s2")], "b": [(1.0, "s2")]},
    "s1": {"a": [(0.25, "s0"), (0.75, "s2")]},
    "s2": {"a": [(1.0, "s2")]},
}


def _populate(
    model: Model,
    transitions: Transitions,
    rewards: Rewards,
    *,
    reward_model_names: Sequence[str] = ("reward",),
) -> Model:
    states = {name: model.new_state(labels=name) for name in transitions}
    states[next(iter(transitions))].add_label("init")
    actions = {}
    for name, per_action in transitions.items():
        choices = {}
        for action_label, branch in per_action.items():
            action = model.action(action_label)
            actions[(name, action_label)] = action
            choices[action] = [(prob, states[succ]) for prob, succ in branch]
        model.set_choices(states[name], choices)
    reward_models = [model.new_reward_model(reward_name) for reward_name in reward_model_names]
    for (source, action_label, target), value in rewards.items():
        reward_models[0].set_transition_reward(
            states[source], actions[(source, action_label)], states[target], value
        )
    return model


def _plain_model(
    transitions: Transitions,
    rewards: Rewards,
    *,
    reward_model_names: Sequence[str] = ("reward",),
) -> Model:
    model = stormvogel_model.new_mdp(create_initial_state=False)
    return _populate(model, transitions, rewards, reward_model_names=reward_model_names)


def _benchmark(
    model: Model, *, discount: float = 0.35, domain: RectangularRegion = _NO_PARAMETERS
) -> Benchmark:
    return Benchmark(
        name="hand-built",
        model=ParametricArrayMDP.from_stormvogel(model),
        domain=domain,
        discount=discount,
    )


def test_bounds_are_the_largest_and_smallest_reward_of_mixed_sign_rewards() -> None:
    rewards: Rewards = {
        ("s0", "a", "s1"): 4.5,
        ("s0", "a", "s2"): -2.75,
        ("s0", "b", "s2"): 1.0,
        ("s1", "a", "s0"): -0.5,
        ("s1", "a", "s2"): 6.125,
        ("s2", "a", "s2"): 2.0,
    }
    benchmark = _benchmark(_plain_model(_TRANSITIONS, rewards))
    assert benchmark.r_max == pytest.approx(6.125)
    assert benchmark.r_min == pytest.approx(-2.75)


def test_bounds_use_the_reward_of_each_successor_not_the_expected_reward() -> None:
    rewards: Rewards = {
        ("s0", "a", "s1"): 8.0,
        ("s0", "a", "s2"): -3.0,
        ("s0", "b", "s2"): 1.0,
        ("s1", "a", "s0"): 0.5,
        ("s1", "a", "s2"): 0.25,
        ("s2", "a", "s2"): 0.75,
    }
    benchmark = _benchmark(_plain_model(_TRANSITIONS, rewards))
    assert benchmark.r_max == pytest.approx(8.0)
    assert benchmark.r_min == pytest.approx(-3.0)


def test_negative_rewards_are_not_clipped_to_zero() -> None:
    rewards: Rewards = {
        ("s0", "a", "s1"): -1.5,
        ("s0", "a", "s2"): -6.25,
        ("s0", "b", "s2"): -3.0,
        ("s1", "a", "s0"): -2.5,
        ("s1", "a", "s2"): -4.75,
        ("s2", "a", "s2"): -2.0,
    }
    benchmark = _benchmark(_plain_model(_TRANSITIONS, rewards))
    assert benchmark.r_max == pytest.approx(-1.5)
    assert benchmark.r_min == pytest.approx(-6.25)


def test_transition_without_reward_counts_as_zero_for_the_lower_bound() -> None:
    rewards: Rewards = {("s0", "a", "s1"): 3.5, ("s1", "a", "s2"): 7.25}
    benchmark = _benchmark(_plain_model(_TRANSITIONS, rewards))
    assert benchmark.r_max == pytest.approx(7.25)
    assert benchmark.r_min == pytest.approx(0.0)


def test_transition_without_reward_counts_as_zero_for_the_upper_bound() -> None:
    rewards: Rewards = {("s0", "b", "s2"): -5.5, ("s1", "a", "s0"): -1.25}
    benchmark = _benchmark(_plain_model(_TRANSITIONS, rewards))
    assert benchmark.r_max == pytest.approx(0.0)
    assert benchmark.r_min == pytest.approx(-5.5)


def test_bounds_include_transitions_that_exist_only_for_some_parameter_values() -> None:
    model = stormvogel_model.new_mdp(create_initial_state=False)
    p = model.declare_parameter("p")
    transitions: Transitions = {
        "s0": {"a": [(p, "s1"), (1 - p, "s2")], "b": [(1.0, "s2")]},
        "s1": {"a": [(1.0, "s2")]},
        "s2": {"a": [(1.0, "s2")]},
    }
    rewards: Rewards = {
        ("s0", "a", "s1"): 9.0,
        ("s0", "a", "s2"): -4.0,
        ("s0", "b", "s2"): 2.5,
        ("s1", "a", "s2"): 1.0,
        ("s2", "a", "s2"): 0.5,
    }
    _populate(model, transitions, rewards)
    benchmark = _benchmark(model, domain=RectangularRegion({"p": (0.0, 1.0)}))
    assert benchmark.r_max == pytest.approx(9.0)
    assert benchmark.r_min == pytest.approx(-4.0)


def test_benchmark_without_reward_model_is_rejected() -> None:
    model = _plain_model(_TRANSITIONS, {}, reward_model_names=())
    with pytest.raises(ValueError, match="reward model"):
        _benchmark(model)


def test_benchmark_with_two_reward_models_is_rejected() -> None:
    rewards: Rewards = {("s0", "a", "s1"): 1.0}
    model = _plain_model(_TRANSITIONS, rewards, reward_model_names=("first", "second"))
    with pytest.raises(ValueError, match="reward model"):
        _benchmark(model)


def test_benchmark_without_transitions_is_rejected() -> None:
    model = stormvogel_model.new_mdp(create_initial_state=True)
    model.new_reward_model("reward")
    with pytest.raises(ValueError, match="transitions"):
        _benchmark(model)


@pytest.mark.parametrize("discount", [-0.25, 1.75])
def test_benchmark_rejects_a_discount_outside_zero_and_one(discount: float) -> None:
    model = _plain_model(_TRANSITIONS, {("s0", "a", "s1"): 1.0})
    with pytest.raises(ValueError, match="discount"):
        _benchmark(model, discount=discount)


@pytest.mark.parametrize("discount", [0.0, 1.0])
def test_benchmark_accepts_a_discount_of_zero_and_of_one(discount: float) -> None:
    model = _plain_model(_TRANSITIONS, {("s0", "a", "s1"): 1.0})
    assert _benchmark(model, discount=discount).discount == discount


@pytest.mark.parametrize("bound", ["r_max", "r_min"])
def test_constructor_does_not_accept_a_reward_bound(bound: str) -> None:
    model = _plain_model(_TRANSITIONS, {("s0", "a", "s1"): 1.0})
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{bound}'"):
        Benchmark(
            name="hand-built",
            model=ParametricArrayMDP.from_stormvogel(model),
            domain=_NO_PARAMETERS,
            discount=0.35,
            **{bound: 1.0},
        )


_EXPECTED_BOUNDS: dict[str, tuple[float, float]] = {
    "two-state-chain": (0.0, 1.0),
    "single-coin": (0.0, 1.0),
    "coin-toss": (0.0, 1.0),
    "studying-model": (0.0, 1.0),
    "appendix-b": (-2.0, 1.0),
    "asymmetric-reward": (-4.0, 10.0),
    "three-state-loop": (0.0, 5.0),
    "uav-small": (0.0, 1.0),
    "uav-medium": (0.0, 1.0),
    "uav-large": (0.0, 1.0),
    "uav-huge": (0.0, 1.0),
    "data-center-climate": (-104.0, -1.0),
}


def test_every_registered_benchmark_has_expected_bounds() -> None:
    assert sorted(_EXPECTED_BOUNDS) == list_benchmarks()


@pytest.mark.parametrize(
    ("name", "r_min", "r_max"),
    [
        pytest.param(name, *bounds, marks=pytest.mark.big)
        if is_big_benchmark(name)
        else pytest.param(name, *bounds)
        for name, bounds in sorted(_EXPECTED_BOUNDS.items())
    ],
)
def test_registered_benchmark_has_the_expected_reward_bounds(
    name: str, r_min: float, r_max: float
) -> None:
    benchmark = get_benchmark(name)
    assert benchmark.r_min == pytest.approx(r_min)
    assert benchmark.r_max == pytest.approx(r_max)


_MIXED_REWARDS: Rewards = {
    ("s0", "a", "s1"): 4.0,
    ("s0", "a", "s2"): -2.5,
    ("s0", "b", "s2"): 1.5,
    ("s1", "a", "s0"): 0.75,
    ("s1", "a", "s2"): 3.25,
    ("s2", "a", "s2"): -1.0,
}

_NEGATIVE_REWARDS: Rewards = {
    ("s0", "a", "s1"): -1.5,
    ("s0", "a", "s2"): -6.25,
    ("s0", "b", "s2"): -3.0,
    ("s1", "a", "s0"): -2.5,
    ("s1", "a", "s2"): -4.75,
    ("s2", "a", "s2"): -2.0,
}


@pytest.mark.parametrize(
    ("discount", "horizon", "v_min", "v_max"),
    [
        pytest.param(0.8, None, -12.5, 20.0, id="infinite-horizon"),
        pytest.param(0.8, 3, -6.1, 9.76, id="finite-horizon"),
        pytest.param(1.0, 6, -15.0, 24.0, id="discount-one-with-horizon"),
        pytest.param(0.0, 3, -2.5, 4.0, id="discount-zero"),
    ],
)
def test_value_bounds_are_the_reward_bounds_times_the_discounted_sum_factor(
    discount: float, horizon: int | None, v_min: float, v_max: float
) -> None:
    benchmark = _benchmark(_plain_model(_TRANSITIONS, _MIXED_REWARDS), discount=discount)
    assert benchmark.v_max(horizon=horizon) == pytest.approx(v_max)
    assert benchmark.v_min(horizon=horizon) == pytest.approx(v_min)


def test_value_bounds_use_the_infinite_horizon_when_no_horizon_is_given() -> None:
    benchmark = _benchmark(_plain_model(_TRANSITIONS, _MIXED_REWARDS), discount=0.8)
    assert benchmark.v_max() == pytest.approx(20.0)
    assert benchmark.v_min() == pytest.approx(-12.5)


@pytest.mark.parametrize(
    ("horizon", "v_min", "v_max"),
    [
        pytest.param(None, -31.25, -7.5, id="infinite-horizon"),
        pytest.param(3, -15.25, -3.66, id="finite-horizon"),
    ],
)
def test_value_bounds_of_negative_rewards_are_not_clipped_to_zero(
    horizon: int | None, v_min: float, v_max: float
) -> None:
    benchmark = _benchmark(_plain_model(_TRANSITIONS, _NEGATIVE_REWARDS), discount=0.8)
    assert benchmark.v_max(horizon=horizon) == pytest.approx(v_max)
    assert benchmark.v_min(horizon=horizon) == pytest.approx(v_min)


@pytest.mark.parametrize("getter", ["v_max", "v_min"])
def test_infinite_horizon_with_discount_one_is_rejected(getter: str) -> None:
    benchmark = _benchmark(_plain_model(_TRANSITIONS, _MIXED_REWARDS), discount=1.0)
    with pytest.raises(ValueError, match="horizon"):
        getattr(benchmark, getter)(horizon=None)


@pytest.mark.parametrize("getter", ["v_max", "v_min"])
@pytest.mark.parametrize(
    ("discount", "horizon"),
    [
        pytest.param(0.8, 0, id="zero"),
        pytest.param(0.8, -2, id="negative"),
        pytest.param(0.8, 2.5, id="float"),
        pytest.param(0.8, True, id="bool"),
        pytest.param(1.0, 0, id="zero-with-discount-one"),
    ],
)
def test_horizon_that_is_not_an_integer_of_one_or_more_is_rejected(
    getter: str, discount: float, horizon: object
) -> None:
    benchmark = _benchmark(_plain_model(_TRANSITIONS, _MIXED_REWARDS), discount=discount)
    with pytest.raises(ValueError, match="horizon"):
        getattr(benchmark, getter)(horizon=horizon)
