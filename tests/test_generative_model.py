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
import stormvogel.model as stormvogel_model
from scipy.sparse import csr_matrix
from stormvogel.model.model import Model

from robust_regret.array_mdp import ParametricArrayMDP
from robust_regret.benchmarks import (
    get_benchmark,
    get_coin_toss_benchmark,
    get_single_coin,
    get_two_state_chain,
    is_big_benchmark,
    list_benchmarks,
)
from robust_regret.domain import midpoint
from robust_regret.portfolio_evaluation.generative_model import GenerativeModel, get_gen_model
from robust_regret.sparse_array_mdp import SparseArrayMDP

GAMMA = 0.9
HORIZON = 200


def test_same_seed_gives_identical_trajectories() -> None:
    model = get_two_state_chain().model
    instantiated = model.model.get_instantiated_model({"p": 0.4})
    policy = np.zeros(3, dtype=int)

    traj_a = GenerativeModel(instantiated, np.random.default_rng(123)).get_trajectory(
        policy, HORIZON
    )
    traj_b = GenerativeModel(instantiated, np.random.default_rng(123)).get_trajectory(
        policy, HORIZON
    )

    assert np.array_equal(traj_a.states, traj_b.states)
    assert np.array_equal(traj_a.actions, traj_b.actions)
    assert np.array_equal(traj_a.rewards, traj_b.rewards)


def test_different_seeds_can_give_different_trajectories() -> None:
    model = get_two_state_chain().model
    instantiated = model.model.get_instantiated_model({"p": 0.4})
    policy = np.zeros(3, dtype=int)

    trajectories = [
        GenerativeModel(instantiated, np.random.default_rng(seed)).get_trajectory(
            policy, HORIZON
        )
        for seed in range(20)
    ]
    lengths = {len(t.rewards) for t in trajectories}
    assert len(lengths) > 1


def test_empirical_mean_return_matches_two_state_chain_closed_form() -> None:
    p = 0.4
    model = get_two_state_chain().model
    instantiated = model.model.get_instantiated_model({"p": p})
    policy = np.zeros(3, dtype=int)

    rng = np.random.default_rng(0)
    gen = GenerativeModel(instantiated, rng)

    num_trajectories = 4000
    returns = np.empty(num_trajectories)
    for i in range(num_trajectories):
        trajectory = gen.get_trajectory(policy, HORIZON)
        returns[i] = np.sum(GAMMA ** np.arange(len(trajectory.rewards)) * trajectory.rewards)

    analytic_value = GAMMA * p / (1 - GAMMA * (1 - p))
    standard_error = returns.std() / np.sqrt(num_trajectories)

    assert abs(returns.mean() - analytic_value) < 6 * standard_error


def test_get_return_matches_discounted_get_trajectory() -> None:
    model = get_two_state_chain().model
    instantiated = model.model.get_instantiated_model({"p": 0.4})
    policy = np.zeros(3, dtype=int)

    for seed in range(30):
        trajectory = GenerativeModel(instantiated, np.random.default_rng(seed)).get_trajectory(
            policy, HORIZON
        )
        got = GenerativeModel(instantiated, np.random.default_rng(seed)).get_return(
            policy, HORIZON, GAMMA
        )
        expected = float(
            np.sum(GAMMA ** np.arange(len(trajectory.rewards)) * trajectory.rewards)
        )
        assert abs(got - expected) < 1e-9


def test_get_gen_model_samples_valuation_from_benchmark_domain() -> None:
    benchmark = get_single_coin()

    gen, valuation = get_gen_model(benchmark, seed=7)

    assert isinstance(gen, GenerativeModel)
    assert set(valuation.keys()) == {"p"}
    lo, hi = benchmark.domain.bounds["p"]
    assert lo <= valuation["p"] <= hi


def test_get_gen_model_type_annotation_matches_benchmark_model() -> None:
    benchmark = get_two_state_chain()
    assert isinstance(benchmark.model, ParametricArrayMDP)
    gen, valuation = get_gen_model(benchmark, seed=1)
    trajectory = gen.get_trajectory(np.zeros(3, dtype=int), HORIZON)
    assert trajectory.rewards.sum() in (0.0, 1.0)
    assert "p" in valuation


def test_get_gen_model_sparse_samples_valuation_from_benchmark_domain() -> None:
    benchmark = get_single_coin()

    gen, valuation = get_gen_model(benchmark, seed=7, sparse=True)

    assert isinstance(gen, GenerativeModel)
    assert set(valuation.keys()) == {"p"}
    lo, hi = benchmark.domain.bounds["p"]
    assert lo <= valuation["p"] <= hi


def test_sparse_get_return_matches_discounted_get_trajectory() -> None:
    benchmark = get_two_state_chain()
    sparse_mdp = benchmark.model.instantiate_sparse({"p": 0.4})
    policy = np.zeros(sparse_mdp.num_states, dtype=int)

    for seed in range(30):
        trajectory = GenerativeModel(sparse_mdp, np.random.default_rng(seed)).get_trajectory(
            policy, HORIZON
        )
        got = GenerativeModel(sparse_mdp, np.random.default_rng(seed)).get_return(
            policy, HORIZON, GAMMA
        )
        expected = float(
            np.sum(GAMMA ** np.arange(len(trajectory.rewards)) * trajectory.rewards)
        )
        assert abs(got - expected) < 1e-9


def test_sparse_empirical_mean_return_matches_two_state_chain_closed_form() -> None:
    p = 0.4
    benchmark = get_two_state_chain()
    sparse_mdp = benchmark.model.instantiate_sparse({"p": p})
    policy = np.zeros(sparse_mdp.num_states, dtype=int)

    rng = np.random.default_rng(0)
    gen = GenerativeModel(sparse_mdp, rng)

    num_trajectories = 4000
    returns = np.empty(num_trajectories)
    for i in range(num_trajectories):
        trajectory = gen.get_trajectory(policy, HORIZON)
        returns[i] = np.sum(GAMMA ** np.arange(len(trajectory.rewards)) * trajectory.rewards)

    analytic_value = GAMMA * p / (1 - GAMMA * (1 - p))
    standard_error = returns.std() / np.sqrt(num_trajectories)

    assert abs(returns.mean() - analytic_value) < 6 * standard_error


def test_sparse_generative_model_matches_dense_for_multi_action_policy() -> None:
    benchmark = get_coin_toss_benchmark()
    valuation = {"p1": 0.9, "p2": 0.5, "p3": 0.1}
    dense_mdp = benchmark.model.instantiate(valuation)
    sparse_mdp = benchmark.model.instantiate_sparse(valuation)
    instantiated = benchmark.model.model.get_instantiated_model(valuation)

    policy = np.zeros(dense_mdp.num_states, dtype=int)
    for (state, label), action in dense_mdp.action_by_label.items():
        if label == "gamble":
            policy[state] = action

    horizon = 20
    num_trajectories = 3000
    dense_gen = GenerativeModel(instantiated, np.random.default_rng(0))
    sparse_gen = GenerativeModel(sparse_mdp, np.random.default_rng(1))
    dense_returns = np.array(
        [dense_gen.get_return(policy, horizon, GAMMA) for _ in range(num_trajectories)]
    )
    sparse_returns = np.array(
        [sparse_gen.get_return(policy, horizon, GAMMA) for _ in range(num_trajectories)]
    )

    combined_se = np.sqrt(
        dense_returns.var() / num_trajectories + sparse_returns.var() / num_trajectories
    )
    assert abs(dense_returns.mean() - sparse_returns.mean()) < 6 * combined_se


def _dense_model_with_absorbing_reward(reward: float) -> Model:
    model = stormvogel_model.new_mdp(create_initial_state=False)
    s0 = model.new_state(labels="s0")
    s0.add_label("init")
    s1 = model.new_state(labels="s1")
    s2 = model.new_state(labels="s2")
    a0, a1, a2 = model.action("go"), model.action("go"), model.action("go")
    model.set_choices(s0, {a0: [(1.0, s1)]})
    model.set_choices(s1, {a1: [(1.0, s2)]})
    model.set_choices(s2, {a2: [(1.0, s2)]})
    reward_model = model.new_reward_model("reward")
    reward_model.set_transition_reward(s0, a0, s1, 0.0)
    reward_model.set_transition_reward(s1, a1, s2, 0.0)
    reward_model.set_transition_reward(s2, a2, s2, reward)
    return model


def _sparse_mdp_with_absorbing_reward(reward: float) -> SparseArrayMDP:
    transition_prob = csr_matrix(([1.0, 1.0, 1.0], ([0, 1, 2], [1, 2, 2])), shape=(3, 3))
    return SparseArrayMDP(
        num_states=3,
        initial_state=0,
        max_actions=1,
        transition_prob=transition_prob,
        reward=np.array([[0.0], [0.0], [reward]]),
        state_by_label={"s0": 0, "s1": 1, "s2": 2},
        action_by_label={(0, "go"): 0, (1, "go"): 0, (2, "go"): 0},
    )


@pytest.mark.parametrize("reward", [-3.5, 2.25])
def test_dense_path_rejects_absorbing_state_with_nonzero_reward(reward: float) -> None:
    model = _dense_model_with_absorbing_reward(reward)

    with pytest.raises(ValueError) as excinfo:
        GenerativeModel(model, np.random.default_rng(0))

    assert "state 2" in str(excinfo.value)
    assert str(reward) in str(excinfo.value)


@pytest.mark.parametrize("reward", [-3.5, 2.25])
def test_sparse_path_rejects_absorbing_state_with_nonzero_reward(reward: float) -> None:
    mdp = _sparse_mdp_with_absorbing_reward(reward)

    with pytest.raises(ValueError) as excinfo:
        GenerativeModel(mdp, np.random.default_rng(0))

    assert "state 2" in str(excinfo.value)
    assert str(reward) in str(excinfo.value)


def test_both_paths_accept_absorbing_state_with_zero_reward() -> None:
    dense = GenerativeModel(_dense_model_with_absorbing_reward(0.0), np.random.default_rng(0))
    sparse = GenerativeModel(_sparse_mdp_with_absorbing_reward(0.0), np.random.default_rng(0))

    policy = np.zeros(3, dtype=int)
    assert dense.get_return(policy, HORIZON, GAMMA) == 0.0
    assert sparse.get_return(policy, HORIZON, GAMMA) == 0.0


def _benchmark_path_params() -> list[object]:
    params: list[object] = []
    for name in list_benchmarks():
        big = is_big_benchmark(name) or name.startswith("uav")
        marks = [pytest.mark.big] if big else []
        for sparse in (False, True):
            if sparse is False and is_big_benchmark(name):
                continue
            params.append(pytest.param(name, sparse, marks=marks, id=f"{name}-sparse={sparse}"))
    return params


@pytest.mark.parametrize(("name", "sparse"), _benchmark_path_params())
def test_every_registered_benchmark_builds_a_generative_model_at_its_midpoint(
    name: str, sparse: bool
) -> None:
    benchmark = get_benchmark(name)
    valuation = midpoint(benchmark.domain)

    model: Model | SparseArrayMDP = (
        benchmark.model.instantiate_sparse(valuation)
        if sparse
        else benchmark.model.model.get_instantiated_model(valuation)
    )

    assert isinstance(GenerativeModel(model, np.random.default_rng(0)), GenerativeModel)
