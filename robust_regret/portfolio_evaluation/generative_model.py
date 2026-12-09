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
from dataclasses import dataclass

import numpy as np
from stormvogel.model.model import Model
from stormvogel.model.state import State

from robust_regret.array_mdp import Policy, realized_reward
from robust_regret.benchmarks import Benchmark
from robust_regret.sparse_array_mdp import SparseArrayMDP


@dataclass
class Trajectory:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray


@dataclass
class _FlattenedRollout:
    is_absorbing: list[bool]
    cum: list[list[tuple[float, ...]]]
    succ: list[list[tuple[int, ...]]]
    reward: list[list[tuple[float, ...]]]
    initial_index: int


def _reject_nonzero_absorbing_reward(state_index: int, reward: float) -> None:
    if reward != 0.0:
        raise ValueError(
            f"Absorbing state {state_index} has a non-zero reward {reward} on its "
            "self-loop. The rollout stops at an absorbing state, so this reward "
            "would be lost."
        )


def _flatten_stormvogel(model: Model) -> _FlattenedRollout:
    states: list[State] = list(model.states)
    state_index: dict[State, int] = {state: i for i, state in enumerate(states)}
    reward_model = model.rewards[0] if model.rewards else None

    is_absorbing: list[bool] = [state.is_absorbing() for state in states]
    cum: list[list[tuple[float, ...]]] = []
    succ: list[list[tuple[int, ...]]] = []
    reward: list[list[tuple[float, ...]]] = []
    for index, state in enumerate(states):
        cum_row: list[tuple[float, ...]] = []
        succ_row: list[tuple[int, ...]] = []
        reward_row: list[tuple[float, ...]] = []
        for action, branch in model.transitions[state]:
            branch_list = list(branch)
            cumulative: list[float] = []
            acc = 0.0
            for prob, _succ in branch_list:
                acc += float(prob)
                cumulative.append(acc)
            if cumulative:
                cumulative[-1] = 1.0
            cum_row.append(tuple(cumulative))
            succ_row.append(tuple(state_index[succ] for _prob, succ in branch_list))
            branch_rewards = tuple(
                realized_reward(reward_model, state, action, succ) for _prob, succ in branch_list
            )
            if is_absorbing[index]:
                for (prob, _succ), branch_reward in zip(branch_list, branch_rewards, strict=True):
                    if float(prob) > 0.0:
                        _reject_nonzero_absorbing_reward(index, branch_reward)
            reward_row.append(branch_rewards)
        cum.append(cum_row)
        succ.append(succ_row)
        reward.append(reward_row)

    return _FlattenedRollout(
        is_absorbing=is_absorbing,
        cum=cum,
        succ=succ,
        reward=reward,
        initial_index=state_index[model.initial_state],
    )


def _flatten_sparse(mdp: SparseArrayMDP) -> _FlattenedRollout:
    cum: list[list[tuple[float, ...]]] = []
    succ: list[list[tuple[int, ...]]] = []
    reward: list[list[tuple[float, ...]]] = []
    is_absorbing: list[bool] = []
    indptr = mdp.transition_prob.indptr
    indices = mdp.transition_prob.indices
    data = mdp.transition_prob.data
    for s in range(mdp.num_states):
        cum_row: list[tuple[float, ...]] = []
        succ_row: list[tuple[int, ...]] = []
        reward_row: list[tuple[float, ...]] = []
        for a in range(mdp.max_actions):
            r = float(mdp.reward[s, a])
            if r == -np.inf:
                continue
            row = s * mdp.max_actions + a
            start, end = indptr[row], indptr[row + 1]
            cols = indices[start:end]
            vals = data[start:end]
            cumulative: list[float] = []
            acc = 0.0
            for v in vals:
                acc += float(v)
                cumulative.append(acc)
            if cumulative:
                cumulative[-1] = 1.0
            cum_row.append(tuple(cumulative))
            succ_row.append(tuple(int(c) for c in cols))
            reward_row.append(tuple(r for _ in cols))
        cum.append(cum_row)
        succ.append(succ_row)
        reward.append(reward_row)
        absorbing = all(all(c == s for c in succs) for succs in succ_row)
        is_absorbing.append(absorbing)
        if absorbing:
            for reward_branch in reward_row:
                for branch_reward in reward_branch:
                    _reject_nonzero_absorbing_reward(s, branch_reward)

    return _FlattenedRollout(
        is_absorbing=is_absorbing,
        cum=cum,
        succ=succ,
        reward=reward,
        initial_index=mdp.initial_state,
    )


class GenerativeModel:
    def __init__(self, model: Model | SparseArrayMDP, rng: np.random.Generator) -> None:
        self.model = model
        self.rng = rng

        flattened = (
            _flatten_sparse(model)
            if isinstance(model, SparseArrayMDP)
            else _flatten_stormvogel(model)
        )
        self._is_absorbing = flattened.is_absorbing
        self._cum = flattened.cum
        self._succ = flattened.succ
        self._reward = flattened.reward
        self._initial_index = flattened.initial_index

    def _sample_successor(self, cumulative: tuple[float, ...]) -> int:
        if len(cumulative) == 1:
            return 0
        u = self.rng.random()
        j = 0
        while cumulative[j] <= u:
            j += 1
        return j

    def get_trajectory(self, policy: Policy, horizon: int) -> Trajectory:
        states: list[int] = []
        actions: list[int] = []
        rewards: list[float] = []

        s = self._initial_index
        for _ in range(horizon):
            if self._is_absorbing[s]:
                break
            a = int(policy[s])
            j = self._sample_successor(self._cum[s][a])
            states.append(s)
            actions.append(a)
            rewards.append(self._reward[s][a][j])
            s = self._succ[s][a][j]

        return Trajectory(
            states=np.array(states, dtype=int),
            actions=np.array(actions, dtype=int),
            rewards=np.array(rewards, dtype=float),
        )

    def get_return(self, policy: Policy, horizon: int, discount: float) -> float:
        total = 0.0
        discounted = 1.0
        s = self._initial_index
        for _ in range(horizon):
            if self._is_absorbing[s]:
                break
            a = int(policy[s])
            j = self._sample_successor(self._cum[s][a])
            total += discounted * self._reward[s][a][j]
            discounted *= discount
            s = self._succ[s][a][j]
        return total


def get_gen_model(
    benchmark: Benchmark, seed: int, sparse: bool = False
) -> tuple[GenerativeModel, dict[str, float]]:
    rng = np.random.default_rng(seed)
    valuation = benchmark.sample_valuation(rng)
    if sparse:
        sparse_mdp = benchmark.model.instantiate_sparse(valuation)
        return GenerativeModel(sparse_mdp, rng), valuation
    instantiated = benchmark.model.model.get_instantiated_model(valuation)
    return GenerativeModel(instantiated, rng), valuation
