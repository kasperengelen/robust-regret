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
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
from stormvogel import parametric
from stormvogel.model.action import Action
from stormvogel.model.model import Model
from stormvogel.model.reward_model import RewardModel
from stormvogel.model.state import State
from stormvogel.parametric.region import to_interval_mdp

from robust_regret.domain import Cell

if TYPE_CHECKING:
    from robust_regret.sparse_array_mdp import SparseArrayMDP, SparseIntervalMDP

type Policy = np.ndarray


def count_deterministic_policies(reward: np.ndarray) -> int:
    return math.prod(int(n) for n in np.sum(reward > -np.inf, axis=1))


def _immediate_reward(
    reward_model: RewardModel | None,
    state: State,
    action: Action,
    branch: list[tuple[float, State]],
) -> float:
    if reward_model is None:
        return 0.0
    if reward_model.has_transition_rewards():
        return float(
            sum(
                float(prob) * float(reward_model.get_transition_reward(state, action, succ))
                for prob, succ in branch
            )
        )
    value = reward_model.get_state_reward(state)
    return float(value) if value is not None else 0.0


def realized_reward(
    reward_model: RewardModel | None,
    state: State,
    action: Action,
    succ: State,
) -> float:
    if reward_model is None:
        return 0.0
    if reward_model.has_transition_rewards():
        return float(reward_model.get_transition_reward(state, action, succ))
    value = reward_model.get_state_reward(state)
    return float(value) if value is not None else 0.0


def transition_reward_bounds(model: Model) -> tuple[float, float]:
    if len(model.rewards) != 1:
        raise ValueError(f"Expected exactly one reward model, found {len(model.rewards)}.")
    reward_model = model.rewards[0]
    rewards = [
        realized_reward(reward_model=reward_model, state=state, action=action, succ=succ)
        for state, choices in model.transitions.items()
        for action, branch in choices
        for _, succ in branch
    ]
    if not rewards:
        raise ValueError("The model has no transitions.")
    return min(rewards), max(rewards)


def _interval_state_action_reward(
    reward_model: RewardModel | None,
    state: State,
    action: Action,
    branch: list[tuple[object, State]],
) -> float:
    if reward_model is None:
        return 0.0
    if reward_model.has_transition_rewards():
        values = {
            float(reward_model.get_transition_reward(state, action, succ)) for _, succ in branch
        }
        assert len(values) == 1, (
            f"Expected a uniform transition reward for {state}, {action}, got {values}."
        )
        return next(iter(values))
    value = reward_model.get_state_reward(state)
    return float(value) if value is not None else 0.0


@dataclass
class ArrayMDP:
    num_states: int
    initial_state: int
    transition_prob: np.ndarray
    reward: np.ndarray
    state_by_label: dict[str, int]
    action_by_label: dict[tuple[int, str], int]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArrayMDP):
            return NotImplemented
        return (
            self.num_states == other.num_states
            and self.initial_state == other.initial_state
            and np.array_equal(self.transition_prob, other.transition_prob)
            and np.array_equal(self.reward, other.reward)
            and self.state_by_label == other.state_by_label
            and self.action_by_label == other.action_by_label
        )

    @staticmethod
    def from_stormvogel(model: Model, tol: float = 1e-9) -> "ArrayMDP":
        states = list(model.states)
        index = {state: i for i, state in enumerate(states)}
        reward_model = model.rewards[0] if model.rewards else None
        state_actions = [list(model.transitions[state]) for state in states]

        num_states = len(states)
        max_actions = max((len(actions) for actions in state_actions), default=0)

        transition_prob = np.zeros((num_states, max_actions, num_states))
        reward = np.full((num_states, max_actions), -np.inf)
        state_by_label: dict[str, int] = {}
        action_by_label: dict[tuple[int, str], int] = {}

        for s, (state, actions) in enumerate(zip(states, state_actions, strict=True)):
            for label in state.labels:
                state_by_label[label] = s
            for a, (action, branch) in enumerate(actions):
                branch = list(branch)
                for prob, succ in branch:
                    transition_prob[s, a, index[succ]] = float(prob)
                reward[s, a] = _immediate_reward(reward_model, state, action, branch)
                if action.label is not None:
                    action_by_label[(s, action.label)] = a

        real_action = reward > -np.inf
        row_sums = transition_prob.sum(axis=2)
        assert np.all(np.abs(row_sums[real_action] - 1.0) < tol), (
            f"Some action's successor probabilities don't sum to 1: {row_sums[real_action]}"
        )

        return ArrayMDP(
            num_states=num_states,
            initial_state=index[model.initial_state],
            transition_prob=transition_prob,
            reward=reward,
            state_by_label=state_by_label,
            action_by_label=action_by_label,
        )


@dataclass
class IntervalMDP:
    num_states: int
    initial_state: int
    lo: np.ndarray
    hi: np.ndarray
    reward: np.ndarray
    state_by_label: dict[str, int]
    action_by_label: dict[tuple[int, str], int]

    @staticmethod
    def from_stormvogel(imdp: Model, tol: float = 1e-9) -> "IntervalMDP":
        states = list(imdp.states)
        index = {state: i for i, state in enumerate(states)}
        reward_model = imdp.rewards[0] if imdp.rewards else None
        state_actions = [list(imdp.transitions[state]) for state in states]

        num_states = len(states)
        max_actions = max((len(actions) for actions in state_actions), default=0)

        lo = np.zeros((num_states, max_actions, num_states))
        hi = np.zeros((num_states, max_actions, num_states))
        reward = np.full((num_states, max_actions), -np.inf)
        state_by_label: dict[str, int] = {}
        action_by_label: dict[tuple[int, str], int] = {}

        for s, (state, actions) in enumerate(zip(states, state_actions, strict=True)):
            for label in state.labels:
                state_by_label[label] = s
            for a, (action, branch) in enumerate(actions):
                branch = list(branch)
                for interval, succ in branch:
                    j = index[succ]
                    lo[s, a, j] = float(interval.lower)
                    hi[s, a, j] = float(interval.upper)
                reward[s, a] = _interval_state_action_reward(reward_model, state, action, branch)
                if action.label is not None:
                    action_by_label[(s, action.label)] = a

        real_action = reward > -np.inf
        lo_sums = lo.sum(axis=2)[real_action]
        hi_sums = hi.sum(axis=2)[real_action]
        assert np.all(lo_sums <= 1.0 + tol), (
            f"Some action's lower probability bounds sum above 1 (infeasible): {lo_sums}"
        )
        assert np.all(hi_sums >= 1.0 - tol), (
            f"Some action's upper probability bounds sum below 1 (infeasible): {hi_sums}"
        )

        return IntervalMDP(
            num_states=num_states,
            initial_state=index[imdp.initial_state],
            lo=lo,
            hi=hi,
            reward=reward,
            state_by_label=state_by_label,
            action_by_label=action_by_label,
        )


@dataclass
class ParametricArrayMDP:
    model: Model
    parameter_names: tuple[str, ...]

    @staticmethod
    def from_stormvogel(model: Model) -> "ParametricArrayMDP":
        return ParametricArrayMDP(model=model, parameter_names=tuple(sorted(model.parameters)))

    def instantiate(self, valuation: Mapping[str, float | Fraction]) -> ArrayMDP:
        instantiated = self.model.get_instantiated_model(valuation)
        return ArrayMDP.from_stormvogel(instantiated)

    def instantiate_sparse(self, valuation: Mapping[str, float | Fraction]) -> "SparseArrayMDP":
        from robust_regret.sparse_array_mdp import SparseArrayMDP

        instantiated = self.model.get_instantiated_model(valuation)
        return SparseArrayMDP.from_stormvogel(instantiated)

    def instantiate_interval(self, cell: Cell) -> IntervalMDP:
        return IntervalMDP.from_stormvogel(to_interval_mdp(self.model, cell))

    def instantiate_sparse_interval(self, cell: Cell) -> "SparseIntervalMDP":
        from robust_regret.sparse_array_mdp import SparseIntervalMDP

        return SparseIntervalMDP.from_stormvogel(to_interval_mdp(self.model, cell))


@dataclass
class AffineParametricArrayMDP(ParametricArrayMDP):
    num_states: int
    initial_state: int
    max_actions: int
    rows: np.ndarray
    cols: np.ndarray
    const: np.ndarray
    coeff: np.ndarray
    reward: np.ndarray
    state_by_label: dict[str, int]
    action_by_label: dict[tuple[int, str], int]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AffineParametricArrayMDP):
            return NotImplemented
        return (
            self.parameter_names == other.parameter_names
            and self.num_states == other.num_states
            and self.initial_state == other.initial_state
            and self.max_actions == other.max_actions
            and np.array_equal(self.rows, other.rows)
            and np.array_equal(self.cols, other.cols)
            and np.array_equal(self.const, other.const)
            and np.array_equal(self.coeff, other.coeff)
            and np.array_equal(self.reward, other.reward)
            and self.state_by_label == other.state_by_label
            and self.action_by_label == other.action_by_label
        )

    @staticmethod
    def from_stormvogel(model: Model) -> "AffineParametricArrayMDP":
        parameter_names = tuple(sorted(model.parameters))
        num_params = len(parameter_names)
        zero_valuation = {name: 0 for name in parameter_names}
        one_hot_valuations = [{**zero_valuation, name: 1} for name in parameter_names]

        states = list(model.states)
        index = {state: i for i, state in enumerate(states)}
        reward_model = model.rewards[0] if model.rewards else None
        state_actions = [list(model.transitions[state]) for state in states]

        num_states = len(states)
        max_actions = max((len(actions) for actions in state_actions), default=0)

        entries: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
        reward = np.full((num_states, max_actions), -np.inf)
        state_by_label: dict[str, int] = {}
        action_by_label: dict[tuple[int, str], int] = {}

        for s, (state, actions) in enumerate(zip(states, state_actions, strict=True)):
            for label in state.labels:
                state_by_label[label] = s
            for a, (action, branch) in enumerate(actions):
                branch = list(branch)
                row = s * max_actions + a
                for val, succ in branch:
                    col = index[succ]
                    if parametric.is_parametric(val):
                        degree = parametric.degree(val)
                        if degree > 1:
                            raise ValueError(
                                f"AffineParametricArrayMDP requires affine (degree <= 1) "
                                f"transitions; got degree {degree} for value {val!r} at "
                                f"state {state}, action {action}."
                            )
                        c0 = float(parametric.evaluate(val, zero_valuation))
                        coeff_vec = np.array(
                            [
                                float(parametric.evaluate(val, one_hot)) - c0
                                for one_hot in one_hot_valuations
                            ]
                        )
                    else:
                        c0 = float(val)
                        coeff_vec = np.zeros(num_params)
                    entries[(row, col)] = (c0, coeff_vec)
                reward[s, a] = _interval_state_action_reward(reward_model, state, action, branch)
                if action.label is not None:
                    action_by_label[(s, action.label)] = a

        nnz = len(entries)
        if nnz:
            rows_arr = np.fromiter((r for r, _ in entries), dtype=np.int64, count=nnz)
            cols_arr = np.fromiter((c for _, c in entries), dtype=np.int64, count=nnz)
            const_arr = np.fromiter((c0 for c0, _ in entries.values()), dtype=np.float64, count=nnz)
            coeff_arr = np.array([cv for _, cv in entries.values()]).T
        else:
            rows_arr = np.zeros(0, dtype=np.int64)
            cols_arr = np.zeros(0, dtype=np.int64)
            const_arr = np.zeros(0, dtype=np.float64)
            coeff_arr = np.zeros((num_params, 0))

        return AffineParametricArrayMDP(
            model=model,
            parameter_names=parameter_names,
            num_states=num_states,
            initial_state=index[model.initial_state],
            max_actions=max_actions,
            rows=rows_arr,
            cols=cols_arr,
            const=const_arr,
            coeff=coeff_arr,
            reward=reward,
            state_by_label=state_by_label,
            action_by_label=action_by_label,
        )

    def _data(self, valuation: Mapping[str, float | Fraction]) -> np.ndarray:
        missing = [name for name in self.parameter_names if name not in valuation]
        if missing:
            raise ValueError(f"Valuation is missing parameter(s): {missing}")
        val_vec = np.array([float(valuation[name]) for name in self.parameter_names])
        data: np.ndarray = self.const + val_vec @ self.coeff
        return data

    def instantiate(self, valuation: Mapping[str, float | Fraction], tol: float = 1e-9) -> ArrayMDP:
        data = self._data(valuation)
        transition_prob = np.zeros((self.num_states, self.max_actions, self.num_states))
        transition_prob[self.rows // self.max_actions, self.rows % self.max_actions, self.cols] = (
            data
        )

        real_action = self.reward > -np.inf
        row_sums = transition_prob.sum(axis=2)
        assert np.all(np.abs(row_sums[real_action] - 1.0) < tol), (
            f"Some action's successor probabilities don't sum to 1: {row_sums[real_action]}"
        )

        return ArrayMDP(
            num_states=self.num_states,
            initial_state=self.initial_state,
            transition_prob=transition_prob,
            reward=self.reward.copy(),
            state_by_label=dict(self.state_by_label),
            action_by_label=dict(self.action_by_label),
        )

    def instantiate_sparse(
        self, valuation: Mapping[str, float | Fraction], tol: float = 1e-9
    ) -> "SparseArrayMDP":
        from scipy.sparse import csr_matrix

        from robust_regret.sparse_array_mdp import SparseArrayMDP

        data = self._data(valuation)
        shape = (self.num_states * self.max_actions, self.num_states)
        transition_prob = csr_matrix((data, (self.rows, self.cols)), shape=shape)

        real_action = self.reward > -np.inf
        row_sums = np.asarray(transition_prob.sum(axis=1)).reshape(
            self.num_states, self.max_actions
        )
        assert np.all(np.abs(row_sums[real_action] - 1.0) < tol), (
            f"Some action's successor probabilities don't sum to 1: {row_sums[real_action]}"
        )

        return SparseArrayMDP(
            num_states=self.num_states,
            initial_state=self.initial_state,
            max_actions=self.max_actions,
            transition_prob=transition_prob,
            reward=self.reward.copy(),
            state_by_label=dict(self.state_by_label),
            action_by_label=dict(self.action_by_label),
        )
