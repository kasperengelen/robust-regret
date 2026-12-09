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
from scipy.sparse import csr_matrix
from stormvogel.model.model import Model

from robust_regret.array_mdp import _immediate_reward, _interval_state_action_reward

__all__ = ["SparseArrayMDP", "SparseIntervalMDP"]


def _csr_from_entries(entries: dict[tuple[int, int], float], shape: tuple[int, int]) -> csr_matrix:
    if not entries:
        return csr_matrix(shape)
    rows, cols = zip(*entries.keys(), strict=True)
    data = list(entries.values())
    return csr_matrix((data, (rows, cols)), shape=shape)


def _csr_equal(a: csr_matrix, b: csr_matrix) -> bool:
    if a.shape != b.shape:
        return False
    diff = (a - b).tocsr()
    diff.eliminate_zeros()
    return bool(diff.nnz == 0)


@dataclass
class SparseArrayMDP:
    num_states: int
    initial_state: int
    max_actions: int
    transition_prob: csr_matrix
    reward: np.ndarray
    state_by_label: dict[str, int]
    action_by_label: dict[tuple[int, str], int]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SparseArrayMDP):
            return NotImplemented
        return (
            self.num_states == other.num_states
            and self.initial_state == other.initial_state
            and self.max_actions == other.max_actions
            and _csr_equal(self.transition_prob, other.transition_prob)
            and np.array_equal(self.reward, other.reward)
            and self.state_by_label == other.state_by_label
            and self.action_by_label == other.action_by_label
        )

    @staticmethod
    def from_stormvogel(model: Model, tol: float = 1e-9) -> "SparseArrayMDP":
        states = list(model.states)
        index = {state: i for i, state in enumerate(states)}
        reward_model = model.rewards[0] if model.rewards else None
        state_actions = [list(model.transitions[state]) for state in states]

        num_states = len(states)
        max_actions = max((len(actions) for actions in state_actions), default=0)

        entries: dict[tuple[int, int], float] = {}
        reward = np.full((num_states, max_actions), -np.inf)
        state_by_label: dict[str, int] = {}
        action_by_label: dict[tuple[int, str], int] = {}

        for s, (state, actions) in enumerate(zip(states, state_actions, strict=True)):
            for label in state.labels:
                state_by_label[label] = s
            for a, (action, branch) in enumerate(actions):
                branch = list(branch)
                row = s * max_actions + a
                for prob, succ in branch:
                    entries[(row, index[succ])] = float(prob)
                reward[s, a] = _immediate_reward(reward_model, state, action, branch)
                if action.label is not None:
                    action_by_label[(s, action.label)] = a

        transition_prob = _csr_from_entries(entries, (num_states * max_actions, num_states))

        real_action = reward > -np.inf
        row_sums = np.asarray(transition_prob.sum(axis=1)).reshape(num_states, max_actions)
        assert np.all(np.abs(row_sums[real_action] - 1.0) < tol), (
            f"Some action's successor probabilities don't sum to 1: {row_sums[real_action]}"
        )

        return SparseArrayMDP(
            num_states=num_states,
            initial_state=index[model.initial_state],
            max_actions=max_actions,
            transition_prob=transition_prob,
            reward=reward,
            state_by_label=state_by_label,
            action_by_label=action_by_label,
        )


@dataclass
class SparseIntervalMDP:
    num_states: int
    initial_state: int
    max_actions: int
    lo: csr_matrix
    hi: csr_matrix
    reward: np.ndarray
    state_by_label: dict[str, int]
    action_by_label: dict[tuple[int, str], int]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SparseIntervalMDP):
            return NotImplemented
        return (
            self.num_states == other.num_states
            and self.initial_state == other.initial_state
            and self.max_actions == other.max_actions
            and _csr_equal(self.lo, other.lo)
            and _csr_equal(self.hi, other.hi)
            and np.array_equal(self.reward, other.reward)
            and self.state_by_label == other.state_by_label
            and self.action_by_label == other.action_by_label
        )

    @staticmethod
    def from_stormvogel(imdp: Model, tol: float = 1e-9) -> "SparseIntervalMDP":
        states = list(imdp.states)
        index = {state: i for i, state in enumerate(states)}
        reward_model = imdp.rewards[0] if imdp.rewards else None
        state_actions = [list(imdp.transitions[state]) for state in states]

        num_states = len(states)
        max_actions = max((len(actions) for actions in state_actions), default=0)

        lo_entries: dict[tuple[int, int], float] = {}
        hi_entries: dict[tuple[int, int], float] = {}
        reward = np.full((num_states, max_actions), -np.inf)
        state_by_label: dict[str, int] = {}
        action_by_label: dict[tuple[int, str], int] = {}

        for s, (state, actions) in enumerate(zip(states, state_actions, strict=True)):
            for label in state.labels:
                state_by_label[label] = s
            for a, (action, branch) in enumerate(actions):
                branch = list(branch)
                row = s * max_actions + a
                for interval, succ in branch:
                    col = index[succ]
                    lo_entries[(row, col)] = float(interval.lower)
                    hi_entries[(row, col)] = float(interval.upper)
                reward[s, a] = _interval_state_action_reward(reward_model, state, action, branch)
                if action.label is not None:
                    action_by_label[(s, action.label)] = a

        shape = (num_states * max_actions, num_states)
        lo = _csr_from_entries(lo_entries, shape)
        hi = _csr_from_entries(hi_entries, shape)

        real_action = reward > -np.inf
        lo_sums = np.asarray(lo.sum(axis=1)).reshape(num_states, max_actions)[real_action]
        hi_sums = np.asarray(hi.sum(axis=1)).reshape(num_states, max_actions)[real_action]
        assert np.all(lo_sums <= 1.0 + tol), (
            f"Some action's lower probability bounds sum above 1 (infeasible): {lo_sums}"
        )
        assert np.all(hi_sums >= 1.0 - tol), (
            f"Some action's upper probability bounds sum below 1 (infeasible): {hi_sums}"
        )

        return SparseIntervalMDP(
            num_states=num_states,
            initial_state=index[imdp.initial_state],
            max_actions=max_actions,
            lo=lo,
            hi=hi,
            reward=reward,
            state_by_label=state_by_label,
            action_by_label=action_by_label,
        )

