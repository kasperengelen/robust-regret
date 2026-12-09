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
from typing import Any

from stormvogel.model.action import Action
from stormvogel.model.model import Model
from stormvogel.model.reward_model import RewardModel
from stormvogel.model.state import State


def _find_state(model: Model, label: str) -> State:
    matches = model.get_states_with_label(label)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one state labeled {label!r}, found {len(matches)}.")
    return next(iter(matches))


def _action_branch(
    model: Model, state: State, action_label: str
) -> tuple[Action, list[tuple[Any, State]]]:
    for action, branch in model.transitions[state]:
        if action.label == action_label:
            return action, list(branch)
    raise ValueError(f"No action {action_label!r} at state {state}.")


def _set_action_reward(
    model: Model, reward_model: RewardModel, state: State, action_label: str, value: float
) -> None:
    action, branch = _action_branch(model, state, action_label)
    for _, succ in branch:
        reward_model.set_transition_reward(state, action, succ, value)


def _set_transition_reward_to(
    model: Model,
    reward_model: RewardModel,
    state: State,
    action_label: str,
    target_label: str,
    value: float,
) -> None:
    action, branch = _action_branch(model, state, action_label)
    for _, succ in branch:
        if succ.has_label(target_label):
            reward_model.set_transition_reward(state, action, succ, value)
