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

from stormvogel import ModelType, bird
from stormvogel.model.value import Interval

from robust_regret.array_mdp import IntervalMDP
from robust_regret.benchmarks._base import IntervalBenchmark
from robust_regret.benchmarks._rewards import _find_state, _set_action_reward

_REWARDS: dict[tuple[str, str], float] = {
    ("s0", "safe"): 0.0,
    ("s0", "risky"): 1.5,
    ("s1", "stay"): 2.0,
    ("s1", "exit"): 5.0,
    ("s2", "repair"): 0.5,
    ("s2", "abandon"): 0.0,
    ("s3", "absorb"): -1.0,
}

_INTERVALS: dict[tuple[str, str], list[tuple[str, tuple[float, float]]]] = {
    ("s0", "safe"): [("s1", (0.7, 0.9)), ("s2", (0.0, 0.2)), ("s3", (0.1, 0.2))],
    ("s0", "risky"): [("s1", (0.3, 0.7)), ("s2", (0.1, 0.3)), ("s3", (0.2, 0.6))],
    ("s1", "stay"): [("s1", (0.6, 0.8)), ("s3", (0.2, 0.4))],
    ("s1", "exit"): [("s3", (1.0, 1.0))],
    ("s2", "repair"): [("s1", (0.2, 0.5)), ("s2", (0.3, 0.5)), ("s3", (0.2, 0.4))],
    ("s2", "abandon"): [("s3", (1.0, 1.0))],
    ("s3", "absorb"): [("s3", (1.0, 1.0))],
}

_ACTIONS: dict[str, list[str]] = {
    "s0": ["safe", "risky"],
    "s1": ["stay", "exit"],
    "s2": ["repair", "abandon"],
    "s3": ["absorb"],
}


def get_risk_recovery_interval_benchmark() -> IntervalBenchmark:
    def available_actions(s: bird.BirdState) -> list[bird.BirdAction]:
        return _ACTIONS[str(s.__dict__.get("name"))]

    def delta(s: bird.BirdState, a: bird.BirdAction) -> list[tuple[Any, bird.BirdState]]:
        name = str(s.__dict__.get("name"))
        return [
            (Interval(lower=lo, upper=hi), bird.BirdState(name=succ))
            for succ, (lo, hi) in _INTERVALS[(name, a)]
        ]

    def labels(s: bird.BirdState) -> str:
        return str(s.__dict__.get("name", ""))

    model = bird.build_bird(
        delta=delta,
        init=bird.BirdState(name="s0"),
        available_actions=available_actions,
        labels=labels,
        modeltype=ModelType.MDP,
    )

    reward_model = model.new_reward_model("reward")
    for (state_label, action_label), value in _REWARDS.items():
        state = _find_state(model, state_label)
        _set_action_reward(model, reward_model, state, action_label, value)

    return IntervalBenchmark(
        name="risk-recovery",
        interval_mdp=IntervalMDP.from_stormvogel(model),
        discount=0.9,
    )
