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
from stormvogel.parametric.region import RectangularRegion

from robust_regret.array_mdp import ParametricArrayMDP
from robust_regret.benchmarks._base import Benchmark
from robust_regret.benchmarks._rewards import _find_state, _set_transition_reward_to


def get_three_state_loop_benchmark() -> Benchmark:
    def available_actions(s: bird.BirdState) -> list[bird.BirdAction]:
        if s.__dict__.get("name") == "sT":
            return ["terminal"]
        return ["L", "R"]

    def delta(s: bird.BirdState, a: bird.BirdAction) -> list[tuple[Any, bird.BirdState]]:
        name = s.__dict__.get("name")
        if name == "s0" and a == "L":
            return [(0.7, bird.BirdState(name="s1")), (0.3, bird.BirdState(name="s2"))]
        if name == "s0" and a == "R":
            return [(0.4, bird.BirdState(name="s1")), (0.6, bird.BirdState(name="s2"))]
        if name == "s1" and a == "L":
            return [(0.8, bird.BirdState(name="s1")), (0.2, bird.BirdState(name="sT"))]
        if name == "s1" and a == "R":
            return [(0.5, bird.BirdState(name="s0")), (0.5, bird.BirdState(name="sT"))]
        if name == "s2" and a == "L":
            return [(0.6, bird.BirdState(name="s2")), (0.4, bird.BirdState(name="sT"))]
        if name == "s2" and a == "R":
            return [(0.3, bird.BirdState(name="s0")), (0.7, bird.BirdState(name="sT"))]
        return [(1, bird.BirdState(name="sT"))]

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
    s0 = _find_state(model, "s0")
    s1 = _find_state(model, "s1")
    s2 = _find_state(model, "s2")

    _set_transition_reward_to(model, reward_model, s0, "L", "s1", 2.0)
    _set_transition_reward_to(model, reward_model, s0, "R", "s2", 3.0)
    _set_transition_reward_to(model, reward_model, s1, "L", "s1", 1.0)
    _set_transition_reward_to(model, reward_model, s1, "L", "sT", 4.0)
    _set_transition_reward_to(model, reward_model, s1, "R", "sT", 2.0)
    _set_transition_reward_to(model, reward_model, s2, "L", "s2", 2.0)
    _set_transition_reward_to(model, reward_model, s2, "R", "s0", 1.0)
    _set_transition_reward_to(model, reward_model, s2, "R", "sT", 5.0)

    domain = RectangularRegion({})
    return Benchmark(
        name="three-state-loop",
        model=ParametricArrayMDP.from_stormvogel(model),
        domain=domain,
        discount=0.9,
    )
