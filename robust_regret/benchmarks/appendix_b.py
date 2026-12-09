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

from stormvogel import ModelType, bird, parametric
from stormvogel.parametric.region import RectangularRegion

from robust_regret.array_mdp import ParametricArrayMDP
from robust_regret.benchmarks._base import Benchmark
from robust_regret.benchmarks._rewards import _find_state, _set_action_reward


def get_appendix_b_model() -> Benchmark:
    p = parametric.symbol("p")

    def available_actions(s: bird.BirdState) -> list[bird.BirdAction]:
        if s == bird.BirdState(name="s0"):
            return ["a", "b"]
        return ["a"]

    def delta(s: bird.BirdState, a: bird.BirdAction) -> list[tuple[Any, bird.BirdState]]:
        if s == bird.BirdState(name="s0") and a == "a":
            return [(0.5, bird.BirdState(name="s1")), (0.5, bird.BirdState(name="s2"))]
        if s == bird.BirdState(name="s0") and a == "b":
            return [(0.25, bird.BirdState(name="s1")), (0.75, bird.BirdState(name="s2"))]
        if s == bird.BirdState(name="s1"):
            return [(p, bird.BirdState(name="s0")), (1 - p, bird.BirdState(name="s1"))]
        return [(1, bird.BirdState(name="s2"))]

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
    _set_action_reward(model, reward_model, s0, "a", -1.0)
    _set_action_reward(model, reward_model, s0, "b", 1.0)
    _set_action_reward(model, reward_model, s1, "a", -2.0)

    domain = RectangularRegion({"p": (0.0, 1.0)})
    return Benchmark(
        name="appendix-b",
        model=ParametricArrayMDP.from_stormvogel(model),
        domain=domain,
        discount=0.5,
    )
