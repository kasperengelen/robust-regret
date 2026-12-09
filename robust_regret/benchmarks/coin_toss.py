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


def get_coin_toss_benchmark() -> Benchmark:
    p1 = parametric.symbol("p1")
    p2 = parametric.symbol("p2")
    p3 = parametric.symbol("p3")
    coin_params = {"c1": p1, "c2": p2, "c3": p3}

    def available_actions(s: bird.BirdState) -> list[bird.BirdAction]:
        name = s.__dict__.get("name")
        if name == "s0":
            return ["start"]
        if name in coin_params:
            return ["gamble", "fair"]
        if name == "w":
            return ["collect"]
        return ["absorb"]

    def delta(s: bird.BirdState, a: bird.BirdAction) -> list[tuple[Any, bird.BirdState]]:
        name = s.__dict__.get("name")
        if name == "s0":
            return [
                (1 / 3, bird.BirdState(name="c1")),
                (1 / 3, bird.BirdState(name="c2")),
                (1 / 3, bird.BirdState(name="c3")),
            ]
        if name in coin_params:
            p = coin_params[name]
            if a == "gamble":
                return [(p, bird.BirdState(name="w")), (1 - p, bird.BirdState(name="l"))]
            return [(0.5, bird.BirdState(name="w")), (0.5, bird.BirdState(name="l"))]
        if name == "w":
            return [(1, bird.BirdState(name="done"))]
        return [(1, s)]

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
    w = _find_state(model, "w")
    _set_action_reward(model, reward_model, w, "collect", 1.0)

    domain = RectangularRegion({"p1": (0.1, 0.9), "p2": (0.1, 0.9), "p3": (0.1, 0.9)})
    return Benchmark(
        name="coin-toss",
        model=ParametricArrayMDP.from_stormvogel(model),
        domain=domain,
        discount=0.9,
    )
