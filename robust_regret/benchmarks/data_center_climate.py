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
from stormvogel.model.state import State
from stormvogel.parametric.region import RectangularRegion

from robust_regret.array_mdp import ParametricArrayMDP
from robust_regret.benchmarks._base import Benchmark
from robust_regret.benchmarks._rewards import _find_state, _set_action_reward

_ACTIONS = ["cool_high", "cool_low", "hold", "heat", "dehumidify"]

_ENERGY_REWARD = {
    "cool_high": -4.0,
    "cool_low": -2.0,
    "hold": -1.0,
    "heat": -2.0,
    "dehumidify": -3.0,
}


def _clamp(x: int, lo: int, hi: int) -> int:
    return min(hi, max(lo, x))


def _temperature_reward(t: int) -> float:
    if t <= 7:
        return 0.0
    if t in (8, 9):
        return -20.0
    return -50.0


def _humidity_reward(h: int) -> float:
    if h <= 3:
        return 0.0
    if h == 4:
        return -15.0
    return -40.0


def _queue_reward(q: int) -> float:
    return -10.0 if q == 4 else 0.0


def get_data_center_climate_benchmark() -> Benchmark:
    p_c = parametric.symbol("p_c")
    p_e = parametric.symbol("p_e")

    def available_actions(s: bird.BirdState) -> list[bird.BirdAction]:
        return list(_ACTIONS)

    def delta(s: bird.BirdState, a: bird.BirdAction) -> list[tuple[Any, bird.BirdState]]:
        t, h, q = s.T, s.H, s.L
        t_minus, t_plus = _clamp(t - 1, 0, 10), _clamp(t + 1, 0, 10)
        h_minus, h_plus = _clamp(h - 1, 0, 5), _clamp(h + 1, 0, 5)
        q_minus, q_plus = _clamp(q - 1, 0, 4), _clamp(q + 1, 0, 4)

        def state(t_val: int, h_val: int, q_val: int) -> bird.BirdState:
            return bird.BirdState(T=t_val, H=h_val, L=q_val)

        if a == "cool_high":
            return [
                (p_c / 2, state(t_minus, h, q)),
                ((1 - p_c) / 2, state(t_plus, h, q)),
                (p_e / 2, state(t, h, q_minus)),
                ((1 - p_e) / 2, state(t, h_plus, q_plus)),
            ]
        if a == "cool_low":
            return [
                (p_c / 2, state(t_minus, h, q)),
                ((1 - p_c) / 2, state(t, h, q)),
                (p_e / 2, state(t, h, q_minus)),
                ((1 - p_e) / 2, state(t_plus, h, q_plus)),
            ]
        if a == "hold":
            return [
                (p_c / 2, state(t, h, q)),
                ((1 - p_c) / 2, state(t_plus, h, q)),
                (p_e / 2, state(t, h_minus, q_minus)),
                ((1 - p_e) / 2, state(t_plus, h_plus, q_plus)),
            ]
        if a == "heat":
            return [
                (p_c / 2, state(t_plus, h, q)),
                ((1 - p_c) / 2, state(t_minus, h, q)),
                (p_e / 2, state(t, h, q_minus)),
                ((1 - p_e) / 2, state(t_plus, h_plus, q_plus)),
            ]
        if a == "dehumidify":
            return [
                (p_c / 2, state(t, h_minus, q)),
                ((1 - p_c) / 2, state(t, h_plus, q)),
                (p_e / 2, state(t_minus, h, q_minus)),
                ((1 - p_e) / 2, state(t_plus, h_plus, q_plus)),
            ]
        raise ValueError(f"unknown action {a}")

    def labels(s: bird.BirdState) -> str:
        return f"T{s.T}_H{s.H}_L{s.L}"

    model = bird.build_bird(
        delta=delta,
        init=bird.BirdState(T=5, H=2, L=2),
        available_actions=available_actions,
        labels=labels,
        modeltype=ModelType.MDP,
    )

    reward_model = model.new_reward_model("reward")
    state_lookup: dict[tuple[int, int, int], State] = {
        (t, h, q): _find_state(model, f"T{t}_H{h}_L{q}")
        for t in range(11)
        for h in range(6)
        for q in range(5)
    }
    for (t, h, q), state in state_lookup.items():
        base_reward = _temperature_reward(t) + _humidity_reward(h) + _queue_reward(q)
        for action, energy_reward in _ENERGY_REWARD.items():
            _set_action_reward(model, reward_model, state, action, energy_reward + base_reward)

    domain = RectangularRegion({"p_c": (0.5, 0.9), "p_e": (0.1, 0.8)})
    return Benchmark(
        name="data-center-climate",
        model=ParametricArrayMDP.from_stormvogel(model),
        domain=domain,
        discount=0.95,
    )
