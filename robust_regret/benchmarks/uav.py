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
from typing import Any

from stormvogel import ModelType, bird, parametric
from stormvogel.parametric.region import RectangularRegion

from robust_regret.array_mdp import AffineParametricArrayMDP
from robust_regret.benchmarks._base import Benchmark
from robust_regret.benchmarks._rewards import _find_state, _set_action_reward

_ACTIONS = ["E", "W", "N", "S", "UP", "DOWN", "HOVER"]

_ACTION_DELTA: dict[str, tuple[int, int, int]] = {
    "E": (1, 0, 0),
    "W": (-1, 0, 0),
    "N": (0, 1, 0),
    "S": (0, -1, 0),
    "UP": (0, 0, 1),
    "DOWN": (0, 0, -1),
    "HOVER": (0, 0, 0),
}

_VARIANTS = ("base", "v1", "v2")

type Position = tuple[int, int, int]


def _clamp(v: int, lo: int, hi: int) -> int:
    return min(hi, max(lo, v))


def _clip(pos: Position, delta: tuple[int, int, int], bounds: Position) -> Position:
    x, y, z = pos
    dx, dy, dz = delta
    lx, ly, lz = bounds
    return (_clamp(x + dx, 0, lx - 1), _clamp(y + dy, 0, ly - 1), _clamp(z + dz, 0, lz - 1))


@dataclass(frozen=True)
class _Layout:
    Lx: int
    Ly: int
    Lz: int
    variant: str
    yc: int
    wx: int
    x_w: int
    x_p: int
    canopy_x_min: int


def _make_layout(Lx: int, Ly: int, Lz: int, variant: str) -> _Layout:
    yc = Ly // 2
    wx = max(1, Lx // 6)
    return _Layout(
        Lx=Lx,
        Ly=Ly,
        Lz=Lz,
        variant=variant,
        yc=yc,
        wx=wx,
        x_w=Lx // 2 - wx // 2,
        x_p=3 * Lx // 4,
        canopy_x_min=Lx - max(2, Lx // 8),
    )


def _in_slab(layout: _Layout, x: int, y: int, z: int) -> bool:
    return (
        layout.x_w <= x < layout.x_w + layout.wx
        and z <= layout.Lz - 2
        and not (y == layout.yc and z <= 1)
    )


def _in_pillar(layout: _Layout, x: int, y: int, z: int) -> bool:
    return x == layout.x_p and y in (layout.yc, layout.yc + 1) and z <= layout.Lz - 2


def _in_canopy(layout: _Layout, x: int, y: int, z: int) -> bool:
    return z == layout.Lz - 1 and x >= layout.canopy_x_min


def _is_obstacle(layout: _Layout, x: int, y: int, z: int) -> bool:
    return _in_slab(layout, x, y, z) or _in_pillar(layout, x, y, z) or _in_canopy(layout, x, y, z)


def _is_goal(layout: _Layout, x: int, y: int, z: int) -> bool:
    if x != layout.Lx - 1 or z != 0:
        return False
    if layout.variant == "v2":
        return y in (layout.Ly - 3, layout.Ly - 2, layout.Ly - 1)
    return y in (layout.yc - 1, layout.yc, layout.yc + 1)


def _initial_position(layout: _Layout) -> Position:
    return (0, layout.yc, 1)


def _grid_state(x: int, y: int, z: int) -> bird.BirdState:
    return bird.BirdState(kind="grid", x=x, y=y, z=z)


def _redirect(layout: _Layout, pos: Position) -> bird.BirdState:
    x, y, z = pos
    if _is_obstacle(layout, x, y, z):
        return bird.BirdState(kind="Crash")
    if _is_goal(layout, x, y, z):
        return bird.BirdState(kind="Goal")
    return _grid_state(x, y, z)


def _available_actions(s: bird.BirdState) -> list[bird.BirdAction]:
    if s.kind == "grid":
        return list(_ACTIONS)
    if s.kind == "Goal":
        return ["collect"]
    return ["absorb"]


def _delta(
    layout: _Layout, p: Any, q: Any, s: bird.BirdState, a: bird.BirdAction
) -> list[tuple[Any, bird.BirdState]]:
    if s.kind == "Goal":
        return [(1, bird.BirdState(kind="done"))]
    if s.kind != "grid":
        return [(1, s)]

    x, y, z = s.x, s.y, s.z
    bounds = (layout.Lx, layout.Ly, layout.Lz)
    s_int = _clip((x, y, z), _ACTION_DELTA[a], bounds)
    s_wind = _clip((x, y, z), (0, 1, 0), bounds)
    s_drop = (x, y, z - 1) if z > 0 else (x, y, z)

    branches: list[tuple[Any, Position]]
    if layout.variant == "v1" and z == layout.Lz - 1:
        s_wind_up = _clip((x, y, z), (0, 0, 1), bounds)
        branches = [
            (1 - p - q, s_int),
            (p / 2, s_wind),
            (p / 2, s_wind_up),
            (q, s_drop),
        ]
    else:
        branches = [
            (1 - p - q, s_int),
            (p, s_wind),
            (q, s_drop),
        ]

    return [(prob, _redirect(layout, pos)) for prob, pos in branches]


def _labels(s: bird.BirdState) -> str:
    if s.kind == "grid":
        return f"x{s.x}_y{s.y}_z{s.z}"
    return str(s.kind)


def get_uav_benchmark(
    Lx: int = 12,
    Ly: int = 9,
    Lz: int = 4,
    p_max: float = 0.25,
    q_max: float = 0.20,
    variant: str = "base",
    discount: float = 0.99,
    name: str | None = None,
) -> Benchmark:
    if variant not in _VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {_VARIANTS}.")
    if not (0 < p_max and 0 < q_max and p_max + q_max < 1):
        raise ValueError(
            f"Require 0 < p_max, 0 < q_max, and p_max + q_max < 1; "
            f"got p_max={p_max}, q_max={q_max}."
        )
    if Lx < 8 or Ly < 5 or Lz < 3:
        raise ValueError(f"Require Lx>=8, Ly>=5, Lz>=3; got (Lx,Ly,Lz)=({Lx},{Ly},{Lz}).")

    layout = _make_layout(Lx, Ly, Lz, variant)
    x0, y0, z0 = _initial_position(layout)
    assert not _is_obstacle(layout, x0, y0, z0), "initial state must not be an obstacle cell"
    assert not any(
        _is_goal(layout, x, y, 0) and _is_obstacle(layout, x, y, 0)
        for x in range(Lx)
        for y in range(Ly)
    ), "target region must not overlap the obstacle set"

    p = parametric.symbol("p")
    q = parametric.symbol("q")

    def available_actions(s: bird.BirdState) -> list[bird.BirdAction]:
        return _available_actions(s)

    def delta(s: bird.BirdState, a: bird.BirdAction) -> list[tuple[Any, bird.BirdState]]:
        return _delta(layout, p, q, s, a)

    def labels(s: bird.BirdState) -> str:
        return _labels(s)

    model = bird.build_bird(
        delta=delta,
        init=_grid_state(x0, y0, z0),
        available_actions=available_actions,
        labels=labels,
        modeltype=ModelType.MDP,
    )

    reward_model = model.new_reward_model("reward")
    goal_state = _find_state(model, "Goal")
    _set_action_reward(model, reward_model, goal_state, "collect", 1.0)

    domain = RectangularRegion({"p": (0.0, p_max), "q": (0.0, q_max)})
    variant_suffix = "" if variant == "base" else f"-{variant}"
    return Benchmark(
        name=name or f"uav-{Lx}x{Ly}x{Lz}{variant_suffix}",
        model=AffineParametricArrayMDP.from_stormvogel(model),
        domain=domain,
        discount=discount,
    )
