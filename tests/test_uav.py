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
import os
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from stormvogel.parametric.region import to_interval_mdp

from robust_regret.array_mdp import IntervalMDP
from robust_regret.benchmarks import Benchmark, get_benchmark
from robust_regret.benchmarks.uav import _is_goal, _is_obstacle, _make_layout, get_uav_benchmark
from robust_regret.domain import midpoint
from robust_regret.planning import sparse_solvers
from robust_regret.planning.solvers import classic_value_iter

_SMALL: dict[str, int] = {"Lx": 8, "Ly": 5, "Lz": 3}


def test_uav_small_and_uav_medium_registered_with_p_q_domain() -> None:
    for name in ("uav-small", "uav-medium"):
        bench = get_benchmark(name)
        assert bench.name == name
        assert set(bench.domain.bounds) == {"p", "q"}


def test_parameter_names_are_the_same_in_every_process() -> None:
    code = (
        "from robust_regret.benchmarks import get_benchmark; "
        "print(get_benchmark('uav-small').model.parameter_names)"
    )
    outputs = []
    for hash_seed in ("0", "1"):
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(result.stdout.strip().splitlines()[-1])
    assert outputs == ["('p', 'q')", "('p', 'q')"]


@pytest.mark.big
def test_uav_large_solves_via_sparse_path_at_a_size_dense_cannot_hold() -> None:
    bench = get_benchmark("uav-large")
    sparse_mdp = bench.model.instantiate_sparse(midpoint(bench.domain))
    _, values = sparse_solvers.classic_value_iter_sparse(sparse_mdp, bench.discount, tol=1e-9)
    value = values[sparse_mdp.initial_state]
    assert np.isfinite(value)
    assert value > 0.0


@pytest.mark.parametrize("variant", ["base", "v1", "v2"])
def test_affine_transitions_convert_to_interval_mdp_without_error(variant: str) -> None:
    bench = get_uav_benchmark(**_SMALL, variant=variant, name="tmp")
    imdp = to_interval_mdp(bench.model.model, bench.domain)
    interval_mdp = IntervalMDP.from_stormvogel(imdp)
    assert interval_mdp.num_states == bench.model.instantiate({"p": 0.1, "q": 0.05}).num_states


@pytest.mark.parametrize(
    ("p", "q"),
    [(0.0, 0.0), (0.25, 0.0), (0.0, 0.20), (0.25, 0.20), (0.1, 0.05)],
)
def test_every_corner_and_interior_valuation_is_well_defined(p: float, q: float) -> None:
    bench = get_uav_benchmark(**_SMALL, name="tmp")
    array_mdp = bench.model.instantiate({"p": p, "q": q})
    assert array_mdp.num_states > 0


def test_initial_state_and_target_region_avoid_the_obstacle_set() -> None:
    Lx, Ly, Lz = _SMALL["Lx"], _SMALL["Ly"], _SMALL["Lz"]
    for variant in ("base", "v1", "v2"):
        layout = _make_layout(Lx, Ly, Lz, variant)
        yc = Ly // 2
        assert not _is_obstacle(layout, 0, yc, 1)
        assert not any(
            _is_goal(layout, x, y, 0) and _is_obstacle(layout, x, y, 0)
            for x in range(Lx)
            for y in range(Ly)
        )


def test_goal_reachable_from_initial_state_with_zero_hazard() -> None:
    bench = get_uav_benchmark(**_SMALL, name="tmp")
    array_mdp = bench.model.instantiate({"p": 0.0, "q": 0.0})
    goal = array_mdp.state_by_label["Goal"]

    reachable = {array_mdp.initial_state}
    frontier = [array_mdp.initial_state]
    real_action = array_mdp.reward > -np.inf
    while frontier:
        s = frontier.pop()
        for a in np.nonzero(real_action[s])[0]:
            for s_next in np.nonzero(array_mdp.transition_prob[s, a] > 0)[0]:
                s_next = int(s_next)
                if s_next not in reachable:
                    reachable.add(s_next)
                    frontier.append(s_next)
    assert goal in reachable

    _, values = classic_value_iter(array_mdp, discount=bench.discount, tol=1e-9)
    assert values[array_mdp.initial_state] > 0.0


def test_optimal_value_is_non_increasing_in_p_and_q_for_the_base_variant() -> None:
    bench = get_uav_benchmark(**_SMALL, name="tmp")
    p_values = [0.0, 0.1, 0.25]
    q_values = [0.0, 0.1, 0.2]
    value_at = {}
    for p in p_values:
        for q in q_values:
            array_mdp = bench.model.instantiate({"p": p, "q": q})
            _, values = classic_value_iter(array_mdp, discount=bench.discount, tol=1e-9)
            value_at[(p, q)] = values[array_mdp.initial_state]

    for q in q_values:
        row = [value_at[(p, q)] for p in p_values]
        assert row == sorted(row, reverse=True)
    for p in p_values:
        col = [value_at[(p, q)] for q in q_values]
        assert col == sorted(col, reverse=True)


def _max_altitude_on_greedy_path(bench: Benchmark, p: float, q: float) -> int:
    array_mdp = bench.model.instantiate({"p": p, "q": q})
    idx_to_labels: dict[int, list[str]] = {}
    for label, idx in array_mdp.state_by_label.items():
        idx_to_labels.setdefault(idx, []).append(label)

    policy, _ = classic_value_iter(array_mdp, discount=bench.discount, tol=1e-9)
    s = array_mdp.initial_state
    max_z = 0
    visited: set[int] = set()
    for _ in range(4 * array_mdp.num_states):
        if s in visited:
            break
        visited.add(s)
        labels = idx_to_labels.get(s, [])
        if any(label in ("Goal", "Crash", "done") for label in labels):
            break
        for label in labels:
            if label.startswith("x"):
                max_z = max(max_z, int(label.rsplit("_z", 1)[1]))
        a = policy[s]
        s = int(np.argmax(array_mdp.transition_prob[s, a]))
    return max_z


def test_optimal_route_switches_between_low_and_high_altitude_by_corner() -> None:
    bench = get_uav_benchmark(**_SMALL, name="tmp")
    wind_dominant = _max_altitude_on_greedy_path(bench, p=0.25, q=0.0)
    drop_dominant = _max_altitude_on_greedy_path(bench, p=0.0, q=0.20)
    assert wind_dominant > drop_dominant


def test_v2_moves_the_target_region_without_touching_obstacles() -> None:
    Lx, Ly, Lz = _SMALL["Lx"], _SMALL["Ly"], _SMALL["Lz"]
    base_layout = _make_layout(Lx, Ly, Lz, "base")
    v2_layout = _make_layout(Lx, Ly, Lz, "v2")
    cells = [(x, y, 0) for x in range(Lx) for y in range(Ly)]
    base_goals = {c for c in cells if _is_goal(base_layout, *c)}
    v2_goals = {c for c in cells if _is_goal(v2_layout, *c)}
    assert base_goals != v2_goals
    assert not any(_is_obstacle(v2_layout, *c) for c in v2_goals)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"variant": "not-a-variant"}, "variant"),
        ({"p_max": 0.6, "q_max": 0.5}, "p_max"),
        ({"p_max": 0.0}, "p_max"),
        ({"Lx": 4}, "Lx"),
        ({"Ly": 2}, "Ly"),
        ({"Lz": 1}, "Lz"),
    ],
)
def test_get_uav_benchmark_rejects_invalid_arguments(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        get_uav_benchmark(**{**_SMALL, **kwargs}, name="tmp")
