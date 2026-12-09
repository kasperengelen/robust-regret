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
import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from stormvogel import ModelType, bird, parametric
from stormvogel.parametric.region import RectangularRegion

from robust_regret.array_mdp import AffineParametricArrayMDP, ParametricArrayMDP
from robust_regret.benchmarks import is_big_benchmark
from robust_regret.benchmarks._base import Benchmark
from robust_regret.benchmarks.data_center_climate import get_data_center_climate_benchmark
from robust_regret.benchmarks.uav import get_uav_benchmark
from robust_regret.domain import midpoint

_TINY_UAV: dict[str, int] = {"Lx": 8, "Ly": 5, "Lz": 3}

_BUILDERS: dict[str, Callable[[], Benchmark]] = {
    "uav-base": lambda: get_uav_benchmark(variant="base", **_TINY_UAV),
    "uav-v1": lambda: get_uav_benchmark(variant="v1", **_TINY_UAV),
    "uav-v2": lambda: get_uav_benchmark(variant="v2", **_TINY_UAV),
    "data-center-climate": get_data_center_climate_benchmark,
}

_VALUATION_KINDS: tuple[str, ...] = ("lo", "hi", "mid")


@functools.cache
def _benchmark(key: str) -> Benchmark:
    return _BUILDERS[key]()


def _valuation(domain: RectangularRegion, kind: str) -> dict[str, float]:
    if kind == "lo":
        return {name: lo for name, (lo, _) in domain.bounds.items()}
    if kind == "hi":
        return {name: hi for name, (_, hi) in domain.bounds.items()}
    return midpoint(domain)


def _cases() -> list[Any]:
    return [
        pytest.param(
            key,
            kind,
            id=f"{key}-{kind}",
            marks=[pytest.mark.big] if is_big_benchmark(key) else [],
        )
        for key in _BUILDERS
        for kind in _VALUATION_KINDS
    ]


def _assert_allclose(affine_values: np.ndarray, reference_values: np.ndarray) -> None:
    assert np.allclose(affine_values, reference_values, atol=1e-9, rtol=0)


@pytest.mark.parametrize("bench_key,valuation_kind", _cases())
def test_affine_instantiate_matches_reference(bench_key: str, valuation_kind: str) -> None:
    bench = _benchmark(bench_key)
    valuation = _valuation(bench.domain, valuation_kind)

    reference = ParametricArrayMDP.from_stormvogel(bench.model.model)
    affine = AffineParametricArrayMDP.from_stormvogel(bench.model.model)

    ref_mdp = reference.instantiate(valuation)
    aff_mdp = affine.instantiate(valuation)

    assert aff_mdp.num_states == ref_mdp.num_states
    assert aff_mdp.initial_state == ref_mdp.initial_state
    _assert_allclose(aff_mdp.transition_prob, ref_mdp.transition_prob)
    _assert_allclose(aff_mdp.reward, ref_mdp.reward)
    assert aff_mdp.state_by_label == ref_mdp.state_by_label
    assert aff_mdp.action_by_label == ref_mdp.action_by_label


@pytest.mark.parametrize("bench_key,valuation_kind", _cases())
def test_affine_instantiate_sparse_matches_reference(bench_key: str, valuation_kind: str) -> None:
    bench = _benchmark(bench_key)
    valuation = _valuation(bench.domain, valuation_kind)

    reference = ParametricArrayMDP.from_stormvogel(bench.model.model)
    affine = AffineParametricArrayMDP.from_stormvogel(bench.model.model)

    ref_mdp = reference.instantiate_sparse(valuation)
    aff_mdp = affine.instantiate_sparse(valuation)

    assert aff_mdp.num_states == ref_mdp.num_states
    assert aff_mdp.initial_state == ref_mdp.initial_state
    assert aff_mdp.max_actions == ref_mdp.max_actions
    _assert_allclose(aff_mdp.transition_prob.toarray(), ref_mdp.transition_prob.toarray())
    _assert_allclose(aff_mdp.reward, ref_mdp.reward)
    assert aff_mdp.state_by_label == ref_mdp.state_by_label
    assert aff_mdp.action_by_label == ref_mdp.action_by_label


@pytest.mark.parametrize("bench_key,valuation_kind", _cases())
def test_affine_dense_and_sparse_agree(bench_key: str, valuation_kind: str) -> None:
    bench = _benchmark(bench_key)
    valuation = _valuation(bench.domain, valuation_kind)

    affine = AffineParametricArrayMDP.from_stormvogel(bench.model.model)
    dense = affine.instantiate(valuation)
    sparse = affine.instantiate_sparse(valuation)

    max_actions = dense.reward.shape[1]
    dense_flat = dense.transition_prob.reshape(dense.num_states * max_actions, dense.num_states)

    assert sparse.num_states == dense.num_states
    assert sparse.initial_state == dense.initial_state
    assert sparse.max_actions == max_actions
    assert np.array_equal(sparse.transition_prob.toarray(), dense_flat)
    assert np.array_equal(sparse.reward, dense.reward)
    assert sparse.state_by_label == dense.state_by_label
    assert sparse.action_by_label == dense.action_by_label


def _build_non_affine_model() -> Any:
    p = parametric.symbol("p")
    s0 = bird.BirdState(name="s0")
    s1 = bird.BirdState(name="s1")

    def available_actions(s: bird.BirdState) -> list[bird.BirdAction]:
        return ["a"]

    def delta(s: bird.BirdState, a: bird.BirdAction) -> list[tuple[Any, bird.BirdState]]:
        if s == s0:
            return [(p * p, s0), (1 - p * p, s1)]
        return [(1, s1)]

    def labels(s: bird.BirdState) -> str:
        return str(s.__dict__.get("name", ""))

    return bird.build_bird(
        delta=delta,
        init=s0,
        available_actions=available_actions,
        labels=labels,
        modeltype=ModelType.MDP,
    )


def test_from_stormvogel_rejects_non_affine_transitions() -> None:
    model = _build_non_affine_model()
    with pytest.raises(ValueError, match="affine"):
        AffineParametricArrayMDP.from_stormvogel(model)
