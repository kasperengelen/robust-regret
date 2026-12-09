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
import math

import numpy as np
import pytest

from robust_regret.benchmarks import (
    get_benchmark,
    get_coin_toss_benchmark,
    get_interval_benchmark,
    get_risk_recovery_interval_benchmark,
    get_single_coin,
    list_benchmarks,
    list_interval_benchmarks,
)
from robust_regret.domain import midpoint as domain_midpoint

_BIG_UAV_SIZES = frozenset({"uav-large", "uav-huge"})


def _count_from_reward(reward: np.ndarray) -> int:
    return math.prod(int(n) for n in np.sum(reward > -np.inf, axis=1))


def test_single_coin_has_two_policies() -> None:
    assert get_single_coin().get_num_policies() == 2


def test_coin_toss_has_eight_policies() -> None:
    assert get_coin_toss_benchmark().get_num_policies() == 8


def test_risk_recovery_interval_count_matches_reward_mask() -> None:
    bench = get_risk_recovery_interval_benchmark()
    assert bench.get_num_policies() == 8
    assert bench.get_num_policies() == _count_from_reward(bench.interval_mdp.reward)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=pytest.mark.big) if n == "data-center-climate" else n
        for n in list_benchmarks()
        if n not in _BIG_UAV_SIZES
    ],
)
def test_parametric_count_consistent_and_positive(name: str) -> None:
    bench = get_benchmark(name)
    count = bench.get_num_policies()
    assert count >= 1
    reward = bench.model.instantiate(domain_midpoint(bench.domain)).reward
    assert count == _count_from_reward(reward)


@pytest.mark.parametrize("name", list_interval_benchmarks())
def test_interval_count_consistent_and_positive(name: str) -> None:
    bench = get_interval_benchmark(name)
    count = bench.get_num_policies()
    assert count >= 1
    assert count == _count_from_reward(bench.interval_mdp.reward)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=pytest.mark.big) if n == "data-center-climate" else n
        for n in list_benchmarks()
        if n not in _BIG_UAV_SIZES
    ],
)
def test_count_is_valuation_independent(name: str) -> None:
    bench = get_benchmark(name)
    rng = np.random.default_rng(0)
    sampled = bench.sample_valuation(rng)
    at_sample = _count_from_reward(bench.model.instantiate(sampled).reward)
    assert bench.get_num_policies() == at_sample
