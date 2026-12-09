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
import pytest

from robust_regret.benchmarks import (
    Benchmark,
    IntervalBenchmark,
    get_benchmark,
    get_interval_benchmark,
    is_big_benchmark,
    list_benchmarks,
    list_interval_benchmarks,
)

EXPECTED_PARAMS = {
    "two-state-chain": {"p"},
    "appendix-b": {"p"},
    "single-coin": {"p"},
    "coin-toss": {"p1", "p2", "p3"},
    "data-center-climate": {"p_c", "p_e"},
    "studying-model": {"p_study", "p_no_study"},
    "asymmetric-reward": {"p"},
    "three-state-loop": set(),
    "uav-small": {"p", "q"},
    "uav-medium": {"p", "q"},
    "uav-large": {"p", "q"},
    "uav-huge": {"p", "q"},
}


def test_list_benchmarks_contains_all_twelve_names() -> None:
    assert list_benchmarks() == [
        "appendix-b",
        "asymmetric-reward",
        "coin-toss",
        "data-center-climate",
        "single-coin",
        "studying-model",
        "three-state-loop",
        "two-state-chain",
        "uav-huge",
        "uav-large",
        "uav-medium",
        "uav-small",
    ]


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=pytest.mark.big) if is_big_benchmark(n) else n
        for n in sorted(EXPECTED_PARAMS)
    ],
)
def test_get_benchmark_returns_matching_named_benchmark(name: str) -> None:
    benchmark = get_benchmark(name)
    assert isinstance(benchmark, Benchmark)
    assert benchmark.name == name
    assert set(benchmark.domain.bounds) == EXPECTED_PARAMS[name]


def test_get_benchmark_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown benchmark"):
        get_benchmark("not-a-real-benchmark")


def test_list_interval_benchmarks_contains_risk_recovery() -> None:
    assert list_interval_benchmarks() == ["risk-recovery"]


def test_get_interval_benchmark_returns_matching_named_benchmark() -> None:
    benchmark = get_interval_benchmark("risk-recovery")
    assert isinstance(benchmark, IntervalBenchmark)
    assert benchmark.name == "risk-recovery"
    assert benchmark.interval_mdp.num_states == 4


def test_get_interval_benchmark_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown interval benchmark"):
        get_interval_benchmark("not-a-real-benchmark")
