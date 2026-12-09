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
from collections.abc import Callable

from robust_regret.benchmarks._base import Benchmark, IntervalBenchmark
from robust_regret.benchmarks.appendix_b import get_appendix_b_model
from robust_regret.benchmarks.asymmetric_reward import get_asymmetric_reward_model
from robust_regret.benchmarks.coin_toss import get_coin_toss_benchmark
from robust_regret.benchmarks.data_center_climate import get_data_center_climate_benchmark
from robust_regret.benchmarks.risk_recovery_interval import get_risk_recovery_interval_benchmark
from robust_regret.benchmarks.single_coin import get_single_coin
from robust_regret.benchmarks.studying_model import get_studying_model
from robust_regret.benchmarks.three_state_loop import get_three_state_loop_benchmark
from robust_regret.benchmarks.two_state_chain import get_two_state_chain
from robust_regret.benchmarks.uav import get_uav_benchmark

_BENCHMARK_REGISTRY: dict[str, Callable[[], Benchmark]] = {
    "two-state-chain": get_two_state_chain,
    "appendix-b": get_appendix_b_model,
    "single-coin": get_single_coin,
    "coin-toss": get_coin_toss_benchmark,
    "data-center-climate": get_data_center_climate_benchmark,
    "studying-model": get_studying_model,
    "asymmetric-reward": get_asymmetric_reward_model,
    "three-state-loop": get_three_state_loop_benchmark,
    "uav-small": lambda: get_uav_benchmark(Lx=8, Ly=5, Lz=3, name="uav-small"),
    "uav-medium": lambda: get_uav_benchmark(Lx=12, Ly=9, Lz=4, name="uav-medium"),
    "uav-large": lambda: get_uav_benchmark(Lx=24, Ly=15, Lz=6, name="uav-large"),
    "uav-huge": lambda: get_uav_benchmark(Lx=36, Ly=18, Lz=7, name="uav-huge"),
}

_BIG_BENCHMARKS: frozenset[str] = frozenset({"data-center-climate", "uav-large", "uav-huge"})


def does_benchmark_exist(name: str) -> bool:
    return name in _BENCHMARK_REGISTRY


def get_benchmark(name: str) -> Benchmark:
    if name not in _BENCHMARK_REGISTRY:
        raise ValueError(f"Unknown benchmark {name!r}; available: {sorted(_BENCHMARK_REGISTRY)}")
    return _BENCHMARK_REGISTRY[name]()


def list_benchmarks() -> list[str]:
    return sorted(_BENCHMARK_REGISTRY)


def is_big_benchmark(name: str) -> bool:
    return name in _BIG_BENCHMARKS


def list_big_benchmarks() -> list[str]:
    return sorted(_BIG_BENCHMARKS)


_INTERVAL_BENCHMARK_REGISTRY: dict[str, Callable[[], IntervalBenchmark]] = {
    "risk-recovery": get_risk_recovery_interval_benchmark,
}


def get_interval_benchmark(name: str) -> IntervalBenchmark:
    if name not in _INTERVAL_BENCHMARK_REGISTRY:
        raise ValueError(
            f"Unknown interval benchmark {name!r}; "
            f"available: {sorted(_INTERVAL_BENCHMARK_REGISTRY)}"
        )
    return _INTERVAL_BENCHMARK_REGISTRY[name]()


def list_interval_benchmarks() -> list[str]:
    return sorted(_INTERVAL_BENCHMARK_REGISTRY)
