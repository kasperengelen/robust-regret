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
from robust_regret.benchmarks._base import Benchmark, IntervalBenchmark
from robust_regret.benchmarks.appendix_b import get_appendix_b_model
from robust_regret.benchmarks.asymmetric_reward import get_asymmetric_reward_model
from robust_regret.benchmarks.coin_toss import get_coin_toss_benchmark
from robust_regret.benchmarks.data_center_climate import get_data_center_climate_benchmark
from robust_regret.benchmarks.registry import (
    get_benchmark,
    get_interval_benchmark,
    is_big_benchmark,
    list_benchmarks,
    list_big_benchmarks,
    list_interval_benchmarks,
)
from robust_regret.benchmarks.risk_recovery_interval import get_risk_recovery_interval_benchmark
from robust_regret.benchmarks.single_coin import get_single_coin
from robust_regret.benchmarks.studying_model import get_studying_model
from robust_regret.benchmarks.three_state_loop import get_three_state_loop_benchmark
from robust_regret.benchmarks.two_state_chain import get_two_state_chain
from robust_regret.benchmarks.uav import get_uav_benchmark

__all__ = [
    "Benchmark",
    "IntervalBenchmark",
    "get_appendix_b_model",
    "get_asymmetric_reward_model",
    "get_benchmark",
    "get_coin_toss_benchmark",
    "get_data_center_climate_benchmark",
    "get_interval_benchmark",
    "get_risk_recovery_interval_benchmark",
    "get_single_coin",
    "get_studying_model",
    "get_three_state_loop_benchmark",
    "get_two_state_chain",
    "get_uav_benchmark",
    "is_big_benchmark",
    "list_benchmarks",
    "list_big_benchmarks",
    "list_interval_benchmarks",
]
