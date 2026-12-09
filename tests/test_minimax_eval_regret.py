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
from pathlib import Path

import numpy as np
import pytest

from robust_regret.benchmarks import get_benchmark
from robust_regret.domain import midpoint as domain_midpoint
from robust_regret.experiments.config import (
    DEFAULT_UCB_ERROR,
    DEFAULT_UCB_HORIZON,
    DEFAULT_UCB_MAX_STEPS,
    DEFAULT_UCB_NUM_SAMPLES,
    MINIMAX_EVAL_REGRET_STAGE,
    MINIMAX_SINGLE_POLICY_STAGE,
    VI_TOLERANCE,
    ExperimentConfig,
    experiment_config_path,
    minimax_regret_result_path,
    stage_dir,
    write_experiment_config,
)
from robust_regret.experiments.minimax_eval_regret import minimax_eval_regret
from robust_regret.experiments.results import (
    MinimaxRegretEvalResult,
    read_minimax_eval_result,
    write_minimax_eval_result,
)
from robust_regret.planning.minimax_single_policy import MinimaxSinglePolicyResult
from robust_regret.portfolio_cache import minimax_single_policy_path, write_minimax_single_policy
from robust_regret.portfolio_evaluation.regret_sampling import sample_empirical_regret

_BENCHMARK = "single-coin"
_SEED = 0
_NUM_SAMPLES = 10


def _write_config(benchmark_name: str) -> None:
    write_experiment_config(
        experiment_config_path(benchmark_name),
        ExperimentConfig(
            benchmark_name=benchmark_name,
            num_bins=2,
            seeds=(_SEED,),
            portfolio_sizes=(1,),
            regret_num_samples=_NUM_SAMPLES,
            ucb_horizon=DEFAULT_UCB_HORIZON,
            ucb_error=DEFAULT_UCB_ERROR,
            ucb_max_steps=DEFAULT_UCB_MAX_STEPS,
            ucb_num_samples=DEFAULT_UCB_NUM_SAMPLES,
        ),
    )


def _two_policies() -> tuple[np.ndarray, np.ndarray]:
    benchmark = get_benchmark(_BENCHMARK)
    mdp = benchmark.model.instantiate(domain_midpoint(benchmark.domain))
    first = np.zeros(mdp.num_states, dtype=int)
    second = first.copy()
    second[mdp.initial_state] = 1
    return first, second


def test_minimax_eval_result_roundtrip(tmp_path: Path) -> None:
    result = MinimaxRegretEvalResult(
        seed=3,
        candidate_index=5,
        pointwise_regret=np.array([0.1, 0.0, 0.4]),
        valuations=np.array([[0.2], [0.5], [0.9]]),
        optimal_value=np.array([1.0, 2.0, 3.0]),
        policy_value=np.array([0.9, 2.0, 2.6]),
    )

    path = tmp_path / "nested" / "minimax_regret_eval_seed3.h5"
    write_minimax_eval_result(path, result)
    reloaded = read_minimax_eval_result(path)

    assert reloaded.seed == result.seed
    assert reloaded.candidate_index == result.candidate_index
    assert np.array_equal(reloaded.pointwise_regret, result.pointwise_regret)
    assert np.array_equal(reloaded.valuations, result.valuations)
    assert np.array_equal(reloaded.optimal_value, result.optimal_value)
    assert np.array_equal(reloaded.policy_value, result.policy_value)


def test_stage_evaluates_minimax_policy_on_the_portfolio_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_config(_BENCHMARK)
    minimax_policy, other_policy = _two_policies()
    write_minimax_single_policy(
        minimax_single_policy_path(stage_dir(_BENCHMARK, MINIMAX_SINGLE_POLICY_STAGE)),
        MinimaxSinglePolicyResult(
            regret=0.0, candidate_index=4, worst_case_cell_index=0, policy=minimax_policy
        ),
    )

    minimax_eval_regret(_BENCHMARK, _SEED)

    result_path = minimax_regret_result_path(
        stage_dir(_BENCHMARK, MINIMAX_EVAL_REGRET_STAGE), _SEED
    )
    assert result_path.exists()
    result = read_minimax_eval_result(result_path)
    assert result.seed == _SEED
    assert result.candidate_index == 4
    assert result.pointwise_regret.shape == (_NUM_SAMPLES,)
    assert np.array_equal(result.pointwise_regret, result.optimal_value - result.policy_value)
    assert result.pointwise_regret.max() > 0.0

    benchmark = get_benchmark(_BENCHMARK)
    portfolio_samples = sample_empirical_regret(
        model=benchmark.model,
        domain=benchmark.domain,
        portfolio=[minimax_policy, other_policy],
        seeds=(_SEED,),
        num_samples=_NUM_SAMPLES,
        discount=benchmark.discount,
        vi_tolerance=VI_TOLERANCE,
    )
    portfolio_valuations = np.array(
        [[s.valuation[name] for name in benchmark.model.parameter_names] for s in portfolio_samples]
    )
    assert np.array_equal(result.valuations, portfolio_valuations)
    portfolio_value = np.array([s.portfolio_value for s in portfolio_samples])
    assert np.all(portfolio_value >= result.policy_value)

    mtime = result_path.stat().st_mtime_ns
    minimax_eval_regret(_BENCHMARK, _SEED)
    assert result_path.stat().st_mtime_ns == mtime


def test_stage_raises_without_minimax_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_config(_BENCHMARK)

    with pytest.raises(FileNotFoundError, match="minimax-single-policy"):
        minimax_eval_regret(_BENCHMARK, _SEED)
