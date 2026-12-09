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
    RANKED_EVAL_REGRET_STAGE,
    RANKED_PORTFOLIO_STAGE,
    ExperimentConfig,
    experiment_config_path,
    minimax_regret_result_path,
    ranked_regret_result_path,
    stage_dir,
    write_experiment_config,
)
from robust_regret.experiments.minimax_eval_regret import minimax_eval_regret
from robust_regret.experiments.ranked_eval_regret import ranked_eval_regret
from robust_regret.experiments.results import read_eval_result, read_minimax_eval_result
from robust_regret.planning.minimax_single_policy import MinimaxSinglePolicyResult
from robust_regret.planning.ranked_portfolio import RankedPortfolio
from robust_regret.portfolio_cache import (
    minimax_single_policy_path,
    ranked_portfolio_path,
    write_minimax_single_policy,
    write_ranked_portfolio,
)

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
            portfolio_sizes=(1, 2),
            regret_num_samples=_NUM_SAMPLES,
            ucb_horizon=DEFAULT_UCB_HORIZON,
            ucb_error=DEFAULT_UCB_ERROR,
            ucb_max_steps=DEFAULT_UCB_MAX_STEPS,
            ucb_num_samples=DEFAULT_UCB_NUM_SAMPLES,
        ),
    )


def _write_ranked_portfolio(benchmark_name: str) -> list[np.ndarray]:
    benchmark = get_benchmark(benchmark_name)
    mdp = benchmark.model.instantiate(domain_midpoint(benchmark.domain))
    first = np.zeros(mdp.num_states, dtype=int)
    second = first.copy()
    second[mdp.initial_state] = 1
    write_ranked_portfolio(
        ranked_portfolio_path(stage_dir(benchmark_name, RANKED_PORTFOLIO_STAGE)),
        RankedPortfolio(
            candidate_indices=np.array([3, 5]),
            worst_case_regret=np.array([0.2, 0.3]),
            policies=[first, second],
            skipped_duplicates=np.empty((0, 2), dtype=np.int64),
            num_candidates=6,
            num_distinct_candidates=2,
            duplicate_tolerance=1e-6,
        ),
    )
    return [first, second]


def test_stage_evaluates_ranked_portfolios_on_the_same_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_config(_BENCHMARK)
    policies = _write_ranked_portfolio(_BENCHMARK)

    ranked_eval_regret(_BENCHMARK, 1, _SEED)
    ranked_eval_regret(_BENCHMARK, 2, _SEED)

    ranked_eval_dir = stage_dir(_BENCHMARK, RANKED_EVAL_REGRET_STAGE)
    k1_path = ranked_regret_result_path(ranked_eval_dir, 1, _SEED)
    k1 = read_eval_result(k1_path)
    k2 = read_eval_result(ranked_regret_result_path(ranked_eval_dir, 2, _SEED))
    assert (k1.k, k1.seed, k2.k, k2.seed) == (1, _SEED, 2, _SEED)
    assert k1.pointwise_regret.shape == (_NUM_SAMPLES,)
    assert np.array_equal(k1.valuations, k2.valuations)
    assert np.all(k2.pointwise_regret <= k1.pointwise_regret)
    assert k1.pointwise_regret.max() > 0.0

    write_minimax_single_policy(
        minimax_single_policy_path(stage_dir(_BENCHMARK, MINIMAX_SINGLE_POLICY_STAGE)),
        MinimaxSinglePolicyResult(
            regret=0.2, candidate_index=3, worst_case_cell_index=0, policy=policies[0]
        ),
    )
    minimax_eval_regret(_BENCHMARK, _SEED)
    minimax_eval = read_minimax_eval_result(
        minimax_regret_result_path(stage_dir(_BENCHMARK, MINIMAX_EVAL_REGRET_STAGE), _SEED)
    )
    assert np.array_equal(k1.valuations, minimax_eval.valuations)
    assert np.array_equal(k1.pointwise_regret, minimax_eval.pointwise_regret)

    mtime = k1_path.stat().st_mtime_ns
    ranked_eval_regret(_BENCHMARK, 1, _SEED)
    assert k1_path.stat().st_mtime_ns == mtime


def test_stage_raises_without_ranked_portfolio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_config(_BENCHMARK)

    with pytest.raises(FileNotFoundError, match="ranked-portfolio"):
        ranked_eval_regret(_BENCHMARK, 1, _SEED)


def test_stage_raises_when_k_exceeds_the_ranked_policies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_config(_BENCHMARK)
    _write_ranked_portfolio(_BENCHMARK)

    with pytest.raises(ValueError, match="has only 2 policies"):
        ranked_eval_regret(_BENCHMARK, 3, _SEED)
