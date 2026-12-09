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
from robust_regret.domain import split_grid
from robust_regret.experiments.config import (
    DEFAULT_UCB_ERROR,
    DEFAULT_UCB_HORIZON,
    DEFAULT_UCB_MAX_STEPS,
    DEFAULT_UCB_NUM_SAMPLES,
    MERGE_CANDIDATES_STAGE,
    RANKED_PORTFOLIO_STAGE,
    ExperimentConfig,
    experiment_config_path,
    solver_value_tolerance,
    stage_dir,
    write_experiment_config,
)
from robust_regret.experiments.ranked_portfolio import ranked_portfolio
from robust_regret.planning.minimax_single_policy import compute_minimax_single_policy
from robust_regret.planning.policy_portfolio_synthesis import EvaluatedCandidatePolicies
from robust_regret.planning.ranked_portfolio import RankedPortfolio, rank_candidates
from robust_regret.portfolio_cache import (
    get_merged_candidates_path,
    ranked_portfolio_path,
    read_ranked_portfolio,
    write_evaluated_candidates,
    write_ranked_portfolio,
)

_TOLERANCE = 1e-6
_BENCHMARK = "single-coin"


def _policies(num: int) -> list[np.ndarray]:
    return [np.array([i, 0]) for i in range(num)]


def test_rank_candidates_orders_by_worst_case_and_keeps_lower_index_on_a_tie() -> None:
    matrix = np.array(
        [
            [0.5, 0.1],
            [0.2, 0.3],
            [0.4, 0.0],
            [0.3, 0.1],
        ]
    )
    policies = _policies(4)

    ranked = rank_candidates(
        performance_matrix=matrix, policies=policies, num_policies=4, tolerance=_TOLERANCE
    )

    assert ranked.candidate_indices.tolist() == [1, 3, 2, 0]
    assert ranked.worst_case_regret.tolist() == [0.3, 0.3, 0.4, 0.5]
    minimax = compute_minimax_single_policy(matrix, policies)
    assert ranked.candidate_indices[0] == minimax.candidate_index


def test_rank_candidates_skips_and_reports_an_identical_row() -> None:
    matrix = np.array([[0.2, 0.1], [0.3, 0.3], [0.2, 0.1]])

    ranked = rank_candidates(
        performance_matrix=matrix, policies=_policies(3), num_policies=2, tolerance=_TOLERANCE
    )

    assert ranked.candidate_indices.tolist() == [0, 1]
    assert ranked.skipped_duplicates.tolist() == [[2, 0]]
    assert ranked.num_candidates == 3
    assert ranked.num_distinct_candidates == 2
    assert ranked.duplicate_tolerance == _TOLERANCE


def test_rank_candidates_compares_rows_within_the_tolerance() -> None:
    base = np.array([0.2, 0.1])
    matrix = np.stack([base, base + 0.5 * _TOLERANCE, base + 2.0 * _TOLERANCE])

    ranked = rank_candidates(
        performance_matrix=matrix, policies=_policies(3), num_policies=2, tolerance=_TOLERANCE
    )

    assert ranked.candidate_indices.tolist() == [0, 2]
    assert ranked.skipped_duplicates.tolist() == [[1, 0]]


def test_rank_candidates_counts_but_does_not_report_later_duplicates() -> None:
    matrix = np.array([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [0.3, 0.3]])

    ranked = rank_candidates(
        performance_matrix=matrix, policies=_policies(4), num_policies=2, tolerance=_TOLERANCE
    )

    assert ranked.candidate_indices.tolist() == [0, 1]
    assert ranked.skipped_duplicates.shape == (0, 2)
    assert ranked.num_distinct_candidates == 3


def test_rank_candidates_raises_with_too_few_different_candidates() -> None:
    matrix = np.array([[0.1, 0.1], [0.1, 0.1], [0.2, 0.2]])

    with pytest.raises(ValueError, match="K=3 needs 3 different candidates, but there are only 2"):
        rank_candidates(
            performance_matrix=matrix, policies=_policies(3), num_policies=3, tolerance=_TOLERANCE
        )


def test_rank_candidates_returns_the_policies_in_rank_order() -> None:
    matrix = np.array([[0.3, 0.3], [0.1, 0.1], [0.2, 0.2]])
    policies = _policies(3)

    ranked = rank_candidates(
        performance_matrix=matrix, policies=policies, num_policies=3, tolerance=_TOLERANCE
    )

    assert ranked.candidate_indices.tolist() == [1, 2, 0]
    for rank, index in enumerate(ranked.candidate_indices):
        assert np.array_equal(ranked.policies[rank], policies[index])


def test_rank_candidates_raises_when_rows_and_policies_do_not_align() -> None:
    with pytest.raises(ValueError, match="must align 1:1"):
        rank_candidates(
            performance_matrix=np.zeros((2, 2)),
            policies=_policies(3),
            num_policies=1,
            tolerance=_TOLERANCE,
        )


def _assert_same_ranked_portfolio(left: RankedPortfolio, right: RankedPortfolio) -> None:
    assert np.array_equal(left.candidate_indices, right.candidate_indices)
    assert np.array_equal(left.worst_case_regret, right.worst_case_regret)
    assert len(left.policies) == len(right.policies)
    for left_policy, right_policy in zip(left.policies, right.policies, strict=True):
        assert np.array_equal(left_policy, right_policy)
    assert np.array_equal(left.skipped_duplicates, right.skipped_duplicates)
    assert left.skipped_duplicates.shape == right.skipped_duplicates.shape
    assert left.num_candidates == right.num_candidates
    assert left.num_distinct_candidates == right.num_distinct_candidates
    assert left.duplicate_tolerance == right.duplicate_tolerance


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[0.2, 0.1], [0.3, 0.3], [0.2, 0.1]]),
        np.array([[0.2, 0.1], [0.3, 0.3]]),
    ],
)
def test_ranked_portfolio_roundtrip(tmp_path: Path, matrix: np.ndarray) -> None:
    ranked = rank_candidates(
        performance_matrix=matrix,
        policies=_policies(matrix.shape[0]),
        num_policies=2,
        tolerance=_TOLERANCE,
    )
    path = tmp_path / "nested" / "ranked_portfolio.h5"

    write_ranked_portfolio(path, ranked)

    _assert_same_ranked_portfolio(read_ranked_portfolio(path), ranked)


def _write_config(benchmark_name: str, portfolio_sizes: tuple[int, ...]) -> None:
    write_experiment_config(
        experiment_config_path(benchmark_name),
        ExperimentConfig(
            benchmark_name=benchmark_name,
            num_bins=2,
            seeds=(0,),
            portfolio_sizes=portfolio_sizes,
            regret_num_samples=10,
            ucb_horizon=DEFAULT_UCB_HORIZON,
            ucb_error=DEFAULT_UCB_ERROR,
            ucb_max_steps=DEFAULT_UCB_MAX_STEPS,
            ucb_num_samples=DEFAULT_UCB_NUM_SAMPLES,
        ),
    )


def _write_candidates(benchmark_name: str) -> list[np.ndarray]:
    benchmark = get_benchmark(benchmark_name)
    mdp = benchmark.model.instantiate(domain_midpoint(benchmark.domain))
    first = np.zeros(mdp.num_states, dtype=int)
    second = first.copy()
    second[mdp.initial_state] = 1
    policies = [first, second, first.copy()]
    cells = split_grid(benchmark.domain, 2)
    matrix = np.array([[0.2] * len(cells), [0.3] * len(cells), [0.2] * len(cells)])
    write_evaluated_candidates(
        get_merged_candidates_path(stage_dir(benchmark_name, MERGE_CANDIDATES_STAGE)),
        EvaluatedCandidatePolicies(
            cells=cells,
            policies=policies,
            performance_matrix=matrix,
            opt_policy_vals=np.zeros(len(cells)),
        ),
    )
    return policies


def test_stage_ranks_the_candidates_and_reports_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_config(_BENCHMARK, portfolio_sizes=(1, 2))
    policies = _write_candidates(_BENCHMARK)

    ranked_portfolio(_BENCHMARK)

    result_path = ranked_portfolio_path(stage_dir(_BENCHMARK, RANKED_PORTFOLIO_STAGE))
    ranked = read_ranked_portfolio(result_path)
    assert ranked.candidate_indices.tolist() == [0, 1]
    assert ranked.skipped_duplicates.tolist() == [[2, 0]]
    assert ranked.num_candidates == 3
    assert ranked.num_distinct_candidates == 2
    assert ranked.duplicate_tolerance == solver_value_tolerance(get_benchmark(_BENCHMARK).discount)
    assert np.array_equal(ranked.policies[1], policies[1])
    output = capsys.readouterr().out
    assert "rank 1: candidate 0, grid worst-case regret 0.200000" in output
    assert "skipped duplicates (1): candidate 2 = candidate 0" in output

    mtime = result_path.stat().st_mtime_ns
    ranked_portfolio(_BENCHMARK)
    assert result_path.stat().st_mtime_ns == mtime


def test_stage_raises_without_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _write_config(_BENCHMARK, portfolio_sizes=(1, 2))

    with pytest.raises(FileNotFoundError, match="merge-candidates"):
        ranked_portfolio(_BENCHMARK)


def test_stage_raises_with_too_few_different_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_config(_BENCHMARK, portfolio_sizes=(1, 3))
    _write_candidates(_BENCHMARK)

    with pytest.raises(ValueError, match="K=3 needs 3 different candidates"):
        ranked_portfolio(_BENCHMARK)
