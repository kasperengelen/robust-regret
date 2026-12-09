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

from robust_regret.planning.minimax_single_policy import (
    MinimaxSinglePolicyResult,
    compute_minimax_single_policy,
)
from robust_regret.portfolio_cache import (
    read_minimax_single_policy,
    write_minimax_single_policy,
)


def test_minimax_picks_the_row_with_the_smallest_worst_case() -> None:
    performance_matrix = np.array(
        [
            [2.0, 1.0],
            [5.0, 5.0],
            [3.0, 0.0],
        ]
    )
    policies = [np.array([0]), np.array([1]), np.array([2])]

    result = compute_minimax_single_policy(performance_matrix, policies)

    assert result.regret == pytest.approx(2.0)
    assert result.candidate_index == 0
    assert result.worst_case_cell_index == 0
    assert np.array_equal(result.policy, policies[0])


def test_minimax_is_not_the_row_with_the_smallest_mean() -> None:
    performance_matrix = np.array(
        [
            [10.0, 0.0, -8.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
        ]
    )
    policies = [np.array([0]), np.array([1]), np.array([2])]

    result = compute_minimax_single_policy(performance_matrix, policies)

    assert result.regret == pytest.approx(2.0)
    assert result.candidate_index == 1


def test_minimax_breaks_ties_by_lowest_index() -> None:
    performance_matrix = np.array(
        [
            [1.0, 4.0, 4.0],
            [5.0, 5.0, 5.0],
            [4.0, 2.0, 4.0],
        ]
    )
    policies = [np.array([0]), np.array([1]), np.array([2])]

    result = compute_minimax_single_policy(performance_matrix, policies)

    assert result.candidate_index == 0
    assert result.worst_case_cell_index == 1


def test_minimax_rejects_empty_matrix() -> None:
    with pytest.raises(ValueError):
        compute_minimax_single_policy(np.empty((0, 3)), [])


def test_minimax_rejects_mismatched_policies_length() -> None:
    performance_matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    policies = [np.array([0])]

    with pytest.raises(ValueError):
        compute_minimax_single_policy(performance_matrix, policies)


def test_minimax_single_policy_cache_roundtrip(tmp_path: Path) -> None:
    result = MinimaxSinglePolicyResult(
        regret=1.25,
        candidate_index=3,
        worst_case_cell_index=7,
        policy=np.array([0, 1, 0, 2]),
    )

    path = tmp_path / "minimax_single_policy.h5"
    write_minimax_single_policy(path, result)
    reloaded = read_minimax_single_policy(path)

    assert reloaded.regret == pytest.approx(result.regret)
    assert reloaded.candidate_index == result.candidate_index
    assert reloaded.worst_case_cell_index == result.worst_case_cell_index
    assert np.array_equal(reloaded.policy, result.policy)
