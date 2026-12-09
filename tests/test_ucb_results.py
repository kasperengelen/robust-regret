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

import h5py
import numpy as np

from robust_regret.experiments.results import (
    PortfolioUCBEvalResult,
    read_ucb_result,
    write_ucb_result,
)


def _result() -> PortfolioUCBEvalResult:
    counts = np.array([5, 4, 2, 1])
    regret = np.array([0.5, 0.25, 0.125, 0.0625])
    return PortfolioUCBEvalResult(
        k=3,
        seed=11,
        ucb_num_samples=5,
        ucb_horizon=17,
        ucb_error=0.02,
        ucb_max_steps=987_654,
        total_deployed_correct=2,
        num_iterations_mean=2.5,
        num_iterations_max=4,
        active=counts,
        pulled_correct=counts - 1,
        recommended_correct=counts - 2,
        deployed_at_active=counts - 3,
        pulled_regret_vs_best_sum=regret,
        recommended_regret_vs_best_sum=regret * 2,
        deployed_regret_vs_best_over_active_sum=regret * 3,
        total_deployed_regret_vs_best_sum=0.75,
        pulled_regret_vs_best_sq_sum=regret * 4,
        recommended_regret_vs_best_sq_sum=regret * 5,
        deployed_regret_vs_best_sq_over_active_sum=regret * 6,
        total_deployed_regret_vs_best_sq_sum=0.875,
        pulled_regret_vs_range_sum=regret * 7,
        recommended_regret_vs_range_sum=regret * 8,
        deployed_regret_vs_range_over_active_sum=regret * 9,
        total_deployed_regret_vs_range_sum=1.5,
        pulled_regret_vs_range_sq_sum=regret * 10,
        recommended_regret_vs_range_sq_sum=regret * 11,
        deployed_regret_vs_range_sq_over_active_sum=regret * 12,
        total_deployed_regret_vs_range_sq_sum=1.75,
    )


def test_ucb_result_round_trip_keeps_ucb_max_steps_and_the_other_fields(tmp_path: Path) -> None:
    path = tmp_path / "ucb_eval_k3_seed11.h5"
    expected = _result()

    write_ucb_result(path, expected)
    result = read_ucb_result(path)

    assert result.ucb_max_steps == 987_654
    assert (result.k, result.seed, result.ucb_num_samples) == (3, 11, 5)
    assert (result.ucb_horizon, result.ucb_error) == (17, 0.02)
    assert result.total_deployed_correct == 2
    assert (result.num_iterations_mean, result.num_iterations_max) == (2.5, 4)
    np.testing.assert_array_equal(result.active, expected.active)
    np.testing.assert_array_equal(
        result.deployed_regret_vs_range_sq_over_active_sum,
        expected.deployed_regret_vs_range_sq_over_active_sum,
    )


def test_ucb_result_file_has_the_ucb_max_steps_attribute_and_no_ucb_confidence(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ucb_eval_k3_seed11.h5"

    write_ucb_result(path, _result())

    with h5py.File(path, "r") as file:
        assert int(file.attrs["ucb_max_steps"]) == 987_654
        assert "ucb_confidence" not in file.attrs
