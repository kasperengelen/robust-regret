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

import pytest

from robust_regret.experiments.config import (
    ExperimentConfig,
    experiment_config_path,
    write_experiment_config,
)
from robust_regret.experiments.portfolio_eval_ucb import portfolio_eval_ucb

_BENCHMARK = "single-coin"
_SEED = 5


def test_stage_raises_for_one_policy_before_it_reads_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="k=1"):
        portfolio_eval_ucb(_BENCHMARK, 1, _SEED)

    assert list(tmp_path.rglob("*")) == []


def test_stage_accepts_two_policies_and_then_needs_the_portfolio_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_experiment_config(
        experiment_config_path(_BENCHMARK),
        ExperimentConfig(
            benchmark_name=_BENCHMARK,
            num_bins=3,
            seeds=(_SEED,),
            portfolio_sizes=(2,),
            regret_num_samples=11,
            ucb_horizon=17,
            ucb_error=0.02,
            ucb_max_steps=1234,
            ucb_num_samples=4,
        ),
    )

    with pytest.raises(FileNotFoundError, match="portfolio not found"):
        portfolio_eval_ucb(_BENCHMARK, 2, _SEED)
