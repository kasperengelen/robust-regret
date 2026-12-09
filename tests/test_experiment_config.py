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
import dataclasses
import json
import sys
from pathlib import Path

import pytest

from robust_regret.experiments import list_k_seed_pairs, set_configuration
from robust_regret.experiments.config import (
    ExperimentConfig,
    build_task_grid,
    experiment_config_path,
    read_experiment_config,
    write_experiment_config,
)

_BENCHMARK = "single-coin"


def _config() -> ExperimentConfig:
    return ExperimentConfig(
        benchmark_name=_BENCHMARK,
        num_bins=3,
        seeds=(7, 8),
        portfolio_sizes=(2, 4),
        regret_num_samples=11,
        ucb_horizon=17,
        ucb_error=0.02,
        ucb_max_steps=1234,
        ucb_num_samples=5,
    )


def test_config_round_trip_keeps_ucb_max_steps(tmp_path: Path) -> None:
    path = tmp_path / "configuration.json"

    write_experiment_config(path, _config())

    assert read_experiment_config(path) == _config()


def test_config_file_has_ucb_max_steps_and_no_ucb_confidence(tmp_path: Path) -> None:
    path = tmp_path / "configuration.json"

    write_experiment_config(path, _config())

    data = json.loads(path.read_text())
    assert data["ucb_max_steps"] == 1234
    assert "ucb_confidence" not in data


def test_old_config_file_gets_the_default_ucb_max_steps(tmp_path: Path) -> None:
    path = tmp_path / "configuration.json"
    path.write_text(
        json.dumps(
            {
                "benchmark_name": _BENCHMARK,
                "num_bins": 3,
                "seeds": [7, 8],
                "portfolio_sizes": [2, 4],
                "regret_num_samples": 11,
                "ucb_horizon": 17,
                "ucb_confidence": 0.1,
                "ucb_error": 0.02,
                "ucb_num_samples": 5,
            }
        )
    )

    config = read_experiment_config(path)

    assert config.ucb_max_steps == 1_000_000
    assert config.ucb_error == 0.02


def _run_set_configuration(
    extra_arguments: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "set_configuration",
            "--benchmark",
            _BENCHMARK,
            "--num-bins",
            "3",
            "--seeds",
            "7",
            "--portfolio-sizes",
            "2",
            "--num-samples",
            "11",
            *extra_arguments,
        ],
    )
    set_configuration.main()


def test_set_configuration_flag_sets_ucb_max_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_set_configuration(["--ucb-max-steps", "4321"], tmp_path, monkeypatch)

    assert read_experiment_config(experiment_config_path(_BENCHMARK)).ucb_max_steps == 4321


def test_set_configuration_without_the_flag_uses_the_default_ucb_max_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_set_configuration([], tmp_path, monkeypatch)

    assert read_experiment_config(experiment_config_path(_BENCHMARK)).ucb_max_steps == 1_000_000


def test_set_configuration_rejects_the_removed_ucb_confidence_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit):
        _run_set_configuration(["--ucb-confidence", "0.1"], tmp_path, monkeypatch)


def _write_grid_config(portfolio_sizes: tuple[int, ...], seeds: tuple[int, ...]) -> None:
    config = dataclasses.replace(_config(), portfolio_sizes=portfolio_sizes, seeds=seeds)
    write_experiment_config(experiment_config_path(_BENCHMARK), config)


def test_build_task_grid_with_min_k_drops_the_smaller_pairs_and_keeps_the_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_grid_config(portfolio_sizes=(1, 3, 2), seeds=(7, 4))

    assert build_task_grid(_BENCHMARK, min_k=2) == [(3, 7), (3, 4), (2, 7), (2, 4)]


def test_build_task_grid_without_min_k_returns_every_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_grid_config(portfolio_sizes=(1, 3, 2), seeds=(7, 4))

    assert build_task_grid(_BENCHMARK) == [(1, 7), (1, 4), (3, 7), (3, 4), (2, 7), (2, 4)]


def _run_list_k_seed_pairs(extra_arguments: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv", ["list_k_seed_pairs", "--benchmark", _BENCHMARK, *extra_arguments]
    )
    list_k_seed_pairs.main()


def test_list_k_seed_pairs_with_min_k_prints_no_smaller_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_grid_config(portfolio_sizes=(1, 3, 2), seeds=(7, 4))

    _run_list_k_seed_pairs(["--min-k", "2"], monkeypatch)

    assert capsys.readouterr().out.splitlines() == ["3 7", "3 4", "2 7", "2 4"]


def test_list_k_seed_pairs_without_min_k_prints_every_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_grid_config(portfolio_sizes=(1, 3, 2), seeds=(7, 4))

    _run_list_k_seed_pairs([], monkeypatch)

    assert capsys.readouterr().out.splitlines() == [
        "1 7",
        "1 4",
        "3 7",
        "3 4",
        "2 7",
        "2 4",
    ]
