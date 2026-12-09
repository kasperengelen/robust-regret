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
import os
import subprocess
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_experiment.sh"
_STAGE_PREFIX = "run python -m robust_regret.experiments."
_SPARSE_STAGES = {
    "split_cells",
    "eval_candidates",
    "merge_candidates",
    "minimax_single_policy",
    "portfolio_cluster",
    "portfolio_eval_regret",
    "minimax_eval_regret",
    "ranked_eval_regret",
    "portfolio_eval_ucb",
    "aggregate_results",
}
_UV_STUB = """#!/bin/sh
echo "$*" >> "$UV_STUB_LOG"
case "$4" in
    robust_regret.experiments.list_k_seed_pairs) echo "3 7" ;;
    robust_regret.experiments.list_seeds) echo "7" ;;
esac
"""


def _run_script(tmp_path: Path, env: dict[str, str]) -> list[tuple[str, list[str]]]:
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    stub = stub_dir / "uv"
    stub.write_text(data=_UV_STUB)
    stub.chmod(mode=0o755)
    log = tmp_path / "uv.log"

    subprocess.run(
        args=["bash", str(_SCRIPT), "2", "coin-toss"],
        cwd=tmp_path,
        env={"PATH": f"{stub_dir}:{os.environ['PATH']}", "UV_STUB_LOG": str(log), **env},
        check=True,
        capture_output=True,
        timeout=60,
    )

    commands = []
    for line in log.read_text().splitlines():
        stage, *args = line.removeprefix(_STAGE_PREFIX).split()
        commands.append((stage, args))
    return commands


def test_sparse_run_passes_the_option_to_the_ucb_stage(tmp_path: Path) -> None:
    commands = _run_script(tmp_path=tmp_path, env={"SPARSE": "1", "DO_UCB": "1"})

    ucb_args = [args for stage, args in commands if stage == "portfolio_eval_ucb"]
    assert ucb_args
    assert all("--sparse" in args for args in ucb_args)


def test_sparse_run_passes_the_option_to_every_stage_that_takes_it(tmp_path: Path) -> None:
    commands = _run_script(tmp_path=tmp_path, env={"SPARSE": "1"})

    with_option = {stage for stage, args in commands if "--sparse" in args}
    without_option = {stage for stage, args in commands if "--sparse" not in args}
    assert with_option == _SPARSE_STAGES
    assert not without_option & _SPARSE_STAGES


def test_dense_run_passes_the_option_to_no_stage(tmp_path: Path) -> None:
    commands = _run_script(tmp_path=tmp_path, env={})

    assert _SPARSE_STAGES <= {stage for stage, _ in commands}
    assert all("--sparse" not in args for _, args in commands)


def test_disabled_ucb_runs_no_ucb_stage(tmp_path: Path) -> None:
    commands = _run_script(tmp_path=tmp_path, env={"SPARSE": "1", "DO_UCB": "0"})

    stages = {stage for stage, _ in commands}
    assert "aggregate_results" in stages
    assert "portfolio_eval_ucb" not in stages
