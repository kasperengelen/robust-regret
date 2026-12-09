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
import argparse
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from robust_regret.experiments.config import (
    EVAL_CANDIDATES_STAGE,
    MINIMAX_EVAL_REGRET_STAGE,
    PORTFOLIO_CLUSTER_STAGE,
    PORTFOLIO_EVAL_REGRET_STAGE,
    PORTFOLIO_EVAL_UCB_STAGE,
    RANKED_EVAL_REGRET_STAGE,
    SPLIT_CELLS_STAGE,
    UCB_MIN_PORTFOLIO_SIZE,
    ExperimentConfig,
    build_task_grid,
    experiment_config_path,
    minimax_regret_result_path,
    ranked_regret_result_path,
    read_experiment_config,
    regret_result_path,
    stage_dir,
    ucb_result_path,
)
from robust_regret.planning.chunked_candidate_eval import chunk_cell_indices
from robust_regret.portfolio_cache import (
    get_evaluated_chunk_path,
    portfolio_cache_path,
    raw_candidates_cache_path,
    read_raw_candidates,
)
from robust_regret.progress import read_progress, worker_progress_path

POLL_INTERVAL_S = 1.0


@dataclass
class _Worker:
    label: str
    output_path: Path
    heartbeat_path: Path | None
    total: int | None = None
    done: int = 0


def _refresh(worker: _Worker) -> None:
    if worker.output_path.exists():
        worker.total = worker.total if worker.total is not None else max(worker.done, 1)
        worker.done = worker.total
        return
    if worker.heartbeat_path is not None:
        progress = read_progress(worker.heartbeat_path)
        if progress is not None:
            reported_done, reported_total = progress
            worker.total = reported_total
            worker.done = min(reported_done, reported_total)


class _Display:
    def __init__(self) -> None:
        self._start = time.monotonic()
        self._printed_lines = 0

    def draw(self, rows: list[tuple[str, int, int | None]]) -> None:
        width, height = shutil.get_terminal_size(fallback=(80, 24))
        max_rows = max(height - 1, 1)
        head, tail, omitted = rows, [], 0
        if len(rows) > max_rows:
            keep_head = max(max_rows - 2, 0)
            omitted = len(rows) - keep_head - 1
            head, tail = rows[:keep_head], rows[-1:]

        elapsed = time.monotonic() - self._start

        def render(row: tuple[str, int, int | None]) -> str:
            label, done, total = row
            return tqdm.format_meter(
                n=done, total=total, elapsed=elapsed, ncols=width, prefix=label
            )

        lines = [render(row) for row in head]
        if omitted:
            lines.append(f"... {omitted} more worker(s) not shown (enlarge the terminal) ...")
        lines.extend(render(row) for row in tail)

        parts = []
        if self._printed_lines:
            parts.append(f"\033[{self._printed_lines}A")
        for line in lines:
            parts.append("\r\033[K" + line + "\n")
        extra = self._printed_lines - len(lines)
        if extra > 0:
            for _ in range(extra):
                parts.append("\033[K\n")
            parts.append(f"\033[{extra}A")
        sys.stderr.write("".join(parts))
        sys.stderr.flush()
        self._printed_lines = len(lines)

    def close(self) -> None:
        sys.stderr.write("\n")
        sys.stderr.flush()


def _run(workers: list[_Worker], include_total: bool) -> None:
    display = _Display()
    try:
        while True:
            all_done = True
            for worker in workers:
                _refresh(worker)
                if not worker.output_path.exists():
                    all_done = False

            rows = [(w.label, w.done, w.total) for w in workers]
            if include_total:
                total_done = sum(w.done for w in workers)
                total_total: int | None = None
                if all(w.total is not None for w in workers):
                    total_total = sum(w.total for w in workers if w.total is not None)
                rows.append(("TOTAL", total_done, total_total))
            display.draw(rows)

            if all_done:
                break
            time.sleep(POLL_INTERVAL_S)
    finally:
        display.close()


def _wait_for_file(path: Path, description: str) -> None:
    if path.exists():
        return
    print(f"watch: waiting for {description} ({path})...")
    while not path.exists():
        time.sleep(POLL_INTERVAL_S)


def watch_split_cells(benchmark_name: str, config: ExperimentConfig) -> None:
    output_path = raw_candidates_cache_path(stage_dir(benchmark_name, SPLIT_CELLS_STAGE))
    heartbeat_path = worker_progress_path(
        stage_dir(benchmark_name, SPLIT_CELLS_STAGE), "split-cells"
    )
    worker = _Worker(label="split-cells", output_path=output_path, heartbeat_path=heartbeat_path)
    _run([worker], include_total=False)


def watch_eval_candidates(
    benchmark_name: str, config: ExperimentConfig, total_num_chunks: int
) -> None:
    raw_candidates_path = raw_candidates_cache_path(stage_dir(benchmark_name, SPLIT_CELLS_STAGE))
    _wait_for_file(raw_candidates_path, "split-cells output")
    num_cells = len(read_raw_candidates(raw_candidates_path).candidate_policies)

    eval_stage_dir = stage_dir(benchmark_name, EVAL_CANDIDATES_STAGE)
    workers: list[_Worker] = []
    for i in range(total_num_chunks):
        chunk_total = len(chunk_cell_indices(num_cells, i, total_num_chunks))
        output_path = get_evaluated_chunk_path(i, total_num_chunks, eval_stage_dir)
        heartbeat_path = worker_progress_path(eval_stage_dir, f"chunk_{i}of{total_num_chunks}")
        workers.append(
            _Worker(
                label=f"chunk {i}/{total_num_chunks}",
                output_path=output_path,
                heartbeat_path=heartbeat_path,
                total=chunk_total,
            )
        )

    _run(workers, include_total=True)


def watch_portfolio_cluster(benchmark_name: str, config: ExperimentConfig) -> None:
    tasks = build_task_grid(benchmark_name)
    cluster_stage_dir = stage_dir(benchmark_name, PORTFOLIO_CLUSTER_STAGE)
    output_paths = [portfolio_cache_path(k, seed, cluster_stage_dir) for k, seed in tasks]
    display = _Display()
    try:
        while True:
            done = sum(1 for path in output_paths if path.exists())
            display.draw([("portfolio-cluster", done, len(tasks))])
            if done >= len(tasks):
                break
            time.sleep(POLL_INTERVAL_S)
    finally:
        display.close()


def watch_portfolio_eval_regret(benchmark_name: str, config: ExperimentConfig) -> None:
    tasks = build_task_grid(benchmark_name)
    regret_stage_dir = stage_dir(benchmark_name, PORTFOLIO_EVAL_REGRET_STAGE)
    workers: list[_Worker] = []
    for k, seed in tasks:
        output_path = regret_result_path(regret_stage_dir, k, seed)
        heartbeat_path = worker_progress_path(regret_stage_dir, f"eval_k{k}_seed{seed}")
        workers.append(
            _Worker(
                label=f"k={k} seed={seed}",
                output_path=output_path,
                heartbeat_path=heartbeat_path,
                total=config.regret_num_samples,
            )
        )

    _run(workers, include_total=True)


def watch_ranked_eval_regret(benchmark_name: str, config: ExperimentConfig) -> None:
    tasks = build_task_grid(benchmark_name)
    ranked_eval_stage_dir = stage_dir(benchmark_name, RANKED_EVAL_REGRET_STAGE)
    workers: list[_Worker] = []
    for k, seed in tasks:
        output_path = ranked_regret_result_path(ranked_eval_stage_dir, k, seed)
        heartbeat_path = worker_progress_path(
            ranked_eval_stage_dir, f"ranked_eval_k{k}_seed{seed}"
        )
        workers.append(
            _Worker(
                label=f"k={k} seed={seed}",
                output_path=output_path,
                heartbeat_path=heartbeat_path,
                total=config.regret_num_samples,
            )
        )

    _run(workers, include_total=True)


def watch_minimax_eval_regret(benchmark_name: str, config: ExperimentConfig) -> None:
    minimax_eval_stage_dir = stage_dir(benchmark_name, MINIMAX_EVAL_REGRET_STAGE)
    workers: list[_Worker] = []
    for seed in config.seeds:
        output_path = minimax_regret_result_path(minimax_eval_stage_dir, seed)
        heartbeat_path = worker_progress_path(minimax_eval_stage_dir, f"minimax_eval_seed{seed}")
        workers.append(
            _Worker(
                label=f"seed={seed}",
                output_path=output_path,
                heartbeat_path=heartbeat_path,
                total=config.regret_num_samples,
            )
        )

    _run(workers, include_total=True)


def watch_portfolio_eval_ucb(benchmark_name: str, config: ExperimentConfig) -> None:
    tasks = build_task_grid(benchmark_name, min_k=UCB_MIN_PORTFOLIO_SIZE)
    ucb_stage_dir = stage_dir(benchmark_name, PORTFOLIO_EVAL_UCB_STAGE)
    workers: list[_Worker] = []
    for k, seed in tasks:
        output_path = ucb_result_path(ucb_stage_dir, k, seed)
        heartbeat_path = worker_progress_path(ucb_stage_dir, f"ucb_k{k}_seed{seed}")
        workers.append(
            _Worker(
                label=f"k={k} seed={seed}",
                output_path=output_path,
                heartbeat_path=heartbeat_path,
                total=config.ucb_num_samples,
            )
        )

    _run(workers, include_total=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=[
            "split-cells",
            "eval-candidates",
            "portfolio-cluster",
            "portfolio-eval-regret",
            "minimax-eval-regret",
            "ranked-eval-regret",
            "portfolio-eval-ucb",
        ],
        required=True,
        help="Which stage's workers to watch.",
    )
    parser.add_argument(
        "--benchmark", type=str, required=True, help="pMDP benchmark name of the run to watch."
    )
    parser.add_argument(
        "--total-num-chunks",
        type=int,
        default=None,
        help="Required for --stage eval-candidates; must match the value the "
        "eval-candidates workers themselves were launched with.",
    )
    args = parser.parse_args()

    config = read_experiment_config(experiment_config_path(args.benchmark))

    if args.stage == "split-cells":
        watch_split_cells(args.benchmark, config)
    elif args.stage == "eval-candidates":
        if args.total_num_chunks is None:
            parser.error("--stage eval-candidates requires --total-num-chunks")
        watch_eval_candidates(args.benchmark, config, args.total_num_chunks)
    elif args.stage == "portfolio-cluster":
        watch_portfolio_cluster(args.benchmark, config)
    elif args.stage == "portfolio-eval-regret":
        watch_portfolio_eval_regret(args.benchmark, config)
    elif args.stage == "minimax-eval-regret":
        watch_minimax_eval_regret(args.benchmark, config)
    elif args.stage == "ranked-eval-regret":
        watch_ranked_eval_regret(args.benchmark, config)
    elif args.stage == "portfolio-eval-ucb":
        watch_portfolio_eval_ucb(args.benchmark, config)


if __name__ == "__main__":
    main()
