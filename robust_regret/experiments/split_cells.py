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

from robust_regret.benchmarks import get_benchmark
from robust_regret.experiments._cli import add_benchmark_arg, add_sparse_arg
from robust_regret.experiments.config import (
    MERGE_CANDIDATES_STAGE,
    SPLIT_CELLS_STAGE,
    VI_TOLERANCE,
    experiment_config_path,
    read_experiment_config,
    stage_dir,
)
from robust_regret.planning.candidates import get_candidate_policies
from robust_regret.portfolio_cache import (
    get_merged_candidates_path,
    raw_candidates_cache_path,
    write_raw_candidates,
)
from robust_regret.progress import FileProgressReporter, worker_progress_path
from robust_regret.timing import StageTimer


def split_cells(benchmark_name: str, sparse: bool = False) -> None:
    config = read_experiment_config(experiment_config_path(benchmark_name))

    candidates_path = get_merged_candidates_path(
        stage_dir(benchmark_name, MERGE_CANDIDATES_STAGE),
    )
    if candidates_path.exists():
        print(f"split-cells: already done (merged candidates cache at {candidates_path})")
        return

    raw_candidates_path = raw_candidates_cache_path(
        stage_dir(benchmark_name, SPLIT_CELLS_STAGE),
    )
    if raw_candidates_path.exists():
        print(f"split-cells: already done ({raw_candidates_path})")
        return

    benchmark = get_benchmark(benchmark_name)

    print(f"split-cells: raw-candidates cache file not found: {raw_candidates_path}")
    print("split-cells: building...")
    reporter = FileProgressReporter(
        worker_progress_path(stage_dir(benchmark_name, SPLIT_CELLS_STAGE), "split-cells")
    )
    try:
        with StageTimer(stage_dir(benchmark_name, SPLIT_CELLS_STAGE), "split-cells"):
            raw_candidates = get_candidate_policies(
                benchmark.model,
                benchmark.domain,
                config.num_bins,
                benchmark.discount,
                VI_TOLERANCE,
                on_progress=reporter,
                sparse=sparse,
            )
        write_raw_candidates(raw_candidates_path, raw_candidates)
    finally:
        reporter.cleanup()
    print(
        f"split-cells: wrote {raw_candidates_path} "
        f"(num_candidates={len(raw_candidates.candidate_policies)})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    add_sparse_arg(parser)
    args = parser.parse_args()

    split_cells(args.benchmark, sparse=args.sparse)


if __name__ == "__main__":
    main()
