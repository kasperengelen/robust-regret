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
    EVAL_CANDIDATES_STAGE,
    MERGE_CANDIDATES_STAGE,
    SPLIT_CELLS_STAGE,
    USE_REGRET,
    VI_TOLERANCE,
    stage_dir,
)
from robust_regret.planning.chunked_candidate_eval import eval_candidates_chunk
from robust_regret.portfolio_cache import (
    get_evaluated_chunk_path,
    get_merged_candidates_path,
    raw_candidates_cache_path,
    read_raw_candidates,
    write_evaluated_chunk,
)
from robust_regret.progress import FileProgressReporter, worker_progress_path
from robust_regret.timing import StageTimer


def eval_candidates(
    benchmark_name: str, chunk_index: int, total_num_chunks: int, sparse: bool = False
) -> None:
    candidates_path = get_merged_candidates_path(
        stage_dir(benchmark_name, MERGE_CANDIDATES_STAGE),
    )
    if candidates_path.exists():
        print(
            f"eval-candidates {chunk_index}/{total_num_chunks}: "
            f"already done (merged candidates cache at {candidates_path})"
        )
        return

    evaluated_chunk_path = get_evaluated_chunk_path(
        chunk_index,
        total_num_chunks,
        stage_dir(benchmark_name, EVAL_CANDIDATES_STAGE),
    )
    if evaluated_chunk_path.exists():
        print(
            f"eval-candidates {chunk_index}/{total_num_chunks}: "
            f"already done ({evaluated_chunk_path})"
        )
        return

    raw_candidates_path = raw_candidates_cache_path(
        stage_dir(benchmark_name, SPLIT_CELLS_STAGE),
    )
    if not raw_candidates_path.exists():
        print(
            f"eval-candidates {chunk_index}/{total_num_chunks}: "
            f"constructed-candidates cache file not found: {raw_candidates_path}"
        )
        raise FileNotFoundError(
            f"eval-candidates {chunk_index}/{total_num_chunks}: raw policies "
            f"not found at {raw_candidates_path}. Run --stage split-cells first."
        )
    cells_and_candidates = read_raw_candidates(raw_candidates_path)

    print(
        f"eval-candidates {chunk_index}/{total_num_chunks}: "
        f"chunk cache file not found: {evaluated_chunk_path}"
    )
    print(f"eval-candidates {chunk_index}/{total_num_chunks}: building...")
    benchmark = get_benchmark(benchmark_name)
    reporter = FileProgressReporter(
        worker_progress_path(
            stage_dir(benchmark_name, EVAL_CANDIDATES_STAGE),
            f"chunk_{chunk_index}of{total_num_chunks}",
        )
    )
    worker_id = f"chunk_{chunk_index}of{total_num_chunks}"
    try:
        with StageTimer(stage_dir(benchmark_name, EVAL_CANDIDATES_STAGE), worker_id):
            chunk = eval_candidates_chunk(
                benchmark.model,
                cells_and_candidates.cells,
                cells_and_candidates.candidate_policies,
                cells_and_candidates.cell_opt_policy_vals,
                USE_REGRET,
                benchmark.discount,
                VI_TOLERANCE,
                chunk_index,
                total_num_chunks,
                on_progress=reporter,
                sparse=sparse,
            )
        write_evaluated_chunk(evaluated_chunk_path, chunk)
    finally:
        reporter.cleanup()
    print(
        f"eval-candidates {chunk_index}/{total_num_chunks}: "
        f"wrote {evaluated_chunk_path} ({len(chunk.cell_indices)} cells)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    add_sparse_arg(parser)
    parser.add_argument("--chunk-index", type=int, required=True)
    parser.add_argument("--total-num-chunks", type=int, required=True)
    args = parser.parse_args()

    eval_candidates(args.benchmark, args.chunk_index, args.total_num_chunks, sparse=args.sparse)


if __name__ == "__main__":
    main()
