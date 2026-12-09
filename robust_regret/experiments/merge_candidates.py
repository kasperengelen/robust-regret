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

from robust_regret.experiments._cli import add_benchmark_arg, add_sparse_arg
from robust_regret.experiments.config import (
    EVAL_CANDIDATES_STAGE,
    MERGE_CANDIDATES_STAGE,
    SPLIT_CELLS_STAGE,
    stage_dir,
)
from robust_regret.planning.chunked_candidate_eval import merge_evaluated_chunks
from robust_regret.portfolio_cache import (
    get_evaluated_chunk_path,
    get_merged_candidates_path,
    raw_candidates_cache_path,
    read_evaluated_chunk,
    read_raw_candidates,
    write_evaluated_candidates,
)
from robust_regret.timing import StageTimer


def merge_candidates(benchmark_name: str, total_num_chunks: int, sparse: bool = False) -> None:
    merged_path = get_merged_candidates_path(
        stage_dir(benchmark_name, MERGE_CANDIDATES_STAGE),
    )
    if merged_path.exists():
        print(f"merge-candidates: merged candidates already stored at {merged_path}")
        return

    print(f"merge-candidates: not yet stored at: '{merged_path}'. Creating file...")
    raw_candidates_path = raw_candidates_cache_path(
        stage_dir(benchmark_name, SPLIT_CELLS_STAGE),
    )
    if not raw_candidates_path.exists():
        print(f"merge-candidates: raw-candidates file not found: {raw_candidates_path}")
        raise FileNotFoundError(
            f"merge-candidates: raw-candidates not found at {raw_candidates_path}. "
            "Run --stage split-cells first."
        )
    cells_and_candidates = read_raw_candidates(raw_candidates_path)

    chunk_paths = [
        get_evaluated_chunk_path(
            i,
            total_num_chunks,
            stage_dir(benchmark_name, EVAL_CANDIDATES_STAGE),
        )
        for i in range(total_num_chunks)
    ]
    missing = [p for p in chunk_paths if not p.exists()]
    if missing:
        for p in missing:
            print(f"merge-candidates: chunk file not found: {p}")
        raise FileNotFoundError(
            f"merge-candidates: missing {len(missing)}/{total_num_chunks} chunk file(s): "
            f"{missing}. Run --stage eval-candidates for each missing --chunk-index first."
        )

    chunks = [read_evaluated_chunk(p) for p in chunk_paths]
    with StageTimer(stage_dir(benchmark_name, MERGE_CANDIDATES_STAGE), "merge-candidates"):
        candidates = merge_evaluated_chunks(cells_and_candidates, chunks)
    write_evaluated_candidates(merged_path, candidates)
    print(
        f"merge-candidates: wrote {merged_path} "
        f"(num_candidates={len(candidates.policies)})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    add_sparse_arg(parser)
    parser.add_argument("--total-num-chunks", type=int, required=True)
    args = parser.parse_args()

    merge_candidates(args.benchmark, args.total_num_chunks, sparse=args.sparse)


if __name__ == "__main__":
    main()
