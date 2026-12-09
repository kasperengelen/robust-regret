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
    MERGE_CANDIDATES_STAGE,
    MINIMAX_SINGLE_POLICY_STAGE,
    stage_dir,
)
from robust_regret.planning.minimax_single_policy import compute_minimax_single_policy
from robust_regret.portfolio_cache import (
    get_merged_candidates_path,
    minimax_single_policy_path,
    read_evaluated_candidates,
    write_minimax_single_policy,
)
from robust_regret.timing import StageTimer


def minimax_single_policy(benchmark_name: str, sparse: bool = False) -> None:
    result_path = minimax_single_policy_path(
        stage_dir(benchmark_name, MINIMAX_SINGLE_POLICY_STAGE),
    )
    if result_path.exists():
        print(f"minimax-single-policy: already stored at {result_path}")
        return

    candidates_path = get_merged_candidates_path(
        stage_dir(benchmark_name, MERGE_CANDIDATES_STAGE),
    )
    if not candidates_path.exists():
        print(f"minimax-single-policy: candidates file not found: {candidates_path}")
        raise FileNotFoundError(
            f"minimax-single-policy: candidates not found at {candidates_path}. "
            "Run --stage merge-candidates first."
        )

    print(f"minimax-single-policy: not yet stored at: '{result_path}'. Computing...")
    candidates = read_evaluated_candidates(candidates_path)
    stage_directory = stage_dir(benchmark_name, MINIMAX_SINGLE_POLICY_STAGE)
    with StageTimer(stage_directory, "minimax-single-policy"):
        result = compute_minimax_single_policy(candidates.performance_matrix, candidates.policies)
    write_minimax_single_policy(result_path, result)
    print(
        f"minimax-single-policy: wrote {result_path} "
        f"(regret={result.regret:.6f}, candidate_index={result.candidate_index}, "
        f"worst_case_cell_index={result.worst_case_cell_index})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    add_sparse_arg(parser)
    args = parser.parse_args()

    minimax_single_policy(args.benchmark, sparse=args.sparse)


if __name__ == "__main__":
    main()
