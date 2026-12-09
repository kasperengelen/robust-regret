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
from robust_regret.experiments._cli import add_benchmark_arg
from robust_regret.experiments.config import (
    MERGE_CANDIDATES_STAGE,
    RANKED_PORTFOLIO_STAGE,
    experiment_config_path,
    read_experiment_config,
    solver_value_tolerance,
    stage_dir,
)
from robust_regret.planning.ranked_portfolio import RankedPortfolio, rank_candidates
from robust_regret.portfolio_cache import (
    get_merged_candidates_path,
    ranked_portfolio_path,
    read_evaluated_candidates,
    write_ranked_portfolio,
)
from robust_regret.timing import StageTimer


def ranked_portfolio_report_lines(ranked: RankedPortfolio) -> list[str]:
    lines = [
        "ranked portfolios: the K candidates with the lowest grid worst-case regret "
        "max_c R[pi, c]",
        f"candidates: {ranked.num_candidates}, "
        f"different candidates: {ranked.num_distinct_candidates}, "
        f"duplicate tolerance: {ranked.duplicate_tolerance:.3g}",
    ]
    for rank, (index, worst_case) in enumerate(
        zip(ranked.candidate_indices, ranked.worst_case_regret, strict=True), start=1
    ):
        lines.append(
            f"rank {rank}: candidate {int(index)}, grid worst-case regret {worst_case:.6f}"
        )
    if len(ranked.skipped_duplicates) == 0:
        lines.append("skipped duplicates: none")
    else:
        pairs = ", ".join(
            f"candidate {int(skipped)} = candidate {int(kept)}"
            for skipped, kept in ranked.skipped_duplicates
        )
        lines.append(f"skipped duplicates ({len(ranked.skipped_duplicates)}): {pairs}")
    return lines


def ranked_portfolio(benchmark_name: str) -> None:
    stage_directory = stage_dir(benchmark_name, RANKED_PORTFOLIO_STAGE)
    result_path = ranked_portfolio_path(stage_directory)
    if result_path.exists():
        print(f"ranked-portfolio: already stored at {result_path}")
        return

    candidates_path = get_merged_candidates_path(
        stage_dir(benchmark_name, MERGE_CANDIDATES_STAGE),
    )
    if not candidates_path.exists():
        print(f"ranked-portfolio: candidates file not found: {candidates_path}")
        raise FileNotFoundError(
            f"ranked-portfolio: candidates not found at {candidates_path}. "
            "Run --stage merge-candidates first."
        )

    print(f"ranked-portfolio: not yet stored at: '{result_path}'. Computing...")
    config = read_experiment_config(experiment_config_path(benchmark_name))
    tolerance = solver_value_tolerance(get_benchmark(benchmark_name).discount)
    candidates = read_evaluated_candidates(candidates_path)
    with StageTimer(stage_directory, "ranked-portfolio"):
        ranked = rank_candidates(
            performance_matrix=candidates.performance_matrix,
            policies=candidates.policies,
            num_policies=max(config.portfolio_sizes),
            tolerance=tolerance,
        )
    write_ranked_portfolio(result_path, ranked)
    print("\n".join(ranked_portfolio_report_lines(ranked)))
    print(f"ranked-portfolio: wrote {result_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    args = parser.parse_args()

    ranked_portfolio(args.benchmark)


if __name__ == "__main__":
    main()
