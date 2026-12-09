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
    PORTFOLIO_CLUSTER_STAGE,
    stage_dir,
)
from robust_regret.planning.clustering import cluster_k_policies
from robust_regret.planning.policy_portfolio_synthesis import PortfolioStats
from robust_regret.portfolio_cache import (
    get_merged_candidates_path,
    portfolio_cache_path,
    read_evaluated_candidates,
    write_portfolio,
)
from robust_regret.timing import StageTimer


def portfolio_cluster(benchmark_name: str, k: int, seed: int, sparse: bool = False) -> None:
    portfolio_path = portfolio_cache_path(
        k,
        seed,
        stage_dir(benchmark_name, PORTFOLIO_CLUSTER_STAGE),
    )
    if portfolio_path.exists():
        print(f"portfolio-cluster k={k} seed={seed}: already done ({portfolio_path})")
        return

    candidates_path = get_merged_candidates_path(
        stage_dir(benchmark_name, MERGE_CANDIDATES_STAGE),
    )
    if not candidates_path.exists():
        print(
            f"portfolio-cluster k={k} seed={seed}: "
            f"candidates file not found: {candidates_path}"
        )
        raise FileNotFoundError(
            f"portfolio-cluster k={k} seed={seed}: candidates not found at "
            f"{candidates_path}. Run --stage eval-candidates + --stage merge-candidates first."
        )

    print(f"portfolio-cluster k={k} seed={seed}: clustering and storing at: {portfolio_path}")
    candidates = read_evaluated_candidates(candidates_path)
    with StageTimer(
        stage_dir(benchmark_name, PORTFOLIO_CLUSTER_STAGE), f"cluster_k{k}_seed{seed}"
    ):
        _, portfolio, metrics = cluster_k_policies(
            candidates.performance_matrix, candidates.policies, k, seed
        )
        stats = PortfolioStats(
            num_cells=len(candidates.cells),
            num_candidates=len(candidates.policies),
            inertia=metrics.inertia,
            silhouette=metrics.silhouette,
            calinski_harabasz=metrics.calinski_harabasz,
            davies_bouldin=metrics.davies_bouldin,
            min_cluster_size=metrics.min_cluster_size,
            max_cluster_size=metrics.max_cluster_size,
        )
    write_portfolio(portfolio_path, portfolio, stats)
    print(f"portfolio-cluster k={k} seed={seed}: wrote {portfolio_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    add_sparse_arg(parser)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    portfolio_cluster(args.benchmark, args.k, args.seed, sparse=args.sparse)


if __name__ == "__main__":
    main()
