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
    PORTFOLIO_CLUSTER_STAGE,
    PORTFOLIO_EVAL_UCB_STAGE,
    UCB_MIN_PORTFOLIO_SIZE,
    experiment_config_path,
    read_experiment_config,
    stage_dir,
    ucb_result_path,
)
from robust_regret.experiments.results import PortfolioUCBEvalResult, write_ucb_result
from robust_regret.portfolio_cache import portfolio_cache_path, read_portfolio
from robust_regret.portfolio_evaluation.ucb_evaluation import ucb_portfolio_evaluation
from robust_regret.progress import FileProgressReporter, worker_progress_path
from robust_regret.timing import StageTimer


def portfolio_eval_ucb(benchmark_name: str, k: int, seed: int, sparse: bool = False) -> None:
    if k < UCB_MIN_PORTFOLIO_SIZE:
        raise ValueError(
            f"portfolio-eval-ucb k={k} seed={seed}: UCB needs a portfolio of at least "
            f"{UCB_MIN_PORTFOLIO_SIZE} policies."
        )
    config = read_experiment_config(experiment_config_path(benchmark_name))
    result_path = ucb_result_path(stage_dir(benchmark_name, PORTFOLIO_EVAL_UCB_STAGE), k, seed)
    if result_path.exists():
        print(f"portfolio-eval-ucb k={k} seed={seed}: already done ({result_path})")
        return

    portfolio_path = portfolio_cache_path(
        k,
        seed,
        stage_dir(benchmark_name, PORTFOLIO_CLUSTER_STAGE),
    )
    if not portfolio_path.exists():
        print(f"portfolio-eval-ucb k={k} seed={seed}: portfolio file not found: {portfolio_path}")
        raise FileNotFoundError(
            f"portfolio-eval-ucb k={k} seed={seed}: portfolio not found at "
            f"{portfolio_path}. Run --stage portfolio-cluster --k {k} --seed {seed} first."
        )

    print(f"portfolio-eval-ucb k={k} seed={seed}: evaluating and storing at: {result_path}")
    portfolio, _stats = read_portfolio(portfolio_path)
    benchmark = get_benchmark(benchmark_name)

    ucb_stage_dir = stage_dir(benchmark_name, PORTFOLIO_EVAL_UCB_STAGE)
    worker_id = f"ucb_k{k}_seed{seed}"
    reporter = FileProgressReporter(worker_progress_path(ucb_stage_dir, worker_id))
    try:
        with StageTimer(ucb_stage_dir, worker_id):
            counters = ucb_portfolio_evaluation(
                benchmark=benchmark,
                portfolio=portfolio,
                seed=seed,
                num_samples=config.ucb_num_samples,
                horizon=config.ucb_horizon,
                discount=benchmark.discount,
                ucb_error=config.ucb_error,
                ucb_max_steps=config.ucb_max_steps,
                on_progress=reporter,
                sparse=sparse,
            )

        result = PortfolioUCBEvalResult(
            k=k,
            seed=seed,
            ucb_num_samples=counters.num_samples,
            ucb_horizon=config.ucb_horizon,
            ucb_error=config.ucb_error,
            ucb_max_steps=config.ucb_max_steps,
            total_deployed_correct=counters.total_deployed_correct,
            total_deployed_regret_vs_best_sum=counters.total_deployed_regret_vs_best_sum,
            total_deployed_regret_vs_best_sq_sum=counters.total_deployed_regret_vs_best_sq_sum,
            total_deployed_regret_vs_range_sum=counters.total_deployed_regret_vs_range_sum,
            total_deployed_regret_vs_range_sq_sum=(counters.total_deployed_regret_vs_range_sq_sum),
            num_iterations_mean=counters.num_iterations_mean,
            num_iterations_max=counters.num_iterations_max,
            active=counters.active,
            pulled_correct=counters.pulled_correct,
            recommended_correct=counters.recommended_correct,
            deployed_at_active=counters.deployed_at_active,
            pulled_regret_vs_best_sum=counters.pulled_regret_vs_best_sum,
            recommended_regret_vs_best_sum=counters.recommended_regret_vs_best_sum,
            deployed_regret_vs_best_over_active_sum=(
                counters.deployed_regret_vs_best_over_active_sum
            ),
            pulled_regret_vs_best_sq_sum=counters.pulled_regret_vs_best_sq_sum,
            recommended_regret_vs_best_sq_sum=counters.recommended_regret_vs_best_sq_sum,
            deployed_regret_vs_best_sq_over_active_sum=(
                counters.deployed_regret_vs_best_sq_over_active_sum
            ),
            pulled_regret_vs_range_sum=counters.pulled_regret_vs_range_sum,
            recommended_regret_vs_range_sum=counters.recommended_regret_vs_range_sum,
            deployed_regret_vs_range_over_active_sum=(
                counters.deployed_regret_vs_range_over_active_sum
            ),
            pulled_regret_vs_range_sq_sum=counters.pulled_regret_vs_range_sq_sum,
            recommended_regret_vs_range_sq_sum=counters.recommended_regret_vs_range_sq_sum,
            deployed_regret_vs_range_sq_over_active_sum=(
                counters.deployed_regret_vs_range_sq_over_active_sum
            ),
        )
        write_ucb_result(result_path, result)
    finally:
        reporter.cleanup()
    print(
        f"portfolio-eval-ucb k={k} seed={seed}: wrote {result_path} "
        f"(ucb_num_samples={result.ucb_num_samples}, "
        f"deployed_correct={result.total_deployed_correct}/{result.ucb_num_samples}, "
        f"iterations_mean={result.num_iterations_mean:.1f}, "
        f"iterations_max={result.num_iterations_max})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    add_sparse_arg(parser)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    portfolio_eval_ucb(args.benchmark, args.k, args.seed, sparse=args.sparse)


if __name__ == "__main__":
    main()
