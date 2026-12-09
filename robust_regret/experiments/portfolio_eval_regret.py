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

import numpy as np

from robust_regret.benchmarks import get_benchmark
from robust_regret.experiments._cli import add_benchmark_arg, add_sparse_arg
from robust_regret.experiments.config import (
    PORTFOLIO_CLUSTER_STAGE,
    PORTFOLIO_EVAL_REGRET_STAGE,
    VI_TOLERANCE,
    experiment_config_path,
    read_experiment_config,
    regret_result_path,
    stage_dir,
)
from robust_regret.experiments.results import PortfolioRegretEvalResult, write_eval_result
from robust_regret.portfolio_cache import portfolio_cache_path, read_portfolio
from robust_regret.portfolio_evaluation.regret_sampling import sample_empirical_regret
from robust_regret.progress import FileProgressReporter, worker_progress_path
from robust_regret.timing import StageTimer


def portfolio_eval_regret(benchmark_name: str, k: int, seed: int, sparse: bool = False) -> None:
    config = read_experiment_config(experiment_config_path(benchmark_name))
    result_path = regret_result_path(
        stage_dir(benchmark_name, PORTFOLIO_EVAL_REGRET_STAGE), k, seed
    )
    if result_path.exists():
        print(f"portfolio-eval-regret k={k} seed={seed}: already done ({result_path})")
        return

    portfolio_path = portfolio_cache_path(
        k,
        seed,
        stage_dir(benchmark_name, PORTFOLIO_CLUSTER_STAGE),
    )
    if not portfolio_path.exists():
        print(
            f"portfolio-eval-regret k={k} seed={seed}: "
            f"portfolio file not found: {portfolio_path}"
        )
        raise FileNotFoundError(
            f"portfolio-eval-regret k={k} seed={seed}: portfolio not found at "
            f"{portfolio_path}. Run --stage portfolio-cluster --k {k} --seed {seed} first."
        )

    print(f"portfolio-eval-regret k={k} seed={seed}: evaluating and storing at: {result_path}")
    portfolio, _stats = read_portfolio(portfolio_path)
    benchmark = get_benchmark(benchmark_name)
    model, domain = benchmark.model, benchmark.domain

    regret_stage_dir = stage_dir(benchmark_name, PORTFOLIO_EVAL_REGRET_STAGE)
    worker_id = f"eval_k{k}_seed{seed}"
    reporter = FileProgressReporter(worker_progress_path(regret_stage_dir, worker_id))
    try:
        with StageTimer(regret_stage_dir, worker_id):
            samples = sample_empirical_regret(
                model,
                domain,
                portfolio,
                seeds=(seed,),
                num_samples=config.regret_num_samples,
                discount=benchmark.discount,
                vi_tolerance=VI_TOLERANCE,
                on_progress=reporter,
                sparse=sparse,
            )

        pointwise_regret = np.array([s.regret for s in samples])
        result = PortfolioRegretEvalResult(
            k=k,
            seed=seed,
            pointwise_regret=pointwise_regret,
            valuations=np.array(
                [[s.valuation[name] for name in model.parameter_names] for s in samples]
            ),
            optimal_value=np.array([s.optimal_value for s in samples]),
            portfolio_value=np.array([s.portfolio_value for s in samples]),
        )
        write_eval_result(result_path, result)
    finally:
        reporter.cleanup()
    print(f"portfolio-eval-regret k={k} seed={seed}: wrote {result_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    add_sparse_arg(parser)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    portfolio_eval_regret(args.benchmark, args.k, args.seed, sparse=args.sparse)


if __name__ == "__main__":
    main()
