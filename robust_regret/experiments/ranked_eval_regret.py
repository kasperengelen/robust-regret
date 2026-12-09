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
    RANKED_EVAL_REGRET_STAGE,
    RANKED_PORTFOLIO_STAGE,
    VI_TOLERANCE,
    experiment_config_path,
    ranked_regret_result_path,
    read_experiment_config,
    stage_dir,
)
from robust_regret.experiments.results import PortfolioRegretEvalResult, write_eval_result
from robust_regret.portfolio_cache import ranked_portfolio_path, read_ranked_portfolio
from robust_regret.portfolio_evaluation.regret_sampling import sample_empirical_regret
from robust_regret.progress import FileProgressReporter, worker_progress_path
from robust_regret.timing import StageTimer


def ranked_eval_regret(benchmark_name: str, k: int, seed: int, sparse: bool = False) -> None:
    config = read_experiment_config(experiment_config_path(benchmark_name))
    ranked_eval_stage_dir = stage_dir(benchmark_name, RANKED_EVAL_REGRET_STAGE)
    result_path = ranked_regret_result_path(ranked_eval_stage_dir, k, seed)
    if result_path.exists():
        print(f"ranked-eval-regret k={k} seed={seed}: already done ({result_path})")
        return

    ranked_path = ranked_portfolio_path(stage_dir(benchmark_name, RANKED_PORTFOLIO_STAGE))
    if not ranked_path.exists():
        print(
            f"ranked-eval-regret k={k} seed={seed}: "
            f"ranked portfolio file not found: {ranked_path}"
        )
        raise FileNotFoundError(
            f"ranked-eval-regret k={k} seed={seed}: ranked portfolio not found at "
            f"{ranked_path}. Run --stage ranked-portfolio first."
        )
    ranked = read_ranked_portfolio(ranked_path)
    if k > len(ranked.policies):
        raise ValueError(
            f"ranked-eval-regret k={k} seed={seed}: {ranked_path} has only "
            f"{len(ranked.policies)} policies. Run --stage ranked-portfolio again."
        )

    print(f"ranked-eval-regret k={k} seed={seed}: evaluating and storing at: {result_path}")
    benchmark = get_benchmark(benchmark_name)
    model, domain = benchmark.model, benchmark.domain

    worker_id = f"ranked_eval_k{k}_seed{seed}"
    reporter = FileProgressReporter(worker_progress_path(ranked_eval_stage_dir, worker_id))
    try:
        with StageTimer(ranked_eval_stage_dir, worker_id):
            samples = sample_empirical_regret(
                model=model,
                domain=domain,
                portfolio=ranked.policies[:k],
                seeds=(seed,),
                num_samples=config.regret_num_samples,
                discount=benchmark.discount,
                vi_tolerance=VI_TOLERANCE,
                on_progress=reporter,
                sparse=sparse,
            )

        result = PortfolioRegretEvalResult(
            k=k,
            seed=seed,
            pointwise_regret=np.array([s.regret for s in samples]),
            valuations=np.array(
                [[s.valuation[name] for name in model.parameter_names] for s in samples]
            ),
            optimal_value=np.array([s.optimal_value for s in samples]),
            portfolio_value=np.array([s.portfolio_value for s in samples]),
        )
        write_eval_result(result_path, result)
    finally:
        reporter.cleanup()
    print(f"ranked-eval-regret k={k} seed={seed}: wrote {result_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    add_sparse_arg(parser)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    ranked_eval_regret(args.benchmark, args.k, args.seed, sparse=args.sparse)


if __name__ == "__main__":
    main()
