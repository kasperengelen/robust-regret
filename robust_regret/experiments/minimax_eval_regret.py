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
    MINIMAX_EVAL_REGRET_STAGE,
    MINIMAX_SINGLE_POLICY_STAGE,
    VI_TOLERANCE,
    experiment_config_path,
    minimax_regret_result_path,
    read_experiment_config,
    stage_dir,
)
from robust_regret.experiments.results import MinimaxRegretEvalResult, write_minimax_eval_result
from robust_regret.portfolio_cache import minimax_single_policy_path, read_minimax_single_policy
from robust_regret.portfolio_evaluation.regret_sampling import sample_empirical_regret
from robust_regret.progress import FileProgressReporter, worker_progress_path
from robust_regret.timing import StageTimer


def minimax_eval_regret(benchmark_name: str, seed: int, sparse: bool = False) -> None:
    config = read_experiment_config(experiment_config_path(benchmark_name))
    minimax_eval_stage_dir = stage_dir(benchmark_name, MINIMAX_EVAL_REGRET_STAGE)
    result_path = minimax_regret_result_path(minimax_eval_stage_dir, seed)
    if result_path.exists():
        print(f"minimax-eval-regret seed={seed}: already done ({result_path})")
        return

    minimax_path = minimax_single_policy_path(
        stage_dir(benchmark_name, MINIMAX_SINGLE_POLICY_STAGE),
    )
    if not minimax_path.exists():
        print(f"minimax-eval-regret seed={seed}: minimax file not found: {minimax_path}")
        raise FileNotFoundError(
            f"minimax-eval-regret seed={seed}: minimax single policy not found at "
            f"{minimax_path}. Run --stage minimax-single-policy first."
        )

    print(f"minimax-eval-regret seed={seed}: evaluating and storing at: {result_path}")
    minimax = read_minimax_single_policy(minimax_path)
    benchmark = get_benchmark(benchmark_name)
    model, domain = benchmark.model, benchmark.domain

    worker_id = f"minimax_eval_seed{seed}"
    reporter = FileProgressReporter(worker_progress_path(minimax_eval_stage_dir, worker_id))
    try:
        with StageTimer(minimax_eval_stage_dir, worker_id):
            samples = sample_empirical_regret(
                model=model,
                domain=domain,
                portfolio=[minimax.policy],
                seeds=(seed,),
                num_samples=config.regret_num_samples,
                discount=benchmark.discount,
                vi_tolerance=VI_TOLERANCE,
                on_progress=reporter,
                sparse=sparse,
            )

        result = MinimaxRegretEvalResult(
            seed=seed,
            candidate_index=minimax.candidate_index,
            pointwise_regret=np.array([s.regret for s in samples]),
            valuations=np.array(
                [[s.valuation[name] for name in model.parameter_names] for s in samples]
            ),
            optimal_value=np.array([s.optimal_value for s in samples]),
            policy_value=np.array([s.portfolio_value for s in samples]),
        )
        write_minimax_eval_result(result_path, result)
    finally:
        reporter.cleanup()
    print(f"minimax-eval-regret seed={seed}: wrote {result_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    add_sparse_arg(parser)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    minimax_eval_regret(args.benchmark, args.seed, sparse=args.sparse)


if __name__ == "__main__":
    main()
