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

from robust_regret.benchmarks.registry import does_benchmark_exist
from robust_regret.experiments._cli import add_benchmark_arg
from robust_regret.experiments.config import (
    DEFAULT_UCB_ERROR,
    DEFAULT_UCB_HORIZON,
    DEFAULT_UCB_MAX_STEPS,
    DEFAULT_UCB_NUM_SAMPLES,
    ExperimentConfig,
    experiment_config_path,
    write_experiment_config,
)


def write_config(
    benchmark_name: str,
    num_bins: int,
    seeds: tuple[int, ...],
    portfolio_sizes: tuple[int, ...],
    regret_num_samples: int,
    ucb_horizon: int,
    ucb_error: float,
    ucb_max_steps: int,
    ucb_num_samples: int,
) -> None:
    if not does_benchmark_exist(benchmark_name):
        raise ValueError(f"Unknown benchmark {benchmark_name!r}.")

    config = ExperimentConfig(
        benchmark_name=benchmark_name,
        num_bins=num_bins,
        seeds=seeds,
        portfolio_sizes=portfolio_sizes,
        regret_num_samples=regret_num_samples,
        ucb_horizon=ucb_horizon,
        ucb_error=ucb_error,
        ucb_max_steps=ucb_max_steps,
        ucb_num_samples=ucb_num_samples,
    )
    config_path = experiment_config_path(benchmark_name)
    write_experiment_config(config_path, config)
    print(
        f"set-configuration: wrote {config_path} "
        f"(benchmark_name={benchmark_name}, num_bins={num_bins}, seeds={seeds}, "
        f"portfolio_sizes={portfolio_sizes}, regret_num_samples={regret_num_samples}, "
        f"ucb_horizon={ucb_horizon}, ucb_error={ucb_error}, ucb_max_steps={ucb_max_steps}, "
        f"ucb_num_samples={ucb_num_samples})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    parser.add_argument("--num-bins", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--portfolio-sizes", type=int, nargs="+", required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--ucb-horizon", type=int, default=DEFAULT_UCB_HORIZON)
    parser.add_argument("--ucb-error", type=float, default=DEFAULT_UCB_ERROR)
    parser.add_argument("--ucb-max-steps", type=int, default=DEFAULT_UCB_MAX_STEPS)
    parser.add_argument("--ucb-num-samples", type=int, default=DEFAULT_UCB_NUM_SAMPLES)
    args = parser.parse_args()

    write_config(
        benchmark_name=args.benchmark,
        num_bins=args.num_bins,
        seeds=tuple(args.seeds),
        portfolio_sizes=tuple(args.portfolio_sizes),
        regret_num_samples=args.num_samples,
        ucb_horizon=args.ucb_horizon,
        ucb_error=args.ucb_error,
        ucb_max_steps=args.ucb_max_steps,
        ucb_num_samples=args.ucb_num_samples,
    )


if __name__ == "__main__":
    main()
