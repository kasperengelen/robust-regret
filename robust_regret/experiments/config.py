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
import json
from dataclasses import dataclass
from pathlib import Path

USE_REGRET = True
VI_TOLERANCE = 1e-8
RESULTS_ROOT = Path("working_dir/results")


def solver_value_tolerance(discount: float) -> float:
    return 2.0 * VI_TOLERANCE * discount / (1.0 - discount)


DEFAULT_UCB_HORIZON = 100
DEFAULT_UCB_ERROR = 1e-3
DEFAULT_UCB_MAX_STEPS = 1_000_000
DEFAULT_UCB_NUM_SAMPLES = 30
UCB_MIN_PORTFOLIO_SIZE = 2

SPLIT_CELLS_STAGE = "split-cells"
EVAL_CANDIDATES_STAGE = "eval-candidates"
MERGE_CANDIDATES_STAGE = "merge-candidates"
MINIMAX_SINGLE_POLICY_STAGE = "minimax-single-policy"
RANKED_PORTFOLIO_STAGE = "ranked-portfolio"
PORTFOLIO_CLUSTER_STAGE = "portfolio-cluster"
PORTFOLIO_EVAL_REGRET_STAGE = "portfolio-eval-regret"
MINIMAX_EVAL_REGRET_STAGE = "minimax-eval-regret"
RANKED_EVAL_REGRET_STAGE = "ranked-eval-regret"
PORTFOLIO_EVAL_UCB_STAGE = "portfolio-eval-ucb"
UCB_PLOT_STAGE = "ucb-plot"
AGGREGATE_RESULTS_STAGE = "aggregate-results"
TIMINGS_STAGE = "timings"

TIMED_STAGES = (
    SPLIT_CELLS_STAGE,
    EVAL_CANDIDATES_STAGE,
    MERGE_CANDIDATES_STAGE,
    MINIMAX_SINGLE_POLICY_STAGE,
    RANKED_PORTFOLIO_STAGE,
    PORTFOLIO_CLUSTER_STAGE,
    PORTFOLIO_EVAL_REGRET_STAGE,
    MINIMAX_EVAL_REGRET_STAGE,
    RANKED_EVAL_REGRET_STAGE,
    PORTFOLIO_EVAL_UCB_STAGE,
    UCB_PLOT_STAGE,
    AGGREGATE_RESULTS_STAGE,
)


@dataclass(frozen=True)
class ExperimentConfig:
    benchmark_name: str
    num_bins: int
    seeds: tuple[int, ...]
    portfolio_sizes: tuple[int, ...]
    regret_num_samples: int
    ucb_horizon: int
    ucb_error: float
    ucb_max_steps: int
    ucb_num_samples: int


def run_dir(benchmark_name: str) -> Path:
    return RESULTS_ROOT / benchmark_name


def experiment_config_path(benchmark_name: str) -> Path:
    return run_dir(benchmark_name) / "configuration.json"


def stage_dir(benchmark_name: str, stage: str) -> Path:
    return run_dir(benchmark_name) / stage


def write_experiment_config(path: Path, config: ExperimentConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        json.dump(
            {
                "benchmark_name": config.benchmark_name,
                "num_bins": config.num_bins,
                "seeds": list(config.seeds),
                "portfolio_sizes": list(config.portfolio_sizes),
                "regret_num_samples": config.regret_num_samples,
                "ucb_horizon": config.ucb_horizon,
                "ucb_error": config.ucb_error,
                "ucb_max_steps": config.ucb_max_steps,
                "ucb_num_samples": config.ucb_num_samples,
            },
            file,
            indent=2,
        )


def read_experiment_config(path: Path) -> ExperimentConfig:
    if not path.exists():
        print("Error: experiment configuration file does not exist")
    with path.open("r") as file:
        data = json.load(file)
    return ExperimentConfig(
        benchmark_name=data["benchmark_name"],
        num_bins=data["num_bins"],
        seeds=tuple(data["seeds"]),
        portfolio_sizes=tuple(data["portfolio_sizes"]),
        regret_num_samples=data.get("regret_num_samples"),
        ucb_horizon=data.get("ucb_horizon", DEFAULT_UCB_HORIZON),
        ucb_error=data.get("ucb_error", DEFAULT_UCB_ERROR),
        ucb_max_steps=data.get("ucb_max_steps", DEFAULT_UCB_MAX_STEPS),
        ucb_num_samples=data.get("ucb_num_samples", DEFAULT_UCB_NUM_SAMPLES),
    )


def build_task_grid(benchmark_name: str, min_k: int = 1) -> list[tuple[int, int]]:
    config = read_experiment_config(experiment_config_path(benchmark_name))
    return [(k, seed) for k in config.portfolio_sizes if k >= min_k for seed in config.seeds]


def regret_result_path(regret_stage_dir: Path, k: int, seed: int) -> Path:
    return regret_stage_dir / f"regret_eval_k{k}_seed{seed}.h5"


def minimax_regret_result_path(minimax_eval_stage_dir: Path, seed: int) -> Path:
    return minimax_eval_stage_dir / f"minimax_regret_eval_seed{seed}.h5"


def ranked_regret_result_path(ranked_eval_stage_dir: Path, k: int, seed: int) -> Path:
    return ranked_eval_stage_dir / f"ranked_regret_eval_k{k}_seed{seed}.h5"


def ucb_result_path(ucb_stage_dir: Path, k: int, seed: int) -> Path:
    return ucb_stage_dir / f"ucb_eval_k{k}_seed{seed}.h5"
