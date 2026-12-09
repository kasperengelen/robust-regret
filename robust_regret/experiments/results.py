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
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass
class PortfolioRegretEvalResult:
    k: int
    seed: int
    pointwise_regret: np.ndarray
    valuations: np.ndarray
    optimal_value: np.ndarray
    portfolio_value: np.ndarray


def write_eval_result(path: Path, result: PortfolioRegretEvalResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.create_dataset("pointwise_regret", data=result.pointwise_regret)
        file.create_dataset("valuations", data=result.valuations)
        file.create_dataset("optimal_value", data=result.optimal_value)
        file.create_dataset("portfolio_value", data=result.portfolio_value)
        file.attrs["k"] = result.k
        file.attrs["seed"] = result.seed


def read_eval_result(path: Path) -> PortfolioRegretEvalResult:
    with h5py.File(path, "r") as file:
        return PortfolioRegretEvalResult(
            k=int(file.attrs["k"]),
            seed=int(file.attrs["seed"]),
            pointwise_regret=file["pointwise_regret"][:],
            valuations=file["valuations"][:],
            optimal_value=file["optimal_value"][:],
            portfolio_value=file["portfolio_value"][:],
        )


@dataclass
class MinimaxRegretEvalResult:
    seed: int
    candidate_index: int
    pointwise_regret: np.ndarray
    valuations: np.ndarray
    optimal_value: np.ndarray
    policy_value: np.ndarray


def write_minimax_eval_result(path: Path, result: MinimaxRegretEvalResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.create_dataset("pointwise_regret", data=result.pointwise_regret)
        file.create_dataset("valuations", data=result.valuations)
        file.create_dataset("optimal_value", data=result.optimal_value)
        file.create_dataset("policy_value", data=result.policy_value)
        file.attrs["seed"] = result.seed
        file.attrs["candidate_index"] = result.candidate_index


def read_minimax_eval_result(path: Path) -> MinimaxRegretEvalResult:
    with h5py.File(path, "r") as file:
        return MinimaxRegretEvalResult(
            seed=int(file.attrs["seed"]),
            candidate_index=int(file.attrs["candidate_index"]),
            pointwise_regret=file["pointwise_regret"][:],
            valuations=file["valuations"][:],
            optimal_value=file["optimal_value"][:],
            policy_value=file["policy_value"][:],
        )


@dataclass
class PortfolioUCBEvalResult:
    k: int
    seed: int
    ucb_num_samples: int
    ucb_horizon: int
    ucb_error: float
    ucb_max_steps: int
    total_deployed_correct: int
    num_iterations_mean: float
    num_iterations_max: int
    active: np.ndarray
    pulled_correct: np.ndarray
    recommended_correct: np.ndarray
    deployed_at_active: np.ndarray
    pulled_regret_vs_best_sum: np.ndarray
    recommended_regret_vs_best_sum: np.ndarray
    deployed_regret_vs_best_over_active_sum: np.ndarray
    total_deployed_regret_vs_best_sum: float
    pulled_regret_vs_best_sq_sum: np.ndarray
    recommended_regret_vs_best_sq_sum: np.ndarray
    deployed_regret_vs_best_sq_over_active_sum: np.ndarray
    total_deployed_regret_vs_best_sq_sum: float
    pulled_regret_vs_range_sum: np.ndarray
    recommended_regret_vs_range_sum: np.ndarray
    deployed_regret_vs_range_over_active_sum: np.ndarray
    total_deployed_regret_vs_range_sum: float
    pulled_regret_vs_range_sq_sum: np.ndarray
    recommended_regret_vs_range_sq_sum: np.ndarray
    deployed_regret_vs_range_sq_over_active_sum: np.ndarray
    total_deployed_regret_vs_range_sq_sum: float


def write_ucb_result(path: Path, result: PortfolioUCBEvalResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.create_dataset("active", data=result.active, compression="gzip")
        file.create_dataset("pulled_correct", data=result.pulled_correct, compression="gzip")
        file.create_dataset(
            "recommended_correct", data=result.recommended_correct, compression="gzip"
        )
        file.create_dataset(
            "deployed_at_active", data=result.deployed_at_active, compression="gzip"
        )
        file.create_dataset(
            "pulled_regret_vs_best_sum",
            data=result.pulled_regret_vs_best_sum,
            compression="gzip",
        )
        file.create_dataset(
            "recommended_regret_vs_best_sum",
            data=result.recommended_regret_vs_best_sum,
            compression="gzip",
        )
        file.create_dataset(
            "deployed_regret_vs_best_over_active_sum",
            data=result.deployed_regret_vs_best_over_active_sum,
            compression="gzip",
        )
        file.create_dataset(
            "pulled_regret_vs_best_sq_sum",
            data=result.pulled_regret_vs_best_sq_sum,
            compression="gzip",
        )
        file.create_dataset(
            "recommended_regret_vs_best_sq_sum",
            data=result.recommended_regret_vs_best_sq_sum,
            compression="gzip",
        )
        file.create_dataset(
            "deployed_regret_vs_best_sq_over_active_sum",
            data=result.deployed_regret_vs_best_sq_over_active_sum,
            compression="gzip",
        )
        file.create_dataset(
            "pulled_regret_vs_range_sum",
            data=result.pulled_regret_vs_range_sum,
            compression="gzip",
        )
        file.create_dataset(
            "recommended_regret_vs_range_sum",
            data=result.recommended_regret_vs_range_sum,
            compression="gzip",
        )
        file.create_dataset(
            "deployed_regret_vs_range_over_active_sum",
            data=result.deployed_regret_vs_range_over_active_sum,
            compression="gzip",
        )
        file.create_dataset(
            "pulled_regret_vs_range_sq_sum",
            data=result.pulled_regret_vs_range_sq_sum,
            compression="gzip",
        )
        file.create_dataset(
            "recommended_regret_vs_range_sq_sum",
            data=result.recommended_regret_vs_range_sq_sum,
            compression="gzip",
        )
        file.create_dataset(
            "deployed_regret_vs_range_sq_over_active_sum",
            data=result.deployed_regret_vs_range_sq_over_active_sum,
            compression="gzip",
        )
        file.attrs["k"] = result.k
        file.attrs["seed"] = result.seed
        file.attrs["ucb_num_samples"] = result.ucb_num_samples
        file.attrs["ucb_horizon"] = result.ucb_horizon
        file.attrs["ucb_error"] = result.ucb_error
        file.attrs["ucb_max_steps"] = result.ucb_max_steps
        file.attrs["total_deployed_correct"] = result.total_deployed_correct
        file.attrs["total_deployed_regret_vs_best_sum"] = result.total_deployed_regret_vs_best_sum
        file.attrs["total_deployed_regret_vs_best_sq_sum"] = (
            result.total_deployed_regret_vs_best_sq_sum
        )
        file.attrs["total_deployed_regret_vs_range_sum"] = result.total_deployed_regret_vs_range_sum
        file.attrs["total_deployed_regret_vs_range_sq_sum"] = (
            result.total_deployed_regret_vs_range_sq_sum
        )
        file.attrs["num_iterations_mean"] = result.num_iterations_mean
        file.attrs["num_iterations_max"] = result.num_iterations_max


def read_ucb_result(path: Path) -> PortfolioUCBEvalResult:
    with h5py.File(path, "r") as file:
        return PortfolioUCBEvalResult(
            k=int(file.attrs["k"]),
            seed=int(file.attrs["seed"]),
            ucb_num_samples=int(file.attrs["ucb_num_samples"]),
            ucb_horizon=int(file.attrs["ucb_horizon"]),
            ucb_error=float(file.attrs["ucb_error"]),
            ucb_max_steps=int(file.attrs["ucb_max_steps"]),
            total_deployed_correct=int(file.attrs["total_deployed_correct"]),
            total_deployed_regret_vs_best_sum=float(
                file.attrs["total_deployed_regret_vs_best_sum"]
            ),
            total_deployed_regret_vs_best_sq_sum=float(
                file.attrs["total_deployed_regret_vs_best_sq_sum"]
            ),
            total_deployed_regret_vs_range_sum=float(
                file.attrs["total_deployed_regret_vs_range_sum"]
            ),
            total_deployed_regret_vs_range_sq_sum=float(
                file.attrs["total_deployed_regret_vs_range_sq_sum"]
            ),
            num_iterations_mean=float(file.attrs["num_iterations_mean"]),
            num_iterations_max=int(file.attrs["num_iterations_max"]),
            active=file["active"][:],
            pulled_correct=file["pulled_correct"][:],
            recommended_correct=file["recommended_correct"][:],
            deployed_at_active=file["deployed_at_active"][:],
            pulled_regret_vs_best_sum=file["pulled_regret_vs_best_sum"][:],
            recommended_regret_vs_best_sum=file["recommended_regret_vs_best_sum"][:],
            deployed_regret_vs_best_over_active_sum=file["deployed_regret_vs_best_over_active_sum"][
                :
            ],
            pulled_regret_vs_best_sq_sum=file["pulled_regret_vs_best_sq_sum"][:],
            recommended_regret_vs_best_sq_sum=file["recommended_regret_vs_best_sq_sum"][:],
            deployed_regret_vs_best_sq_over_active_sum=file[
                "deployed_regret_vs_best_sq_over_active_sum"
            ][:],
            pulled_regret_vs_range_sum=file["pulled_regret_vs_range_sum"][:],
            recommended_regret_vs_range_sum=file["recommended_regret_vs_range_sum"][:],
            deployed_regret_vs_range_over_active_sum=file[
                "deployed_regret_vs_range_over_active_sum"
            ][:],
            pulled_regret_vs_range_sq_sum=file["pulled_regret_vs_range_sq_sum"][:],
            recommended_regret_vs_range_sq_sum=file["recommended_regret_vs_range_sq_sum"][:],
            deployed_regret_vs_range_sq_over_active_sum=file[
                "deployed_regret_vs_range_sq_over_active_sum"
            ][:],
        )
