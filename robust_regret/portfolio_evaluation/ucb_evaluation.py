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

import numpy as np

from robust_regret.array_mdp import ArrayMDP
from robust_regret.benchmarks import Benchmark
from robust_regret.planning.policy_portfolio_synthesis import PolicyPortfolio
from robust_regret.planning.solvers import classic_policy_eval
from robust_regret.planning.sparse_solvers import classic_policy_eval_sparse
from robust_regret.portfolio_evaluation.generative_model import GenerativeModel
from robust_regret.portfolio_evaluation.ucb import (
    ucb_portfolio_deployment,
)
from robust_regret.progress import ProgressCallback


@dataclass(frozen=True)
class PickupCounters:
    k: int
    seed: int
    num_samples: int
    active: np.ndarray
    pulled_correct: np.ndarray
    recommended_correct: np.ndarray
    deployed_at_active: np.ndarray
    total_deployed_correct: int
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
    num_iterations_mean: float
    num_iterations_max: int


def ucb_portfolio_evaluation(
    benchmark: Benchmark,
    portfolio: PolicyPortfolio,
    seed: int,
    num_samples: int,
    horizon: int,
    discount: float,
    ucb_error: float,
    ucb_max_steps: int,
    on_progress: ProgressCallback | None = None,
    sparse: bool = False,
) -> PickupCounters:
    if discount != benchmark.discount:
        raise ValueError(
            f"The discount must be the discount of the benchmark ({benchmark.discount}), "
            f"got {discount}. The return bounds and the rollouts must use the same discount."
        )
    return_min = benchmark.v_min(horizon=horizon)
    return_max = benchmark.v_max(horizon=horizon)
    if not return_min < return_max:
        raise ValueError(
            f"The value range must not be empty, got V_min = {return_min} and V_max = "
            f"{return_max} for benchmark {benchmark.name!r} with horizon {horizon}. "
            "UCB needs a return range of more than 0."
        )
    error_abs = ucb_error * (return_max - return_min)
    infinite_horizon_range = benchmark.v_max() - benchmark.v_min()
    rng = np.random.default_rng(seed)

    active = np.zeros(0, dtype=int)
    pulled_correct = np.zeros(0, dtype=int)
    recommended_correct = np.zeros(0, dtype=int)
    deployed_at_active = np.zeros(0, dtype=int)
    total_deployed_correct = 0
    pulled_regret_vs_best_sum = np.zeros(0)
    recommended_regret_vs_best_sum = np.zeros(0)
    deployed_regret_vs_best_over_active_sum = np.zeros(0)
    total_deployed_regret_vs_best_sum = 0.0
    pulled_regret_vs_best_sq_sum = np.zeros(0)
    recommended_regret_vs_best_sq_sum = np.zeros(0)
    deployed_regret_vs_best_sq_over_active_sum = np.zeros(0)
    total_deployed_regret_vs_best_sq_sum = 0.0
    pulled_regret_vs_range_sum = np.zeros(0)
    recommended_regret_vs_range_sum = np.zeros(0)
    deployed_regret_vs_range_over_active_sum = np.zeros(0)
    total_deployed_regret_vs_range_sum = 0.0
    pulled_regret_vs_range_sq_sum = np.zeros(0)
    recommended_regret_vs_range_sq_sum = np.zeros(0)
    deployed_regret_vs_range_sq_over_active_sum = np.zeros(0)
    total_deployed_regret_vs_range_sq_sum = 0.0
    iteration_counts: list[int] = []

    for sample_index in range(num_samples):
        valuation = benchmark.sample_valuation(rng)
        if sparse:
            instantiated = benchmark.model.instantiate_sparse(valuation)
            gen = GenerativeModel(instantiated, rng)
            arm_values = np.array(
                [
                    float(
                        classic_policy_eval_sparse(instantiated, policy, discount)[
                            instantiated.initial_state
                        ]
                    )
                    for policy in portfolio
                ]
            )
        else:
            instantiated = benchmark.model.model.get_instantiated_model(valuation)
            gen = GenerativeModel(instantiated, rng)

            mdp_p = ArrayMDP.from_stormvogel(instantiated)
            arm_values = np.array(
                [
                    float(classic_policy_eval(mdp_p, policy, discount)[mdp_p.initial_state])
                    for policy in portfolio
                ]
            )
        best = int(np.argmax(arm_values))

        result = ucb_portfolio_deployment(
            gen=gen,
            portfolio=portfolio,
            horizon=horizon,
            discount=discount,
            return_min=return_min,
            return_max=return_max,
            error=error_abs,
            max_steps=ucb_max_steps,
        )
        iteration_counts.append(result.num_iterations)

        pulled_correct_sample = (result.pulled == best).astype(int)
        recommended_correct_sample = (result.recommended == best).astype(int)

        deployed_correct_sample = int(result.deployed == best)
        total_deployed_correct += deployed_correct_sample

        arm_regret_vs_best = (arm_values[best] - arm_values) / infinite_horizon_range

        pulled_regret_sample = arm_regret_vs_best[result.pulled]

        recommended_regret_sample = arm_regret_vs_best[result.recommended]
        deployed_regret_sample = float(arm_regret_vs_best[result.deployed])
        total_deployed_regret_vs_best_sum += deployed_regret_sample
        total_deployed_regret_vs_best_sq_sum += deployed_regret_sample**2

        value_range = float(arm_values[best] - arm_values.min())
        arm_regret_vs_range = (
            np.zeros_like(arm_values)
            if value_range == 0.0
            else (arm_values[best] - arm_values) / value_range
        )

        pulled_regret_range_sample = arm_regret_vs_range[result.pulled]
        recommended_regret_range_sample = arm_regret_vs_range[result.recommended]
        deployed_regret_range_sample = float(arm_regret_vs_range[result.deployed])
        total_deployed_regret_vs_range_sum += deployed_regret_range_sample
        total_deployed_regret_vs_range_sq_sum += deployed_regret_range_sample**2

        t_s = pulled_correct_sample.shape[0]
        if t_s > active.shape[0]:
            pad = t_s - active.shape[0]
            active = np.concatenate([active, np.zeros(pad, dtype=int)])
            pulled_correct = np.concatenate([pulled_correct, np.zeros(pad, dtype=int)])
            recommended_correct = np.concatenate([recommended_correct, np.zeros(pad, dtype=int)])
            deployed_at_active = np.concatenate([deployed_at_active, np.zeros(pad, dtype=int)])
            pulled_regret_vs_best_sum = np.concatenate([pulled_regret_vs_best_sum, np.zeros(pad)])
            recommended_regret_vs_best_sum = np.concatenate(
                [recommended_regret_vs_best_sum, np.zeros(pad)]
            )
            deployed_regret_vs_best_over_active_sum = np.concatenate(
                [deployed_regret_vs_best_over_active_sum, np.zeros(pad)]
            )
            pulled_regret_vs_best_sq_sum = np.concatenate(
                [pulled_regret_vs_best_sq_sum, np.zeros(pad)]
            )
            recommended_regret_vs_best_sq_sum = np.concatenate(
                [recommended_regret_vs_best_sq_sum, np.zeros(pad)]
            )
            deployed_regret_vs_best_sq_over_active_sum = np.concatenate(
                [deployed_regret_vs_best_sq_over_active_sum, np.zeros(pad)]
            )
            pulled_regret_vs_range_sum = np.concatenate([pulled_regret_vs_range_sum, np.zeros(pad)])
            recommended_regret_vs_range_sum = np.concatenate(
                [recommended_regret_vs_range_sum, np.zeros(pad)]
            )
            deployed_regret_vs_range_over_active_sum = np.concatenate(
                [deployed_regret_vs_range_over_active_sum, np.zeros(pad)]
            )
            pulled_regret_vs_range_sq_sum = np.concatenate(
                [pulled_regret_vs_range_sq_sum, np.zeros(pad)]
            )
            recommended_regret_vs_range_sq_sum = np.concatenate(
                [recommended_regret_vs_range_sq_sum, np.zeros(pad)]
            )
            deployed_regret_vs_range_sq_over_active_sum = np.concatenate(
                [deployed_regret_vs_range_sq_over_active_sum, np.zeros(pad)]
            )

        active[:t_s] += 1
        pulled_correct[:t_s] += pulled_correct_sample
        recommended_correct[:t_s] += recommended_correct_sample
        deployed_at_active[:t_s] += deployed_correct_sample
        pulled_regret_vs_best_sum[:t_s] += pulled_regret_sample
        recommended_regret_vs_best_sum[:t_s] += recommended_regret_sample
        deployed_regret_vs_best_over_active_sum[:t_s] += deployed_regret_sample
        pulled_regret_vs_best_sq_sum[:t_s] += pulled_regret_sample**2
        recommended_regret_vs_best_sq_sum[:t_s] += recommended_regret_sample**2
        deployed_regret_vs_best_sq_over_active_sum[:t_s] += deployed_regret_sample**2
        pulled_regret_vs_range_sum[:t_s] += pulled_regret_range_sample
        recommended_regret_vs_range_sum[:t_s] += recommended_regret_range_sample
        deployed_regret_vs_range_over_active_sum[:t_s] += deployed_regret_range_sample
        pulled_regret_vs_range_sq_sum[:t_s] += pulled_regret_range_sample**2
        recommended_regret_vs_range_sq_sum[:t_s] += recommended_regret_range_sample**2
        deployed_regret_vs_range_sq_over_active_sum[:t_s] += deployed_regret_range_sample**2

        if on_progress is not None:
            on_progress(sample_index + 1, num_samples)

    return PickupCounters(
        k=len(portfolio),
        seed=seed,
        num_samples=num_samples,
        active=active,
        pulled_correct=pulled_correct,
        recommended_correct=recommended_correct,
        deployed_at_active=deployed_at_active,
        total_deployed_correct=total_deployed_correct,
        pulled_regret_vs_best_sum=pulled_regret_vs_best_sum,
        recommended_regret_vs_best_sum=recommended_regret_vs_best_sum,
        deployed_regret_vs_best_over_active_sum=deployed_regret_vs_best_over_active_sum,
        total_deployed_regret_vs_best_sum=total_deployed_regret_vs_best_sum,
        pulled_regret_vs_best_sq_sum=pulled_regret_vs_best_sq_sum,
        recommended_regret_vs_best_sq_sum=recommended_regret_vs_best_sq_sum,
        deployed_regret_vs_best_sq_over_active_sum=deployed_regret_vs_best_sq_over_active_sum,
        total_deployed_regret_vs_best_sq_sum=total_deployed_regret_vs_best_sq_sum,
        pulled_regret_vs_range_sum=pulled_regret_vs_range_sum,
        recommended_regret_vs_range_sum=recommended_regret_vs_range_sum,
        deployed_regret_vs_range_over_active_sum=deployed_regret_vs_range_over_active_sum,
        total_deployed_regret_vs_range_sum=total_deployed_regret_vs_range_sum,
        pulled_regret_vs_range_sq_sum=pulled_regret_vs_range_sq_sum,
        recommended_regret_vs_range_sq_sum=recommended_regret_vs_range_sq_sum,
        deployed_regret_vs_range_sq_over_active_sum=deployed_regret_vs_range_sq_over_active_sum,
        total_deployed_regret_vs_range_sq_sum=total_deployed_regret_vs_range_sq_sum,
        num_iterations_mean=float(np.mean(iteration_counts)) if iteration_counts else 0.0,
        num_iterations_max=int(max(iteration_counts)) if iteration_counts else 0,
    )
