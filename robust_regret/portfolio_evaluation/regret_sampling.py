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

from robust_regret.array_mdp import ParametricArrayMDP
from robust_regret.domain import ParameterDomain
from robust_regret.domain import sample as domain_sample
from robust_regret.planning.policy_portfolio_synthesis import PolicyPortfolio
from robust_regret.planning.solvers import classic_policy_eval, classic_value_iter
from robust_regret.planning.sparse_solvers import (
    classic_policy_eval_sparse,
    classic_value_iter_sparse,
)
from robust_regret.progress import ProgressCallback


@dataclass(frozen=True)
class SampledRegretResult:
    seed: int
    sample_index: int
    valuation: dict[str, float]
    optimal_value: float
    portfolio_value: float
    regret: float


def sample_empirical_regret(
    model: ParametricArrayMDP,
    domain: ParameterDomain,
    portfolio: PolicyPortfolio,
    seeds: tuple[int, ...],
    num_samples: int,
    discount: float,
    vi_tolerance: float,
    on_progress: ProgressCallback | None = None,
    sparse: bool = False,
) -> list[SampledRegretResult]:
    results: list[SampledRegretResult] = []
    total = len(seeds) * num_samples
    done = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for sample_index in range(num_samples):
            valuation = domain_sample(domain, rng)
            if sparse:
                sparse_mdp_p = model.instantiate_sparse(valuation)
                _, values = classic_value_iter_sparse(sparse_mdp_p, discount, vi_tolerance)
                optimal_value = float(values[sparse_mdp_p.initial_state])
                portfolio_value = max(
                    float(
                        classic_policy_eval_sparse(sparse_mdp_p, policy, discount)[
                            sparse_mdp_p.initial_state
                        ]
                    )
                    for policy in portfolio
                )
            else:
                mdp_p = model.instantiate(valuation)
                _, values = classic_value_iter(mdp_p, discount, vi_tolerance)
                optimal_value = float(values[mdp_p.initial_state])
                portfolio_value = max(
                    float(classic_policy_eval(mdp_p, policy, discount)[mdp_p.initial_state])
                    for policy in portfolio
                )
            regret = optimal_value - portfolio_value

            results.append(
                SampledRegretResult(
                    seed=seed,
                    sample_index=sample_index,
                    valuation=valuation,
                    optimal_value=optimal_value,
                    portfolio_value=portfolio_value,
                    regret=regret,
                )
            )
            done += 1
            if on_progress is not None:
                on_progress(done, total)
    return results
