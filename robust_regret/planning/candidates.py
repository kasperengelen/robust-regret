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

from robust_regret.array_mdp import ParametricArrayMDP, Policy
from robust_regret.domain import Cell, ParameterDomain, midpoint, split_grid
from robust_regret.planning.solvers import classic_value_iter, robust_eval_value_iter
from robust_regret.planning.sparse_solvers import (
    classic_value_iter_sparse,
    robust_eval_value_iter_sparse,
)
from robust_regret.progress import ProgressCallback


@dataclass
class RawCandidatePolicies:
    cells: list[Cell]
    candidate_policies: list[Policy]
    cell_opt_policy_vals: np.ndarray


def get_candidate_policies(
    model: ParametricArrayMDP,
    domain: ParameterDomain,
    num_bins: int,
    discount: float,
    vi_tol: float,
    on_progress: ProgressCallback | None = None,
    sparse: bool = False,
) -> RawCandidatePolicies:
    cells = split_grid(domain, num_bins)
    policies: list[Policy] = []
    opt_policy_vals = np.zeros(len(cells))

    for c, cell in enumerate(cells):
        if sparse:
            sparse_mdp = model.instantiate_sparse(midpoint(cell))
            policy, values = classic_value_iter_sparse(sparse_mdp, discount, vi_tol)
            initial_state = sparse_mdp.initial_state
        else:
            mdp = model.instantiate(midpoint(cell))
            policy, values = classic_value_iter(mdp, discount, vi_tol)
            initial_state = mdp.initial_state
        policies.append(policy)
        opt_policy_vals[c] = values[initial_state]
        if on_progress is not None:
            on_progress(c + 1, len(cells))

    return RawCandidatePolicies(
        cells=cells,
        candidate_policies=policies,
        cell_opt_policy_vals=opt_policy_vals,
    )


def evaluate_candidate_policies_subset(
    model: ParametricArrayMDP,
    candidate_policies: list[Policy],
    cells: list[Cell],
    cell_indices: list[int],
    opt_policy_vals: np.ndarray,
    use_regret: bool,
    discount: float,
    tol: float,
    on_progress: ProgressCallback | None = None,
    sparse: bool = False,
) -> np.ndarray:
    num_policies = len(candidate_policies)
    columns = np.zeros((num_policies, len(cell_indices)))

    for col, c_prime in enumerate(cell_indices):
        if sparse:
            interval_mdp_sparse = model.instantiate_sparse_interval(cells[c_prime])
            for c, policy in enumerate(candidate_policies):
                r_val = robust_eval_value_iter_sparse(interval_mdp_sparse, policy, discount, tol)
                columns[c, col] = opt_policy_vals[c_prime] - r_val if use_regret else r_val
        else:
            interval_mdp = model.instantiate_interval(cells[c_prime])
            for c, policy in enumerate(candidate_policies):
                r_val = robust_eval_value_iter(interval_mdp, policy, discount, tol)
                columns[c, col] = opt_policy_vals[c_prime] - r_val if use_regret else r_val
        if on_progress is not None:
            on_progress(col + 1, len(cell_indices))

    return columns
