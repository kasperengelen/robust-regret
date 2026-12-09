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
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres

from robust_regret.array_mdp import Policy
from robust_regret.sparse_array_mdp import SparseArrayMDP, SparseIntervalMDP

_POLICY_EVAL_TOL = 1e-10
_POLICY_EVAL_MAX_ITER = 100_000


def _select_policy_rows(mdp_matrix: csr_matrix, max_actions: int, policy: Policy) -> csr_matrix:
    row_indices = np.arange(len(policy)) * max_actions + policy
    return mdp_matrix[row_indices]


def _q_values(mdp: SparseArrayMDP, discount: float, values: np.ndarray) -> np.ndarray:
    flat = mdp.transition_prob @ values
    return np.asarray(
        mdp.reward + discount * flat.reshape(mdp.num_states, mdp.max_actions), dtype=np.float64
    )


def classic_value_iter_sparse(
    mdp: SparseArrayMDP, discount: float, tol: float
) -> tuple[Policy, np.ndarray]:
    values = np.zeros(mdp.num_states)
    while True:
        q = _q_values(mdp, discount, values)
        new_values = q.max(axis=1)
        if np.max(np.abs(new_values - values)) < tol:
            values = new_values
            break
        values = new_values
    q = _q_values(mdp, discount, values)
    return q.argmax(axis=1), values


def _value_iteration_fallback(
    policy_transition: csr_matrix, policy_reward: np.ndarray, discount: float, tol: float
) -> np.ndarray:
    values = np.zeros(policy_reward.shape[0])
    for _ in range(_POLICY_EVAL_MAX_ITER):
        new_values = policy_reward + discount * (policy_transition @ values)
        if np.max(np.abs(new_values - values)) < tol:
            return np.asarray(new_values, dtype=np.float64)
        values = new_values
    return np.asarray(values, dtype=np.float64)


def classic_policy_eval_sparse(mdp: SparseArrayMDP, policy: Policy, discount: float) -> np.ndarray:
    policy_transition = _select_policy_rows(mdp.transition_prob, mdp.max_actions, policy)
    rows = np.arange(mdp.num_states)
    policy_reward = mdp.reward[rows, policy]

    operator = LinearOperator(
        shape=(mdp.num_states, mdp.num_states),
        matvec=lambda v: v - discount * (policy_transition @ v),
        dtype=np.float64,
    )
    values, info = gmres(operator, policy_reward, rtol=_POLICY_EVAL_TOL, atol=0.0)
    if info != 0:
        values = _value_iteration_fallback(
            policy_transition, policy_reward, discount, _POLICY_EVAL_TOL
        )
    return np.asarray(values, dtype=np.float64)


def _inner_min_batch_sparse(lo: csr_matrix, hi: csr_matrix, values: np.ndarray) -> np.ndarray:
    lo = lo.tocsr()
    hi = hi.tocsr()
    batch = lo.shape[0]
    assert np.array_equal(lo.indices, hi.indices) and np.array_equal(lo.indptr, hi.indptr), (
        "lo and hi must share the same sparsity pattern (same successors per row)."
    )
    if lo.nnz == 0:
        return np.zeros(batch)

    counts = np.diff(lo.indptr)
    rows = np.repeat(np.arange(batch), counts)
    cols = lo.indices
    lo_data = lo.data
    hi_data = hi.data
    capacity = hi_data - lo_data

    row_lo_sum = np.bincount(rows, weights=lo_data, minlength=batch)
    row_capacity_sum = np.bincount(rows, weights=capacity, minlength=batch)
    remaining = 1.0 - row_lo_sum
    row_capacity_offset = np.concatenate(([0.0], np.cumsum(row_capacity_sum)[:-1]))

    values_at_cols = values[cols]
    order = np.lexsort((values_at_cols, rows))
    rows_sorted = rows[order]
    lo_sorted = lo_data[order]
    capacity_sorted = capacity[order]
    values_sorted = values_at_cols[order]

    global_cum_excl = np.cumsum(capacity_sorted) - capacity_sorted
    cum_capacity_excl = global_cum_excl - row_capacity_offset[rows_sorted]

    extra = np.clip(remaining[rows_sorted] - cum_capacity_excl, 0.0, capacity_sorted)
    allocation_sorted = lo_sorted + extra
    return np.asarray(
        np.bincount(rows_sorted, weights=allocation_sorted * values_sorted, minlength=batch),
        dtype=np.float64,
    )


def robust_eval_value_iter_sparse(
    imdp: SparseIntervalMDP, policy: Policy, discount: float, tol: float
) -> float:
    policy_lo = _select_policy_rows(imdp.lo, imdp.max_actions, policy)
    policy_hi = _select_policy_rows(imdp.hi, imdp.max_actions, policy)
    rows = np.arange(imdp.num_states)
    policy_reward = imdp.reward[rows, policy]

    values = np.zeros(imdp.num_states)
    while True:
        new_values = policy_reward + discount * _inner_min_batch_sparse(
            policy_lo, policy_hi, values
        )
        if np.max(np.abs(new_values - values)) < tol:
            values = new_values
            break
        values = new_values
    return float(values[imdp.initial_state])
