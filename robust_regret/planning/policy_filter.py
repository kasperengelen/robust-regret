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

from robust_regret.array_mdp import Policy


def _filter_duplicates(matrix: np.ndarray, solver_tol: float) -> np.ndarray:
    num_rows = matrix.shape[0]
    keep = np.ones(num_rows, dtype=bool)
    for i in range(num_rows):
        if not keep[i]:
            continue
        for j in range(i + 1, num_rows):
            if keep[j] and np.allclose(matrix[i], matrix[j], atol=solver_tol, rtol=0.0):
                keep[j] = False
    return np.flatnonzero(keep)


def _filter_dominated(matrix: np.ndarray, higher_is_better: bool) -> np.ndarray:
    signed = matrix if higher_is_better else -matrix
    num_rows = signed.shape[0]
    dominated = np.zeros(num_rows, dtype=bool)
    for i in range(num_rows):
        for j in range(num_rows):
            if i == j:
                continue
            if np.all(signed[i] >= signed[j]) and np.any(signed[i] > signed[j]):
                dominated[j] = True
    return np.flatnonzero(~dominated)


def filter_policies_antichain(
    performance_matrix: np.ndarray,
    policies: list[Policy],
    higher_is_better: bool,
    solver_tol: float = 1e-9,
) -> tuple[np.ndarray, list[Policy]]:
    dedup_idx = _filter_duplicates(performance_matrix, solver_tol)
    dedup_matrix = performance_matrix[dedup_idx]
    dedup_policies = [policies[i] for i in dedup_idx]

    keep_idx = _filter_dominated(dedup_matrix, higher_is_better)
    filtered_matrix = dedup_matrix[keep_idx]
    filtered_policies = [dedup_policies[i] for i in keep_idx]

    return filtered_matrix, filtered_policies
