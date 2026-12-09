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

from robust_regret.array_mdp import Policy


@dataclass(frozen=True)
class MinimaxSinglePolicyResult:
    regret: float
    candidate_index: int
    worst_case_cell_index: int
    policy: Policy


def compute_minimax_single_policy(
    performance_matrix: np.ndarray, policies: list[Policy]
) -> MinimaxSinglePolicyResult:
    if performance_matrix.size == 0 or performance_matrix.shape[0] == 0:
        raise ValueError("performance_matrix must have at least one candidate (row).")
    if performance_matrix.shape[0] != len(policies):
        raise ValueError(
            f"performance_matrix has {performance_matrix.shape[0]} rows but "
            f"{len(policies)} policies were given; they must align 1:1."
        )

    worst_case = performance_matrix.max(axis=1)

    candidate_index = int(worst_case.argmin())

    worst_case_cell_index = int(performance_matrix[candidate_index].argmax())
    regret = float(worst_case[candidate_index])

    return MinimaxSinglePolicyResult(
        regret=regret,
        candidate_index=candidate_index,
        worst_case_cell_index=worst_case_cell_index,
        policy=policies[candidate_index],
    )
