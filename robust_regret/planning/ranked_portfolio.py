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
class RankedPortfolio:
    candidate_indices: np.ndarray
    worst_case_regret: np.ndarray
    policies: list[Policy]
    skipped_duplicates: np.ndarray
    num_candidates: int
    num_distinct_candidates: int
    duplicate_tolerance: float


def rank_candidates(
    performance_matrix: np.ndarray,
    policies: list[Policy],
    num_policies: int,
    tolerance: float,
) -> RankedPortfolio:
    if performance_matrix.shape[0] != len(policies):
        raise ValueError(
            f"performance_matrix has {performance_matrix.shape[0]} rows but "
            f"{len(policies)} policies were given; they must align 1:1."
        )

    worst_case = performance_matrix.max(axis=1)
    order = np.argsort(worst_case, kind="stable")

    kept: list[int] = []
    skipped: list[tuple[int, int]] = []
    for index in order:
        same_as = next(
            (
                kept_index
                for kept_index in kept
                if np.allclose(
                    performance_matrix[index],
                    performance_matrix[kept_index],
                    rtol=0.0,
                    atol=tolerance,
                )
            ),
            None,
        )
        if same_as is None:
            kept.append(int(index))
        elif len(kept) < num_policies:
            skipped.append((int(index), same_as))

    if len(kept) < num_policies:
        raise ValueError(
            f"ranked portfolio: K={num_policies} needs {num_policies} different candidates, "
            f"but there are only {len(kept)} (duplicate tolerance {tolerance:g})."
        )

    candidate_indices = np.array(kept[:num_policies], dtype=np.int64)
    skipped_duplicates = (
        np.array(skipped, dtype=np.int64) if skipped else np.empty((0, 2), dtype=np.int64)
    )
    return RankedPortfolio(
        candidate_indices=candidate_indices,
        worst_case_regret=worst_case[candidate_indices],
        policies=[policies[i] for i in candidate_indices],
        skipped_duplicates=skipped_duplicates,
        num_candidates=len(policies),
        num_distinct_candidates=len(kept),
        duplicate_tolerance=tolerance,
    )
