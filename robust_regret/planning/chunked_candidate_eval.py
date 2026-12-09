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
from robust_regret.domain import Cell
from robust_regret.planning.candidates import (
    RawCandidatePolicies,
    evaluate_candidate_policies_subset,
)
from robust_regret.planning.policy_portfolio_synthesis import EvaluatedCandidatePolicies
from robust_regret.progress import ProgressCallback


@dataclass
class EvaluatedChunk:
    cell_indices: list[int]
    columns: np.ndarray


def chunk_cell_indices(num_cells: int, chunk_index: int, num_chunks: int) -> list[int]:
    return list(range(chunk_index, num_cells, num_chunks))


def eval_candidates_chunk(
    model: ParametricArrayMDP,
    cells: list[Cell],
    candidate_policies: list[Policy],
    cell_opt_policy_vals: np.ndarray,
    use_regret: bool,
    discount: float,
    rvi_tol: float,
    chunk_index: int,
    num_chunks: int,
    on_progress: ProgressCallback | None = None,
    sparse: bool = False,
) -> EvaluatedChunk:
    cell_indices = chunk_cell_indices(len(cells), chunk_index, num_chunks)

    columns = evaluate_candidate_policies_subset(
        model,
        candidate_policies,
        cells,
        cell_indices,
        cell_opt_policy_vals,
        use_regret,
        discount,
        rvi_tol,
        on_progress=on_progress,
        sparse=sparse,
    )

    return EvaluatedChunk(
        cell_indices=cell_indices,
        columns=columns,
    )


def merge_evaluated_chunks(
    raw_candidates: RawCandidatePolicies, chunks: list[EvaluatedChunk]
) -> EvaluatedCandidatePolicies:
    if not chunks:
        raise ValueError("merge_evaluated_chunks requires at least one chunk.")

    cells = raw_candidates.cells
    policies = raw_candidates.candidate_policies
    opt_policy_vals = raw_candidates.cell_opt_policy_vals
    num_cells = len(cells)
    num_candidates = len(policies)

    covered = [index for chunk in chunks for index in chunk.cell_indices]
    if sorted(covered) != list(range(num_cells)):
        raise ValueError(
            f"Chunks must partition range({num_cells}) exactly; got indices {sorted(covered)} "
            "(missing and/or duplicated cells -- check every chunk ran with the same "
            "num_chunks and that none is missing)."
        )

    performance_matrix = np.zeros((num_candidates, num_cells))
    for chunk in chunks:
        performance_matrix[:, chunk.cell_indices] = chunk.columns

    return EvaluatedCandidatePolicies(
        cells=cells,
        policies=policies,
        performance_matrix=performance_matrix,
        opt_policy_vals=opt_policy_vals,
    )
