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
from pathlib import Path

import numpy as np
import pytest

from robust_regret.benchmarks import get_single_coin, get_two_state_chain
from robust_regret.planning.candidates import (
    evaluate_candidate_policies_subset,
    get_candidate_policies,
)
from robust_regret.planning.chunked_candidate_eval import (
    chunk_cell_indices,
    eval_candidates_chunk,
    merge_evaluated_chunks,
)
from robust_regret.planning.policy_portfolio_synthesis import EvaluatedCandidatePolicies
from robust_regret.portfolio_cache import read_evaluated_chunk, write_evaluated_chunk

GAMMA = 0.9
TOL = 1e-10


def test_chunk_cell_indices_partitions_exactly() -> None:
    num_cells = 7
    for num_chunks in (1, 2, 3, 7, 10):
        covered = [
            index
            for chunk_index in range(num_chunks)
            for index in chunk_cell_indices(num_cells, chunk_index, num_chunks)
        ]
        assert sorted(covered) == list(range(num_cells))


def test_chunked_eval_matches_serial_eval_bit_for_bit() -> None:
    bench = get_single_coin()
    model, domain = bench.model, bench.domain
    num_bins = 4
    num_chunks = 3

    serial_constructed = get_candidate_policies(model, domain, num_bins, GAMMA, TOL)
    serial_candidates = EvaluatedCandidatePolicies(
        cells=serial_constructed.cells,
        policies=serial_constructed.candidate_policies,
        performance_matrix=evaluate_candidate_policies_subset(
            model,
            serial_constructed.candidate_policies,
            serial_constructed.cells,
            list(range(len(serial_constructed.cells))),
            serial_constructed.cell_opt_policy_vals,
            True,
            GAMMA,
            TOL,
        ),
        opt_policy_vals=serial_constructed.cell_opt_policy_vals,
    )

    constructed = get_candidate_policies(model, domain, num_bins, GAMMA, TOL)
    chunks = [
        eval_candidates_chunk(
            model,
            constructed.cells,
            constructed.candidate_policies,
            constructed.cell_opt_policy_vals,
            True,
            GAMMA,
            TOL,
            chunk_index,
            num_chunks,
        )
        for chunk_index in range(num_chunks)
    ]
    merged_candidates = merge_evaluated_chunks(constructed, chunks)

    assert np.array_equal(
        merged_candidates.performance_matrix, serial_candidates.performance_matrix
    )
    assert len(merged_candidates.policies) == len(serial_candidates.policies)
    assert [p.tolist() for p in merged_candidates.policies] == [
        p.tolist() for p in serial_candidates.policies
    ]
    assert np.array_equal(merged_candidates.opt_policy_vals, serial_candidates.opt_policy_vals)


def test_single_chunk_equals_whole_candidates() -> None:
    bench = get_two_state_chain()
    model, domain = bench.model, bench.domain

    serial_constructed = get_candidate_policies(model, domain, 4, GAMMA, TOL)
    serial_candidates = EvaluatedCandidatePolicies(
        cells=serial_constructed.cells,
        policies=serial_constructed.candidate_policies,
        performance_matrix=evaluate_candidate_policies_subset(
            model,
            serial_constructed.candidate_policies,
            serial_constructed.cells,
            list(range(len(serial_constructed.cells))),
            serial_constructed.cell_opt_policy_vals,
            False,
            GAMMA,
            TOL,
        ),
        opt_policy_vals=serial_constructed.cell_opt_policy_vals,
    )
    constructed = get_candidate_policies(model, domain, 4, GAMMA, TOL)
    chunk = eval_candidates_chunk(
        model,
        constructed.cells,
        constructed.candidate_policies,
        constructed.cell_opt_policy_vals,
        False,
        GAMMA,
        TOL,
        0,
        1,
    )
    merged_candidates = merge_evaluated_chunks(constructed, [chunk])

    assert np.array_equal(
        merged_candidates.performance_matrix, serial_candidates.performance_matrix
    )


def test_merge_rejects_missing_chunk() -> None:
    bench = get_two_state_chain()
    model, domain = bench.model, bench.domain
    constructed = get_candidate_policies(model, domain, 4, GAMMA, TOL)
    chunks = [
        eval_candidates_chunk(
            model,
            constructed.cells,
            constructed.candidate_policies,
            constructed.cell_opt_policy_vals,
            True,
            GAMMA,
            TOL,
            i,
            3,
        )
        for i in range(2)
    ]
    with pytest.raises(ValueError, match="partition"):
        merge_evaluated_chunks(constructed, chunks)


def test_merge_rejects_empty_chunk_list() -> None:
    bench = get_two_state_chain()
    model, domain = bench.model, bench.domain
    constructed = get_candidate_policies(model, domain, 4, GAMMA, TOL)
    with pytest.raises(ValueError, match="at least one chunk"):
        merge_evaluated_chunks(constructed, [])


def test_eval_chunk_cache_roundtrip(tmp_path: Path) -> None:
    bench = get_single_coin()
    model, domain = bench.model, bench.domain
    constructed = get_candidate_policies(model, domain, 4, GAMMA, TOL)
    chunk = eval_candidates_chunk(
        model,
        constructed.cells,
        constructed.candidate_policies,
        constructed.cell_opt_policy_vals,
        True,
        GAMMA,
        TOL,
        1,
        3,
    )

    path = tmp_path / "chunk_1of3.h5"
    write_evaluated_chunk(path, chunk)
    reloaded = read_evaluated_chunk(path)

    assert reloaded.cell_indices == chunk.cell_indices
    assert np.array_equal(reloaded.columns, chunk.columns)
