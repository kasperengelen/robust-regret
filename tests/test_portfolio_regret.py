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
from collections.abc import Callable

import pytest

from robust_regret.array_mdp import ParametricArrayMDP
from robust_regret.benchmarks import get_coin_toss_benchmark
from robust_regret.domain import ParameterDomain
from robust_regret.planning.candidates import (
    evaluate_candidate_policies_subset,
    get_candidate_policies,
)
from robust_regret.planning.chunked_candidate_eval import (
    eval_candidates_chunk,
    merge_evaluated_chunks,
)
from robust_regret.planning.clustering import cluster_k_policies
from robust_regret.planning.policy_portfolio_synthesis import EvaluatedCandidatePolicies
from robust_regret.portfolio_evaluation.regret_sampling import sample_empirical_regret

TOL = 1e-10
NUM_BINS = 4
USE_REGRET = True
SEEDS = (0, 1)
NUM_SAMPLES = 50
NUM_CHUNKS = 3

CandidateBuilder = Callable[
    [ParametricArrayMDP, ParameterDomain, float], EvaluatedCandidatePolicies
]


def _build_candidates_nonchunked(
    model: ParametricArrayMDP, domain: ParameterDomain, discount: float
) -> EvaluatedCandidatePolicies:
    constructed = get_candidate_policies(model, domain, NUM_BINS, discount, TOL)
    performance_matrix = evaluate_candidate_policies_subset(
        model,
        constructed.candidate_policies,
        constructed.cells,
        list(range(len(constructed.cells))),
        constructed.cell_opt_policy_vals,
        USE_REGRET,
        discount,
        TOL,
    )
    return EvaluatedCandidatePolicies(
        cells=constructed.cells,
        policies=constructed.candidate_policies,
        performance_matrix=performance_matrix,
        opt_policy_vals=constructed.cell_opt_policy_vals,
    )


def _build_candidates_chunked(
    model: ParametricArrayMDP, domain: ParameterDomain, discount: float
) -> EvaluatedCandidatePolicies:
    constructed = get_candidate_policies(model, domain, NUM_BINS, discount, TOL)
    chunks = [
        eval_candidates_chunk(
            model,
            constructed.cells,
            constructed.candidate_policies,
            constructed.cell_opt_policy_vals,
            USE_REGRET,
            discount,
            TOL,
            chunk_index,
            NUM_CHUNKS,
        )
        for chunk_index in range(NUM_CHUNKS)
    ]
    return merge_evaluated_chunks(constructed, chunks)


def _within_seed_max_regret(
    model: ParametricArrayMDP,
    domain: ParameterDomain,
    candidates: EvaluatedCandidatePolicies,
    num_policies_k: int,
    seed: int,
    discount: float,
) -> float:
    _, portfolio, _ = cluster_k_policies(
        candidates.performance_matrix, candidates.policies, num_policies_k, seed
    )
    samples = sample_empirical_regret(
        model, domain, portfolio, (seed,), NUM_SAMPLES, discount, TOL
    )
    return max(sample.regret for sample in samples)


@pytest.mark.parametrize(
    "build_candidates",
    [_build_candidates_nonchunked, _build_candidates_chunked],
    ids=["nonchunked", "chunked"],
)
def test_k5_portfolio_has_strictly_lower_regret_than_k1(
    build_candidates: CandidateBuilder,
) -> None:
    bench = get_coin_toss_benchmark()
    model, domain = bench.model, bench.domain
    discount = bench.discount

    candidates = build_candidates(model, domain, discount)

    k1_maxes = [
        _within_seed_max_regret(model, domain, candidates, 1, seed, discount) for seed in SEEDS
    ]
    k5_maxes = [
        _within_seed_max_regret(model, domain, candidates, 5, seed, discount) for seed in SEEDS
    ]

    k1_best = min(k1_maxes)
    k5_worst = max(k5_maxes)

    assert k5_worst < k1_best
