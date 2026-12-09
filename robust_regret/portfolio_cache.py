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

import h5py
import numpy as np
from stormvogel.parametric.region import RectangularRegion

from robust_regret.array_mdp import Policy
from robust_regret.domain import Cell
from robust_regret.planning.candidates import RawCandidatePolicies
from robust_regret.planning.chunked_candidate_eval import EvaluatedChunk
from robust_regret.planning.minimax_single_policy import MinimaxSinglePolicyResult
from robust_regret.planning.policy_portfolio_synthesis import (
    EvaluatedCandidatePolicies,
    PolicyPortfolio,
    PortfolioStats,
)
from robust_regret.planning.ranked_portfolio import RankedPortfolio

_STR_DTYPE = h5py.string_dtype(encoding="utf-8")


def raw_candidates_cache_path(cache_dir: Path) -> Path:
    return cache_dir / "raw_candidates.h5"


def get_evaluated_chunk_path(chunk_index: int, num_chunks: int, cache_dir: Path) -> Path:
    return cache_dir / f"robust_eval_chunk_{chunk_index + 1}of{num_chunks}.h5"


def get_merged_candidates_path(cache_dir: Path) -> Path:
    return cache_dir / "evaluated_candidates.h5"


def minimax_single_policy_path(cache_dir: Path) -> Path:
    return cache_dir / "minimax_single_policy.h5"


def ranked_portfolio_path(cache_dir: Path) -> Path:
    return cache_dir / "ranked_portfolio.h5"


def portfolio_cache_path(
    num_policies_k: int,
    clustering_seed: int,
    cache_dir: Path,
) -> Path:
    return cache_dir / f"portfolio_k{num_policies_k}_seed{clustering_seed}.h5"


def _write_cells(file: h5py.File, cells: list[Cell]) -> None:
    param_names = list(cells[0].bounds.keys()) if cells else []
    bounds = np.array([[cell.bounds[name] for name in param_names] for cell in cells])
    file.create_dataset("cell_param_names", data=param_names, dtype=_STR_DTYPE)
    file.create_dataset("cell_bounds", data=bounds)


def _read_cells(file: h5py.File) -> list[Cell]:
    param_names = list(file["cell_param_names"].asstr()[:])
    bounds = file["cell_bounds"][:]
    return [
        RectangularRegion(
            {name: (float(lo), float(hi)) for name, (lo, hi) in zip(param_names, row, strict=True)}
        )
        for row in bounds
    ]


def _write_policy_arrays(
    file: h5py.File,
    policies: list[Policy],
    performance_matrix: np.ndarray,
    opt_policy_vals: np.ndarray,
) -> None:
    file.create_dataset("policies", data=np.stack(policies))
    file.create_dataset("performance_matrix", data=performance_matrix)
    file.create_dataset("opt_policy_vals", data=opt_policy_vals)


def _read_policy_arrays(file: h5py.File) -> tuple[list[Policy], np.ndarray, np.ndarray]:
    policies = [row.copy() for row in file["policies"][:]]
    performance_matrix = file["performance_matrix"][:]
    opt_policy_vals = file["opt_policy_vals"][:]
    return policies, performance_matrix, opt_policy_vals


def write_raw_candidates(path: Path, constructed: RawCandidatePolicies) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.create_dataset("policies", data=np.stack(constructed.candidate_policies))
        file.create_dataset("opt_policy_vals", data=constructed.cell_opt_policy_vals)
        _write_cells(file, constructed.cells)


def read_raw_candidates(path: Path) -> RawCandidatePolicies:
    with h5py.File(path, "r") as file:
        policies = [row.copy() for row in file["policies"][:]]
        opt_policy_vals = file["opt_policy_vals"][:]
        cells = _read_cells(file)
        return RawCandidatePolicies(
            cells=cells,
            candidate_policies=policies,
            cell_opt_policy_vals=opt_policy_vals,
        )


def write_evaluated_candidates(path: Path, candidates: EvaluatedCandidatePolicies) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        _write_policy_arrays(
            file, candidates.policies, candidates.performance_matrix, candidates.opt_policy_vals
        )
        _write_cells(file, candidates.cells)


def read_evaluated_candidates(path: Path) -> EvaluatedCandidatePolicies:
    with h5py.File(path, "r") as file:
        policies, performance_matrix, opt_policy_vals = _read_policy_arrays(file)
        cells = _read_cells(file)
        return EvaluatedCandidatePolicies(
            cells=cells,
            policies=policies,
            performance_matrix=performance_matrix,
            opt_policy_vals=opt_policy_vals,
        )


def write_minimax_single_policy(path: Path, result: MinimaxSinglePolicyResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.create_dataset("policy", data=result.policy)
        file.attrs["regret"] = result.regret
        file.attrs["candidate_index"] = result.candidate_index
        file.attrs["worst_case_cell_index"] = result.worst_case_cell_index


def read_minimax_single_policy(path: Path) -> MinimaxSinglePolicyResult:
    with h5py.File(path, "r") as file:
        return MinimaxSinglePolicyResult(
            regret=float(file.attrs["regret"]),
            candidate_index=int(file.attrs["candidate_index"]),
            worst_case_cell_index=int(file.attrs["worst_case_cell_index"]),
            policy=file["policy"][:].copy(),
        )


def write_ranked_portfolio(path: Path, ranked: RankedPortfolio) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.create_dataset("candidate_indices", data=ranked.candidate_indices)
        file.create_dataset("worst_case_regret", data=ranked.worst_case_regret)
        file.create_dataset("policies", data=np.stack(ranked.policies))
        file.create_dataset("skipped_duplicates", data=ranked.skipped_duplicates)
        file.attrs["num_candidates"] = ranked.num_candidates
        file.attrs["num_distinct_candidates"] = ranked.num_distinct_candidates
        file.attrs["duplicate_tolerance"] = ranked.duplicate_tolerance


def read_ranked_portfolio(path: Path) -> RankedPortfolio:
    with h5py.File(path, "r") as file:
        return RankedPortfolio(
            candidate_indices=file["candidate_indices"][:],
            worst_case_regret=file["worst_case_regret"][:],
            policies=[row.copy() for row in file["policies"][:]],
            skipped_duplicates=file["skipped_duplicates"][:],
            num_candidates=int(file.attrs["num_candidates"]),
            num_distinct_candidates=int(file.attrs["num_distinct_candidates"]),
            duplicate_tolerance=float(file.attrs["duplicate_tolerance"]),
        )


def write_portfolio(path: Path, portfolio: PolicyPortfolio, stats: PortfolioStats) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.create_dataset("policies", data=np.stack(portfolio))
        file.attrs["num_cells"] = stats.num_cells
        file.attrs["num_candidates"] = stats.num_candidates
        file.attrs["inertia"] = stats.inertia
        file.attrs["silhouette"] = stats.silhouette
        file.attrs["calinski_harabasz"] = stats.calinski_harabasz
        file.attrs["davies_bouldin"] = stats.davies_bouldin
        file.attrs["min_cluster_size"] = stats.min_cluster_size
        file.attrs["max_cluster_size"] = stats.max_cluster_size


def read_portfolio(path: Path) -> tuple[PolicyPortfolio, PortfolioStats]:
    with h5py.File(path, "r") as file:
        portfolio: PolicyPortfolio = [row.copy() for row in file["policies"][:]]
        stats = PortfolioStats(
            num_cells=int(file.attrs["num_cells"]),
            num_candidates=int(file.attrs["num_candidates"]),
            inertia=float(file.attrs.get("inertia", float("nan"))),
            silhouette=float(file.attrs.get("silhouette", float("nan"))),
            calinski_harabasz=float(file.attrs.get("calinski_harabasz", float("nan"))),
            davies_bouldin=float(file.attrs.get("davies_bouldin", float("nan"))),
            min_cluster_size=int(file.attrs.get("min_cluster_size", 0)),
            max_cluster_size=int(file.attrs.get("max_cluster_size", 0)),
        )
        return portfolio, stats


def write_evaluated_chunk(path: Path, chunk: EvaluatedChunk) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.create_dataset("cell_indices", data=np.array(chunk.cell_indices, dtype=np.int64))
        file.create_dataset("columns", data=chunk.columns)


def read_evaluated_chunk(path: Path) -> EvaluatedChunk:
    with h5py.File(path, "r") as file:
        cell_indices = [int(i) for i in file["cell_indices"][:]]
        columns = file["columns"][:]
        return EvaluatedChunk(
            cell_indices=cell_indices,
            columns=columns,
        )
