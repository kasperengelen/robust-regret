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
import argparse
import itertools
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from robust_regret.array_mdp import count_deterministic_policies
from robust_regret.benchmarks import Benchmark, get_benchmark
from robust_regret.domain import midpoint as domain_midpoint
from robust_regret.experiments._cli import add_benchmark_arg, add_sparse_arg
from robust_regret.experiments.config import (
    AGGREGATE_RESULTS_STAGE,
    MERGE_CANDIDATES_STAGE,
    MINIMAX_EVAL_REGRET_STAGE,
    MINIMAX_SINGLE_POLICY_STAGE,
    PORTFOLIO_CLUSTER_STAGE,
    PORTFOLIO_EVAL_REGRET_STAGE,
    PORTFOLIO_EVAL_UCB_STAGE,
    RANKED_EVAL_REGRET_STAGE,
    RANKED_PORTFOLIO_STAGE,
    UCB_MIN_PORTFOLIO_SIZE,
    USE_REGRET,
    VI_TOLERANCE,
    build_task_grid,
    experiment_config_path,
    minimax_regret_result_path,
    ranked_regret_result_path,
    read_experiment_config,
    regret_result_path,
    solver_value_tolerance,
    stage_dir,
    ucb_result_path,
)
from robust_regret.experiments.ranked_portfolio import ranked_portfolio_report_lines
from robust_regret.experiments.results import (
    MinimaxRegretEvalResult,
    PortfolioRegretEvalResult,
    PortfolioUCBEvalResult,
    read_eval_result,
    read_minimax_eval_result,
    read_ucb_result,
)
from robust_regret.planning.minimax_single_policy import MinimaxSinglePolicyResult
from robust_regret.planning.policy_portfolio_synthesis import PolicyPortfolio, PortfolioStats
from robust_regret.planning.ranked_portfolio import RankedPortfolio
from robust_regret.portfolio_cache import (
    get_merged_candidates_path,
    minimax_single_policy_path,
    portfolio_cache_path,
    ranked_portfolio_path,
    read_minimax_single_policy,
    read_portfolio,
    read_ranked_portfolio,
)
from robust_regret.timing import StageTimer


@dataclass(frozen=True)
class BenchmarkStats:
    num_states: int
    num_actions: int
    num_total_policies: int
    r_min: float
    r_max: float
    min_value: float
    max_value: float


def compute_benchmark_stats(benchmark: Benchmark, sparse: bool = False) -> BenchmarkStats:
    valuation = domain_midpoint(benchmark.domain)
    if sparse:
        instantiated_sparse = benchmark.model.instantiate_sparse(valuation)
        reward = instantiated_sparse.reward
        num_states = instantiated_sparse.num_states
    else:
        instantiated = benchmark.model.instantiate(valuation)
        reward = instantiated.reward
        num_states = instantiated.num_states
    num_actions = int(np.sum(reward > -np.inf))
    num_total_policies = count_deterministic_policies(reward)
    return BenchmarkStats(
        num_states=num_states,
        num_actions=num_actions,
        num_total_policies=num_total_policies,
        r_min=benchmark.r_min,
        r_max=benchmark.r_max,
        min_value=benchmark.v_min(),
        max_value=benchmark.v_max(),
    )


def _benchmark_info_lines(benchmark_name: str, stats: BenchmarkStats) -> list[str]:
    return [
        f"benchmark: {benchmark_name}",
        f"num_states={stats.num_states} num_actions={stats.num_actions} "
        f"num_total_policies={stats.num_total_policies} "
        f"r_min={stats.r_min:.3f} r_max={stats.r_max:.3f} "
        f"min_value={stats.min_value:.3f} max_value={stats.max_value:.3f}",
    ]


def _print_benchmark_stats(benchmark_name: str, stats: BenchmarkStats) -> None:
    header, stats_line = _benchmark_info_lines(benchmark_name, stats)
    print(f"\n=== {header} ===")
    print(stats_line)


def _write_benchmark_info_txt(benchmark_name: str, stats: BenchmarkStats, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_benchmark_info_lines(benchmark_name, stats)) + "\n")


def _minimax_single_policy_lines(
    minimax: MinimaxSinglePolicyResult, empirical_max_regret: dict[int, float]
) -> list[str]:
    lines = [
        f"minimax-single-policy: regret={minimax.regret:.6f} "
        f"candidate_index={minimax.candidate_index} "
        f"worst_case_cell_index={minimax.worst_case_cell_index}"
    ]
    for seed, max_regret in empirical_max_regret.items():
        lines.append(f"minimax-empirical-eval: seed={seed} max_regret={max_regret:.6f}")
    avg_max = float(np.mean(list(empirical_max_regret.values())))
    lines.append(f"minimax-empirical-eval: avg-max={avg_max:.6f}")
    return lines


def _print_minimax_single_policy(
    minimax: MinimaxSinglePolicyResult, empirical_max_regret: dict[int, float]
) -> None:
    print("\n".join(_minimax_single_policy_lines(minimax, empirical_max_regret)))


def _write_minimax_single_policy_txt(
    minimax: MinimaxSinglePolicyResult, empirical_max_regret: dict[int, float], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_minimax_single_policy_lines(minimax, empirical_max_regret)) + "\n")


@dataclass
class ExperimentResultRow:
    k: int
    seed: int
    num_candidates: int
    num_policies: int
    max_regret: float
    inertia: float
    silhouette: float
    calinski_harabasz: float
    davies_bouldin: float
    min_cluster_size: int
    max_cluster_size: int


def _summary_table_lines(summaries: list[ExperimentResultRow], minimax_avg_max: float) -> list[str]:
    lines = [
        f"{'K':>3} {'seed':>4} {'candidates':>10} {'policies':>8} "
        f"{'max_regret':>10} {'inertia':>12} {'silhouette':>10} "
        f"{'calinski_h':>11} {'davies_b':>9} {'min_sz':>6} {'max_sz':>6}",
        f"minimax (empirical) ==> avg-max: {minimax_avg_max:.3f}",
    ]
    for _k, rows_iter in itertools.groupby(summaries, key=lambda s: s.k):
        rows = list(rows_iter)
        for s in rows:
            lines.append(
                f"{s.k:>3} {s.seed:>4} {s.num_candidates:>10} "
                f"{s.num_policies:>8} {s.max_regret:>10.3f} "
                f"{s.inertia:>12.2f} {s.silhouette:>10.3f} {s.calinski_harabasz:>11.2f} "
                f"{s.davies_bouldin:>9.3f} {s.min_cluster_size:>6} {s.max_cluster_size:>6}"
            )
        avg_max_regret = float(np.mean([s.max_regret for s in rows]))
        lines.append(f"     ==> avg-max: {avg_max_regret:.3f}")
    return lines


def _print_summary_table(summaries: list[ExperimentResultRow], minimax_avg_max: float) -> None:
    print("\n=== effect of portfolio size K and seed ===")
    print("\n".join(_summary_table_lines(summaries, minimax_avg_max)))


def _write_summary_txt(
    summaries: list[ExperimentResultRow], minimax_avg_max: float, path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_summary_table_lines(summaries, minimax_avg_max)) + "\n")


def _build_summary_latex(summaries: list[ExperimentResultRow], minimax_avg_max: float) -> str:
    lines = [
        "% Requires \\usepackage{booktabs} in the document preamble.",
        "\\begin{table}[t]",
        "  \\centering",
        "  \\begin{tabular}{rrrrrrrrrrr}",
        "    \\toprule",
        "    K & seed & candidates & policies & max regret & inertia & "
        "silhouette & calinski-harabasz & davies-bouldin & min size & max size \\\\",
        "    \\midrule",
        f"    \\multicolumn{{4}}{{r}}{{\\textbf{{minimax (empirical) avg-max}}}} & "
        f"\\textbf{{{minimax_avg_max:.3f}}} & \\multicolumn{{6}}{{l}}{{}} \\\\",
        "    \\midrule",
    ]
    groups = [
        (k, list(rows_iter)) for k, rows_iter in itertools.groupby(summaries, key=lambda s: s.k)
    ]
    for i, (_k, rows) in enumerate(groups):
        for s in rows:
            lines.append(
                f"    {s.k} & {s.seed} & {s.num_candidates} & {s.num_policies} & "
                f"{s.max_regret:.3f} & {s.inertia:.2f} & {s.silhouette:.3f} & "
                f"{s.calinski_harabasz:.2f} & {s.davies_bouldin:.3f} & "
                f"{s.min_cluster_size} & {s.max_cluster_size} \\\\"
            )
        avg_max_regret = float(np.mean([s.max_regret for s in rows]))
        lines.append("    \\midrule")
        lines.append(
            f"    \\multicolumn{{4}}{{r}}{{\\textbf{{avg-max}}}} & "
            f"\\textbf{{{avg_max_regret:.3f}}} & \\multicolumn{{6}}{{l}}{{}} \\\\"
        )
        if i != len(groups) - 1:
            lines.append("    \\midrule")
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\caption{Effect of portfolio size K and seed on regret.}",
        "  \\label{tab:regret-summary}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def _write_summary_latex(latex: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(latex + "\n")


def _ranked_max_regret_groups(
    ranked_evals: dict[tuple[int, int], PortfolioRegretEvalResult],
) -> list[tuple[int, list[tuple[int, float]]]]:
    return [
        (
            k,
            [(seed, float(ranked_evals[(k, seed)].pointwise_regret.max())) for _k, seed in keys],
        )
        for k, keys in itertools.groupby(sorted(ranked_evals), key=lambda key: key[0])
    ]


def _ranked_summary_lines(
    ranked: RankedPortfolio,
    ranked_evals: dict[tuple[int, int], PortfolioRegretEvalResult],
) -> list[str]:
    lines = ranked_portfolio_report_lines(ranked)
    lines.append(f"{'K':>3} {'seed':>4} {'max_regret':>10}")
    for k, seed_regrets in _ranked_max_regret_groups(ranked_evals):
        for seed, max_regret in seed_regrets:
            lines.append(f"{k:>3} {seed:>4} {max_regret:>10.3f}")
        avg_max_regret = float(np.mean([max_regret for _seed, max_regret in seed_regrets]))
        lines.append(f"     ==> avg-max: {avg_max_regret:.3f}")
    return lines


def _build_ranked_summary_latex(
    ranked_evals: dict[tuple[int, int], PortfolioRegretEvalResult],
) -> str:
    lines = [
        "% Requires \\usepackage{booktabs} in the document preamble.",
        "\\begin{table}[t]",
        "  \\centering",
        "  \\begin{tabular}{rrr}",
        "    \\toprule",
        "    K & seed & max regret \\\\",
        "    \\midrule",
    ]
    groups = _ranked_max_regret_groups(ranked_evals)
    for i, (k, seed_regrets) in enumerate(groups):
        for seed, max_regret in seed_regrets:
            lines.append(f"    {k} & {seed} & {max_regret:.3f} \\\\")
        avg_max_regret = float(np.mean([max_regret for _seed, max_regret in seed_regrets]))
        lines.append("    \\midrule")
        lines.append(
            f"    \\multicolumn{{2}}{{r}}{{\\textbf{{avg-max}}}} & "
            f"\\textbf{{{avg_max_regret:.3f}}} \\\\"
        )
        if i != len(groups) - 1:
            lines.append("    \\midrule")
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\caption{Empirical max regret of the ranked portfolios.}",
        "  \\label{tab:ranked-summary}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def _require_portfolio_results(
    tasks: list[tuple[int, int]], cluster_stage_dir: Path, regret_stage_dir: Path
) -> None:
    missing = [
        (k, seed)
        for k, seed in tasks
        if not portfolio_cache_path(k, seed, cluster_stage_dir).exists()
        or not regret_result_path(regret_stage_dir, k, seed).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"aggregate-results: missing {len(missing)}/{len(tasks)} (K, seed) result(s): "
            f"{missing}. Run --stage portfolio-cluster and --stage portfolio-eval-regret "
            "for these pairs first."
        )


def _require_minimax_results(minimax_path: Path, minimax_eval_paths: list[Path]) -> None:
    missing = [str(path) for path in [minimax_path, *minimax_eval_paths] if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"aggregate-results: missing {len(missing)} minimax result file(s): {missing}. "
            "Run --stage minimax-single-policy and --stage minimax-eval-regret first."
        )


def _check_same_valuations(
    minimax_eval: MinimaxRegretEvalResult,
    portfolio_eval: PortfolioRegretEvalResult,
    minimax_eval_path: Path,
    regret_path: Path,
) -> None:
    if not np.array_equal(minimax_eval.valuations, portfolio_eval.valuations):
        raise ValueError(
            f"aggregate-results: {minimax_eval_path} and {regret_path} were evaluated at "
            "different valuations. Run both stages again with the same configuration."
        )


def _require_ranked_results(ranked_path: Path, ranked_eval_paths: list[Path]) -> None:
    missing = [str(path) for path in [ranked_path, *ranked_eval_paths] if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"aggregate-results: missing {len(missing)} ranked result file(s): {missing}. "
            "Run --stage ranked-portfolio and --stage ranked-eval-regret first."
        )


def _check_ranked_matches_minimax(
    ranked: RankedPortfolio,
    ranked_k1_eval: PortfolioRegretEvalResult | None,
    minimax_eval: MinimaxRegretEvalResult,
    ranked_path: Path,
    minimax_eval_path: Path,
    tolerance: float,
) -> None:
    first_candidate = int(ranked.candidate_indices[0])
    if first_candidate != minimax_eval.candidate_index:
        raise ValueError(
            f"aggregate-results: the first ranked candidate ({first_candidate}, {ranked_path}) "
            f"is not the minimax candidate ({minimax_eval.candidate_index}, "
            f"{minimax_eval_path}). Run --stage ranked-portfolio and "
            "--stage minimax-single-policy again on the same candidate set."
        )
    if ranked_k1_eval is None:
        return
    if ranked_k1_eval.pointwise_regret.shape != minimax_eval.pointwise_regret.shape:
        raise ValueError(
            f"aggregate-results: {ranked_path} and {minimax_eval_path} have a different "
            "number of samples. Run both stages again with the same configuration."
        )
    difference = np.abs(ranked_k1_eval.pointwise_regret - minimax_eval.pointwise_regret)
    if not np.all(difference <= tolerance):
        raise ValueError(
            f"aggregate-results: the K=1 regret in {ranked_path} differs from the minimax "
            f"regret in {minimax_eval_path} by up to {difference.max():.3g} "
            f"(tolerance {tolerance:.3g}). Run both stages again with the same --sparse setting."
        )


def _read_ucb_results(benchmark_name: str) -> dict[tuple[int, int], PortfolioUCBEvalResult]:
    ucb_tasks = build_task_grid(benchmark_name, min_k=UCB_MIN_PORTFOLIO_SIZE)
    ucb_stage_dir = stage_dir(benchmark_name, PORTFOLIO_EVAL_UCB_STAGE)
    ucb_results: dict[tuple[int, int], PortfolioUCBEvalResult] = {}
    missing_ucb: list[tuple[int, int]] = []
    for k, seed in ucb_tasks:
        ucb_path = ucb_result_path(ucb_stage_dir, k, seed)
        if ucb_path.exists():
            ucb_results[(k, seed)] = read_ucb_result(ucb_path)
        else:
            missing_ucb.append((k, seed))
    if missing_ucb:
        print(
            f"aggregate-results: missing {len(missing_ucb)}/{len(ucb_tasks)} "
            f"portfolio-eval-ucb result(s): {missing_ucb}"
        )
    return ucb_results


def aggregate_results(benchmark_name: str, sparse: bool = False) -> None:
    config = read_experiment_config(experiment_config_path(benchmark_name))
    benchmark = get_benchmark(benchmark_name)
    tasks = build_task_grid(benchmark_name)
    cluster_stage_dir = stage_dir(benchmark_name, PORTFOLIO_CLUSTER_STAGE)
    regret_stage_dir = stage_dir(benchmark_name, PORTFOLIO_EVAL_REGRET_STAGE)
    agg_dir = stage_dir(benchmark_name, AGGREGATE_RESULTS_STAGE)
    minimax_path = minimax_single_policy_path(
        stage_dir(benchmark_name, MINIMAX_SINGLE_POLICY_STAGE),
    )
    minimax_eval_stage_dir = stage_dir(benchmark_name, MINIMAX_EVAL_REGRET_STAGE)
    minimax_eval_paths = {
        seed: minimax_regret_result_path(minimax_eval_stage_dir, seed) for seed in config.seeds
    }
    ranked_path = ranked_portfolio_path(stage_dir(benchmark_name, RANKED_PORTFOLIO_STAGE))
    ranked_eval_stage_dir = stage_dir(benchmark_name, RANKED_EVAL_REGRET_STAGE)
    ranked_eval_paths = {
        (k, seed): ranked_regret_result_path(ranked_eval_stage_dir, k, seed) for k, seed in tasks
    }

    with StageTimer(agg_dir, "aggregate-results"):
        _require_minimax_results(minimax_path, list(minimax_eval_paths.values()))
        _require_portfolio_results(tasks, cluster_stage_dir, regret_stage_dir)
        _require_ranked_results(ranked_path, list(ranked_eval_paths.values()))

        stats = compute_benchmark_stats(benchmark, sparse=sparse)
        _print_benchmark_stats(benchmark_name, stats)

        benchmark_info_path = agg_dir / "benchmark_info.txt"
        _write_benchmark_info_txt(benchmark_name, stats, benchmark_info_path)
        print(f"aggregate-results: wrote {benchmark_info_path}")

        minimax = read_minimax_single_policy(minimax_path)
        minimax_evals = {
            seed: read_minimax_eval_result(path) for seed, path in minimax_eval_paths.items()
        }
        minimax_max_regret = {
            seed: float(result.pointwise_regret.max()) for seed, result in minimax_evals.items()
        }
        minimax_avg_max = float(np.mean(list(minimax_max_regret.values())))
        _print_minimax_single_policy(minimax, minimax_max_regret)

        minimax_txt_path = agg_dir / "minimax_single_policy.txt"
        _write_minimax_single_policy_txt(minimax, minimax_max_regret, minimax_txt_path)
        print(f"aggregate-results: wrote {minimax_txt_path}")

        ranked = read_ranked_portfolio(ranked_path)
        ranked_evals = {key: read_eval_result(path) for key, path in ranked_eval_paths.items()}
        for (k, seed), ranked_eval in ranked_evals.items():
            _check_same_valuations(
                minimax_evals[seed],
                ranked_eval,
                minimax_eval_paths[seed],
                ranked_eval_paths[(k, seed)],
            )
        for seed in config.seeds:
            _check_ranked_matches_minimax(
                ranked=ranked,
                ranked_k1_eval=ranked_evals.get((1, seed)),
                minimax_eval=minimax_evals[seed],
                ranked_path=ranked_eval_paths.get((1, seed), ranked_path),
                minimax_eval_path=minimax_eval_paths[seed],
                tolerance=solver_value_tolerance(benchmark.discount),
            )

        candidates_path = get_merged_candidates_path(
            stage_dir(benchmark_name, MERGE_CANDIDATES_STAGE),
        )
        if not candidates_path.exists():
            raise FileNotFoundError(
                f"aggregate-results: full candidates file not found at {candidates_path}. "
                "Run --stage eval-candidates + --stage merge-candidates first."
            )
        with h5py.File(candidates_path, "r") as file:
            num_candidates = len(file["policies"])

        portfolios: dict[tuple[int, int], tuple[PolicyPortfolio, PortfolioStats]] = {}
        evals: dict[tuple[int, int], PortfolioRegretEvalResult] = {}
        for k, seed in tasks:
            portfolios[(k, seed)] = read_portfolio(portfolio_cache_path(k, seed, cluster_stage_dir))
            regret_path = regret_result_path(regret_stage_dir, k, seed)
            evals[(k, seed)] = read_eval_result(regret_path)
            _check_same_valuations(
                minimax_evals[seed], evals[(k, seed)], minimax_eval_paths[seed], regret_path
            )

        ucb_results = _read_ucb_results(benchmark_name)

        summaries = [
            ExperimentResultRow(
                k=k,
                seed=seed,
                num_candidates=num_candidates,
                num_policies=k,
                max_regret=float(evals[(k, seed)].pointwise_regret.max()),
                inertia=portfolios[(k, seed)][1].inertia,
                silhouette=portfolios[(k, seed)][1].silhouette,
                calinski_harabasz=portfolios[(k, seed)][1].calinski_harabasz,
                davies_bouldin=portfolios[(k, seed)][1].davies_bouldin,
                min_cluster_size=portfolios[(k, seed)][1].min_cluster_size,
                max_cluster_size=portfolios[(k, seed)][1].max_cluster_size,
            )
            for k, seed in tasks
        ]
        _print_summary_table(summaries, minimax_avg_max)

        summary_txt_path = agg_dir / "summary.txt"
        _write_summary_txt(summaries, minimax_avg_max, summary_txt_path)
        print(f"aggregate-results: wrote {summary_txt_path}")

        summary_latex_path = agg_dir / "summary.tex"
        _write_summary_latex(_build_summary_latex(summaries, minimax_avg_max), summary_latex_path)
        print(f"aggregate-results: wrote {summary_latex_path}")

        ranked_lines = _ranked_summary_lines(ranked, ranked_evals)
        print("\n".join(ranked_lines))
        ranked_txt_path = agg_dir / "ranked_summary.txt"
        ranked_txt_path.write_text("\n".join(ranked_lines) + "\n")
        print(f"aggregate-results: wrote {ranked_txt_path}")

        ranked_latex_path = agg_dir / "ranked_summary.tex"
        _write_summary_latex(_build_ranked_summary_latex(ranked_evals), ranked_latex_path)
        print(f"aggregate-results: wrote {ranked_latex_path}")

        summary_path = agg_dir / "summary.h5"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        str_dtype = h5py.string_dtype(encoding="utf-8")
        with h5py.File(summary_path, "w") as file:
            file.attrs["benchmark_name"] = benchmark.name
            file.attrs["use_regret"] = USE_REGRET
            file.attrs["sparse"] = sparse
            file.attrs["discount"] = benchmark.discount
            file.attrs["num_states"] = stats.num_states
            file.attrs["num_actions"] = stats.num_actions
            file.attrs["r_min"] = stats.r_min
            file.attrs["r_max"] = stats.r_max
            file.attrs["min_value"] = stats.min_value
            file.attrs["max_value"] = stats.max_value
            file.attrs["num_bins"] = config.num_bins
            file.attrs["rvi_tol"] = VI_TOLERANCE
            file.attrs["regret_num_samples"] = config.regret_num_samples
            file.attrs["seeds"] = np.array(config.seeds, dtype=np.int64)
            file.attrs["portfolio_sizes"] = np.array(config.portfolio_sizes, dtype=np.int64)
            file.attrs.create(
                "parameter_names", np.array(benchmark.model.parameter_names, dtype=str_dtype)
            )
            file.attrs["num_candidates"] = num_candidates
            file.attrs["minimax_single_policy_regret"] = minimax.regret
            file.attrs["minimax_single_policy_candidate_index"] = minimax.candidate_index
            file.attrs["minimax_single_policy_worst_case_cell_index"] = (
                minimax.worst_case_cell_index
            )
            file.create_dataset("minimax_single_policy_policy", data=minimax.policy)

            minimax_group = file.create_group("minimax_empirical_eval")
            minimax_group.attrs["candidate_index"] = minimax.candidate_index
            for seed, minimax_eval in minimax_evals.items():
                minimax_seed_group = minimax_group.create_group(f"seed{seed}")
                minimax_seed_group.attrs["seed"] = seed
                minimax_seed_group.attrs["candidate_index"] = minimax_eval.candidate_index
                minimax_seed_group.create_dataset(
                    "pointwise_regret", data=minimax_eval.pointwise_regret
                )
                minimax_seed_group.create_dataset("valuations", data=minimax_eval.valuations)
                minimax_seed_group.create_dataset("optimal_value", data=minimax_eval.optimal_value)
                minimax_seed_group.create_dataset("policy_value", data=minimax_eval.policy_value)

            ranked_group = file.create_group("ranked_empirical_eval")
            ranked_group.attrs["num_candidates"] = ranked.num_candidates
            ranked_group.attrs["num_distinct_candidates"] = ranked.num_distinct_candidates
            ranked_group.attrs["duplicate_tolerance"] = ranked.duplicate_tolerance
            ranked_group.create_dataset("candidate_indices", data=ranked.candidate_indices)
            ranked_group.create_dataset("worst_case_regret", data=ranked.worst_case_regret)
            ranked_group.create_dataset("skipped_duplicates", data=ranked.skipped_duplicates)
            ranked_group.create_dataset("policies", data=np.stack(ranked.policies))
            for (k, seed), ranked_eval in sorted(ranked_evals.items()):
                ranked_k_group = ranked_group.require_group(f"K{k}")
                ranked_k_group.attrs["k"] = k
                ranked_seed_group = ranked_k_group.create_group(f"seed{seed}")
                ranked_seed_group.attrs["k"] = k
                ranked_seed_group.attrs["seed"] = seed
                ranked_seed_group.create_dataset(
                    "pointwise_regret", data=ranked_eval.pointwise_regret
                )
                ranked_seed_group.create_dataset("valuations", data=ranked_eval.valuations)
                ranked_seed_group.create_dataset("optimal_value", data=ranked_eval.optimal_value)
                ranked_seed_group.create_dataset(
                    "portfolio_value", data=ranked_eval.portfolio_value
                )

            for k in config.portfolio_sizes:
                k_group = file.create_group(f"K{k}")
                k_group.attrs["k"] = k
                for seed in config.seeds:
                    eval_result = evals[(k, seed)]
                    portfolio, portfolio_stats = portfolios[(k, seed)]
                    seed_group = k_group.create_group(f"seed{seed}")
                    seed_group.attrs["seed"] = seed
                    seed_group.attrs["k"] = k
                    seed_group.attrs["inertia"] = portfolio_stats.inertia
                    seed_group.attrs["silhouette"] = portfolio_stats.silhouette
                    seed_group.attrs["calinski_harabasz"] = portfolio_stats.calinski_harabasz
                    seed_group.attrs["davies_bouldin"] = portfolio_stats.davies_bouldin
                    seed_group.attrs["min_cluster_size"] = portfolio_stats.min_cluster_size
                    seed_group.attrs["max_cluster_size"] = portfolio_stats.max_cluster_size
                    seed_group.create_dataset("policies", data=np.stack(portfolio))
                    seed_group.create_dataset("pointwise_regret", data=eval_result.pointwise_regret)
                    seed_group.create_dataset("valuations", data=eval_result.valuations)
                    seed_group.create_dataset("optimal_value", data=eval_result.optimal_value)
                    seed_group.create_dataset("portfolio_value", data=eval_result.portfolio_value)

                    ucb_result = ucb_results.get((k, seed))
                    if ucb_result is not None:
                        seed_group.attrs["ucb_horizon"] = ucb_result.ucb_horizon
                        seed_group.attrs["ucb_error"] = ucb_result.ucb_error
                        seed_group.attrs["ucb_max_steps"] = ucb_result.ucb_max_steps
                        seed_group.attrs["ucb_num_samples"] = ucb_result.ucb_num_samples
                        seed_group.attrs["ucb_total_deployed_correct"] = (
                            ucb_result.total_deployed_correct
                        )
                        seed_group.attrs["ucb_num_iterations_mean"] = ucb_result.num_iterations_mean
                        seed_group.attrs["ucb_num_iterations_max"] = ucb_result.num_iterations_max
                        seed_group.create_dataset(
                            "ucb_active", data=ucb_result.active, compression="gzip"
                        )
                        seed_group.create_dataset(
                            "ucb_pulled_correct",
                            data=ucb_result.pulled_correct,
                            compression="gzip",
                        )
                        seed_group.create_dataset(
                            "ucb_recommended_correct",
                            data=ucb_result.recommended_correct,
                            compression="gzip",
                        )
                        seed_group.create_dataset(
                            "ucb_deployed_at_active",
                            data=ucb_result.deployed_at_active,
                            compression="gzip",
                        )

        print(
            f"\naggregate-results: wrote hierarchical {summary_path} ({len(tasks)} (K, seed) pairs)"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    add_sparse_arg(parser)
    args = parser.parse_args()

    aggregate_results(args.benchmark, sparse=args.sparse)


if __name__ == "__main__":
    main()
