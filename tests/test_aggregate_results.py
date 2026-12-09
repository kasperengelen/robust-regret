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
import stormvogel.model as stormvogel_model
from stormvogel.parametric.region import RectangularRegion

from robust_regret.array_mdp import ParametricArrayMDP
from robust_regret.benchmarks import Benchmark
from robust_regret.experiments.aggregate_results import (
    BenchmarkStats,
    ExperimentResultRow,
    _benchmark_info_lines,
    _build_ranked_summary_latex,
    _build_summary_latex,
    _check_ranked_matches_minimax,
    _check_same_valuations,
    _minimax_single_policy_lines,
    _ranked_summary_lines,
    _read_ucb_results,
    _require_minimax_results,
    _require_portfolio_results,
    _require_ranked_results,
    _summary_table_lines,
    _write_benchmark_info_txt,
    _write_minimax_single_policy_txt,
    _write_summary_latex,
    _write_summary_txt,
    compute_benchmark_stats,
)
from robust_regret.experiments.config import (
    ExperimentConfig,
    experiment_config_path,
    regret_result_path,
    write_experiment_config,
)
from robust_regret.experiments.results import MinimaxRegretEvalResult, PortfolioRegretEvalResult
from robust_regret.planning.minimax_single_policy import MinimaxSinglePolicyResult
from robust_regret.planning.ranked_portfolio import RankedPortfolio
from robust_regret.portfolio_cache import portfolio_cache_path

_ROWS = [
    ExperimentResultRow(
        k=2,
        seed=0,
        num_candidates=100,
        num_policies=2,
        max_regret=0.5,
        inertia=1.0,
        silhouette=0.2,
        calinski_harabasz=3.0,
        davies_bouldin=0.4,
        min_cluster_size=5,
        max_cluster_size=10,
    ),
    ExperimentResultRow(
        k=2,
        seed=1,
        num_candidates=100,
        num_policies=2,
        max_regret=0.3,
        inertia=1.5,
        silhouette=0.3,
        calinski_harabasz=4.0,
        davies_bouldin=0.5,
        min_cluster_size=4,
        max_cluster_size=11,
    ),
]


_MINIMAX_AVG_MAX = 0.25


def test_summary_table_lines_has_header_row_and_avg_line() -> None:
    lines = _summary_table_lines(_ROWS, _MINIMAX_AVG_MAX)
    assert lines[0].split()[:2] == ["K", "seed"]
    assert len(lines) == 1 + 1 + len(_ROWS) + 1
    assert "avg-max: 0.400" in lines[-1]


def test_summary_table_lines_puts_minimax_line_before_the_k_groups() -> None:
    lines = _summary_table_lines(_ROWS, _MINIMAX_AVG_MAX)
    assert lines[1] == "minimax (empirical) ==> avg-max: 0.250"
    assert lines[2].split()[:2] == ["2", "0"]


def test_build_summary_latex_contains_expected_rows() -> None:
    latex = _build_summary_latex(_ROWS, _MINIMAX_AVG_MAX)
    assert "\\begin{tabular}" in latex
    assert "\\bottomrule" in latex
    assert "2 & 0 & 100 & 2 & 0.500" in latex
    assert "2 & 1 & 100 & 2 & 0.300" in latex
    assert "avg-max" in latex
    assert "0.400" in latex


def test_build_summary_latex_puts_minimax_row_before_the_k_groups() -> None:
    latex = _build_summary_latex(_ROWS, _MINIMAX_AVG_MAX)
    minimax_row = (
        "\\multicolumn{4}{r}{\\textbf{minimax (empirical) avg-max}} & \\textbf{0.250} & "
        "\\multicolumn{6}{l}{} \\\\"
    )
    assert minimax_row in latex
    assert latex.index(minimax_row) < latex.index("2 & 0 & 100 & 2 & 0.500")


def test_write_summary_txt_creates_parent_dirs_and_matches_lines(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "summary.txt"
    _write_summary_txt(_ROWS, _MINIMAX_AVG_MAX, path)
    assert path.read_text() == "\n".join(_summary_table_lines(_ROWS, _MINIMAX_AVG_MAX)) + "\n"


def test_write_summary_latex_creates_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "summary.tex"
    latex = _build_summary_latex(_ROWS, _MINIMAX_AVG_MAX)
    _write_summary_latex(latex, path)
    assert path.read_text() == latex + "\n"


_STATS = BenchmarkStats(
    num_states=42,
    num_actions=7,
    num_total_policies=128,
    r_min=-0.5,
    r_max=1.5,
    min_value=-3.0,
    max_value=10.0,
)


def test_benchmark_info_lines_has_name_and_stats() -> None:
    lines = _benchmark_info_lines("my-benchmark", _STATS)
    assert lines[0] == "benchmark: my-benchmark"
    assert lines[1] == (
        "num_states=42 num_actions=7 num_total_policies=128 "
        "r_min=-0.500 r_max=1.500 min_value=-3.000 max_value=10.000"
    )


def _hand_built_benchmark(
    discount: float, stay_s0: float, to_s1: float, stay_s1: float | None
) -> Benchmark:
    model = stormvogel_model.new_mdp(create_initial_state=False)
    s0 = model.new_state(labels="s0")
    s0.add_label("init")
    s1 = model.new_state(labels="s1")
    action = model.action("a")
    model.set_choices(s0, {action: [(0.5, s0), (0.5, s1)]})
    model.set_choices(s1, {action: [(1.0, s1)]})
    reward_model = model.new_reward_model("reward")
    reward_model.set_transition_reward(s0, action, s0, stay_s0)
    reward_model.set_transition_reward(s0, action, s1, to_s1)
    if stay_s1 is not None:
        reward_model.set_transition_reward(s1, action, s1, stay_s1)
    return Benchmark(
        name="hand-built",
        model=ParametricArrayMDP.from_stormvogel(model),
        domain=RectangularRegion({}),
        discount=discount,
    )


def test_compute_benchmark_stats_reports_the_reward_and_value_bounds() -> None:
    benchmark = _hand_built_benchmark(discount=0.75, stay_s0=4.0, to_s1=-2.0, stay_s1=None)
    stats = compute_benchmark_stats(benchmark=benchmark)
    assert stats.r_min == pytest.approx(-2.0)
    assert stats.r_max == pytest.approx(4.0)
    assert stats.min_value == pytest.approx(-8.0)
    assert stats.max_value == pytest.approx(16.0)


def test_compute_benchmark_stats_does_not_clip_the_value_bounds_to_zero() -> None:
    benchmark = _hand_built_benchmark(discount=0.75, stay_s0=5.0, to_s1=1.5, stay_s1=2.0)
    stats = compute_benchmark_stats(benchmark=benchmark)
    assert stats.r_min == pytest.approx(1.5)
    assert stats.r_max == pytest.approx(5.0)
    assert stats.min_value == pytest.approx(6.0)
    assert stats.max_value == pytest.approx(20.0)


def test_write_benchmark_info_txt_creates_parent_dirs_and_matches_lines(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "benchmark_info.txt"
    _write_benchmark_info_txt("my-benchmark", _STATS, path)
    assert path.read_text() == "\n".join(_benchmark_info_lines("my-benchmark", _STATS)) + "\n"


_MINIMAX = MinimaxSinglePolicyResult(
    regret=0.123456,
    candidate_index=3,
    worst_case_cell_index=7,
    policy=np.array([0, 1, 0]),
)


_EMPIRICAL_MAX_REGRET = {0: 0.26, 1: 0.24}


def test_minimax_single_policy_lines_reports_the_result() -> None:
    lines = _minimax_single_policy_lines(_MINIMAX, _EMPIRICAL_MAX_REGRET)
    assert lines[0] == (
        "minimax-single-policy: regret=0.123456 candidate_index=3 worst_case_cell_index=7"
    )


def test_minimax_single_policy_lines_reports_empirical_regret_per_seed() -> None:
    lines = _minimax_single_policy_lines(_MINIMAX, _EMPIRICAL_MAX_REGRET)
    assert lines[1:] == [
        "minimax-empirical-eval: seed=0 max_regret=0.260000",
        "minimax-empirical-eval: seed=1 max_regret=0.240000",
        "minimax-empirical-eval: avg-max=0.250000",
    ]


def test_write_minimax_single_policy_txt_creates_parent_dirs_and_matches_lines(
    tmp_path: Path,
) -> None:
    path = tmp_path / "nested" / "minimax_single_policy.txt"
    _write_minimax_single_policy_txt(_MINIMAX, _EMPIRICAL_MAX_REGRET, path)
    assert (
        path.read_text()
        == "\n".join(_minimax_single_policy_lines(_MINIMAX, _EMPIRICAL_MAX_REGRET)) + "\n"
    )


def test_require_portfolio_results_lists_every_missing_pair(tmp_path: Path) -> None:
    cluster_dir = tmp_path / "portfolio-cluster"
    regret_dir = tmp_path / "portfolio-eval-regret"
    cluster_dir.mkdir()
    regret_dir.mkdir()
    portfolio_cache_path(1, 0, cluster_dir).touch()
    regret_result_path(regret_dir, 1, 0).touch()
    portfolio_cache_path(1, 1, cluster_dir).touch()
    regret_result_path(regret_dir, 2, 0).touch()

    with pytest.raises(FileNotFoundError) as excinfo:
        _require_portfolio_results([(1, 0), (1, 1), (2, 0)], cluster_dir, regret_dir)
    message = str(excinfo.value)
    assert "(1, 1)" in message
    assert "(2, 0)" in message
    assert "(1, 0)" not in message


def test_require_portfolio_results_passes_when_complete(tmp_path: Path) -> None:
    cluster_dir = tmp_path / "portfolio-cluster"
    regret_dir = tmp_path / "portfolio-eval-regret"
    cluster_dir.mkdir()
    regret_dir.mkdir()
    for k, seed in [(1, 0), (2, 0)]:
        portfolio_cache_path(k, seed, cluster_dir).touch()
        regret_result_path(regret_dir, k, seed).touch()

    _require_portfolio_results([(1, 0), (2, 0)], cluster_dir, regret_dir)


def test_read_ucb_results_reports_only_the_pairs_with_two_or_more_policies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    write_experiment_config(
        experiment_config_path("single-coin"),
        ExperimentConfig(
            benchmark_name="single-coin",
            num_bins=3,
            seeds=(3, 6),
            portfolio_sizes=(1, 2),
            regret_num_samples=11,
            ucb_horizon=17,
            ucb_error=0.02,
            ucb_max_steps=1234,
            ucb_num_samples=4,
        ),
    )

    results = _read_ucb_results("single-coin")

    assert results == {}
    output = capsys.readouterr().out
    assert "missing 2/2 portfolio-eval-ucb result(s): [(2, 3), (2, 6)]" in output
    assert "(1, " not in output


def test_require_minimax_results_lists_every_missing_file(tmp_path: Path) -> None:
    minimax_path = tmp_path / "minimax_single_policy.h5"
    seed0_path = tmp_path / "minimax_regret_eval_seed0.h5"
    seed1_path = tmp_path / "minimax_regret_eval_seed1.h5"
    seed0_path.touch()

    with pytest.raises(FileNotFoundError) as excinfo:
        _require_minimax_results(minimax_path, [seed0_path, seed1_path])
    message = str(excinfo.value)
    assert str(minimax_path) in message
    assert str(seed1_path) in message
    assert str(seed0_path) not in message


def test_require_minimax_results_passes_when_complete(tmp_path: Path) -> None:
    minimax_path = tmp_path / "minimax_single_policy.h5"
    seed_path = tmp_path / "minimax_regret_eval_seed0.h5"
    minimax_path.touch()
    seed_path.touch()

    _require_minimax_results(minimax_path, [seed_path])


def _minimax_eval(valuations: np.ndarray) -> MinimaxRegretEvalResult:
    zeros = np.zeros(len(valuations))
    return MinimaxRegretEvalResult(
        seed=0,
        candidate_index=0,
        pointwise_regret=zeros,
        valuations=valuations,
        optimal_value=zeros,
        policy_value=zeros,
    )


def _portfolio_eval(valuations: np.ndarray) -> PortfolioRegretEvalResult:
    zeros = np.zeros(len(valuations))
    return PortfolioRegretEvalResult(
        k=1,
        seed=0,
        pointwise_regret=zeros,
        valuations=valuations,
        optimal_value=zeros,
        portfolio_value=zeros,
    )


def test_check_same_valuations_passes_on_equal_valuations() -> None:
    valuations = np.array([[0.1], [0.7]])
    _check_same_valuations(
        _minimax_eval(valuations), _portfolio_eval(valuations.copy()), Path("a.h5"), Path("b.h5")
    )


def test_check_same_valuations_raises_on_different_valuations() -> None:
    with pytest.raises(ValueError, match=r"a\.h5.*b\.h5"):
        _check_same_valuations(
            _minimax_eval(np.array([[0.1], [0.7]])),
            _portfolio_eval(np.array([[0.1], [0.8]])),
            Path("a.h5"),
            Path("b.h5"),
        )


def test_require_ranked_results_lists_every_missing_file(tmp_path: Path) -> None:
    ranked_path = tmp_path / "ranked_portfolio.h5"
    k1_path = tmp_path / "ranked_regret_eval_k1_seed0.h5"
    k2_path = tmp_path / "ranked_regret_eval_k2_seed0.h5"
    k1_path.touch()

    with pytest.raises(FileNotFoundError) as excinfo:
        _require_ranked_results(ranked_path, [k1_path, k2_path])
    message = str(excinfo.value)
    assert str(ranked_path) in message
    assert str(k2_path) in message
    assert str(k1_path) not in message


def test_require_ranked_results_passes_when_complete(tmp_path: Path) -> None:
    ranked_path = tmp_path / "ranked_portfolio.h5"
    k1_path = tmp_path / "ranked_regret_eval_k1_seed0.h5"
    ranked_path.touch()
    k1_path.touch()

    _require_ranked_results(ranked_path, [k1_path])


def _ranked(first_candidate: int) -> RankedPortfolio:
    return RankedPortfolio(
        candidate_indices=np.array([first_candidate, 7]),
        worst_case_regret=np.array([0.2, 0.3]),
        policies=[np.array([0, 0]), np.array([1, 0])],
        skipped_duplicates=np.empty((0, 2), dtype=np.int64),
        num_candidates=10,
        num_distinct_candidates=4,
        duplicate_tolerance=1e-6,
    )


def _with_regret(
    eval_result: PortfolioRegretEvalResult, regret: np.ndarray
) -> PortfolioRegretEvalResult:
    return PortfolioRegretEvalResult(
        k=eval_result.k,
        seed=eval_result.seed,
        pointwise_regret=regret,
        valuations=eval_result.valuations,
        optimal_value=eval_result.optimal_value,
        portfolio_value=eval_result.portfolio_value,
    )


_VALUATIONS = np.array([[0.1], [0.7]])


def test_check_ranked_matches_minimax_passes_within_the_tolerance() -> None:
    ranked_k1 = _with_regret(_portfolio_eval(_VALUATIONS), np.array([0.0, 1e-7]))
    _check_ranked_matches_minimax(
        ranked=_ranked(first_candidate=0),
        ranked_k1_eval=ranked_k1,
        minimax_eval=_minimax_eval(_VALUATIONS),
        ranked_path=Path("ranked.h5"),
        minimax_eval_path=Path("minimax.h5"),
        tolerance=1e-6,
    )


def test_check_ranked_matches_minimax_raises_on_a_different_first_candidate() -> None:
    with pytest.raises(ValueError, match=r"first ranked candidate \(3"):
        _check_ranked_matches_minimax(
            ranked=_ranked(first_candidate=3),
            ranked_k1_eval=None,
            minimax_eval=_minimax_eval(_VALUATIONS),
            ranked_path=Path("ranked.h5"),
            minimax_eval_path=Path("minimax.h5"),
            tolerance=1e-6,
        )


def test_check_ranked_matches_minimax_raises_on_a_different_regret() -> None:
    ranked_k1 = _with_regret(_portfolio_eval(_VALUATIONS), np.array([0.0, 1e-3]))
    with pytest.raises(ValueError, match=r"ranked\.h5.*minimax\.h5.*by up to 0\.001"):
        _check_ranked_matches_minimax(
            ranked=_ranked(first_candidate=0),
            ranked_k1_eval=ranked_k1,
            minimax_eval=_minimax_eval(_VALUATIONS),
            ranked_path=Path("ranked.h5"),
            minimax_eval_path=Path("minimax.h5"),
            tolerance=1e-6,
        )


def test_check_ranked_matches_minimax_raises_on_a_different_sample_count() -> None:
    ranked_k1 = _portfolio_eval(np.array([[0.1], [0.7], [0.9]]))
    with pytest.raises(ValueError, match="different number of samples"):
        _check_ranked_matches_minimax(
            ranked=_ranked(first_candidate=0),
            ranked_k1_eval=ranked_k1,
            minimax_eval=_minimax_eval(_VALUATIONS),
            ranked_path=Path("ranked.h5"),
            minimax_eval_path=Path("minimax.h5"),
            tolerance=1e-6,
        )


def _ranked_evals() -> dict[tuple[int, int], PortfolioRegretEvalResult]:
    max_regrets = {(1, 0): 0.4, (1, 1): 0.6, (2, 0): 0.1, (2, 1): 0.3}
    return {
        key: _with_regret(_portfolio_eval(_VALUATIONS), np.array([0.0, max_regret]))
        for key, max_regret in max_regrets.items()
    }


def test_ranked_summary_lines_reports_duplicates_and_avg_max_per_k() -> None:
    ranked = RankedPortfolio(
        candidate_indices=np.array([4, 7]),
        worst_case_regret=np.array([0.2, 0.3]),
        policies=[np.array([0, 0]), np.array([1, 0])],
        skipped_duplicates=np.array([[9, 4]]),
        num_candidates=10,
        num_distinct_candidates=5,
        duplicate_tolerance=2e-6,
    )

    lines = _ranked_summary_lines(ranked, _ranked_evals())

    assert "candidates: 10, different candidates: 5, duplicate tolerance: 2e-06" in lines
    assert "rank 1: candidate 4, grid worst-case regret 0.200000" in lines
    assert "rank 2: candidate 7, grid worst-case regret 0.300000" in lines
    assert "skipped duplicates (1): candidate 9 = candidate 4" in lines
    assert lines[-7:] == [
        "  K seed max_regret",
        "  1    0      0.400",
        "  1    1      0.600",
        "     ==> avg-max: 0.500",
        "  2    0      0.100",
        "  2    1      0.300",
        "     ==> avg-max: 0.200",
    ]


def test_ranked_summary_lines_reports_no_duplicates() -> None:
    ranked = RankedPortfolio(
        candidate_indices=np.array([4, 7]),
        worst_case_regret=np.array([0.2, 0.3]),
        policies=[np.array([0, 0]), np.array([1, 0])],
        skipped_duplicates=np.empty((0, 2), dtype=np.int64),
        num_candidates=10,
        num_distinct_candidates=5,
        duplicate_tolerance=2e-6,
    )

    assert "skipped duplicates: none" in _ranked_summary_lines(ranked, _ranked_evals())


def test_build_ranked_summary_latex_contains_rows_and_avg_max() -> None:
    latex = _build_ranked_summary_latex(_ranked_evals())

    assert "\\begin{tabular}{rrr}" in latex
    assert "    1 & 0 & 0.400 \\\\" in latex
    assert "    2 & 1 & 0.300 \\\\" in latex
    assert "\\textbf{0.500}" in latex
    assert "\\textbf{0.200}" in latex
    assert "\\label{tab:ranked-summary}" in latex
