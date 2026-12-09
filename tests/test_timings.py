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

from robust_regret.experiments.config import (
    EVAL_CANDIDATES_STAGE,
    MERGE_CANDIDATES_STAGE,
    PORTFOLIO_CLUSTER_STAGE,
    SPLIT_CELLS_STAGE,
)
from robust_regret.experiments.timings import (
    _build_timings_latex,
    _timings_table_lines,
    _write_timings_latex,
    _write_timings_txt,
)
from robust_regret.timing import StageTimingReport, WorkerTiming

_WORKERS: list[WorkerTiming] = []

_REPORTS_WITH_MERGE = [
    (StageTimingReport(SPLIT_CELLS_STAGE, 2, 10.0, 8.0, 6.0), _WORKERS),
    (StageTimingReport(EVAL_CANDIDATES_STAGE, 4, 20.0, 16.0, 5.0), _WORKERS),
    (StageTimingReport(MERGE_CANDIDATES_STAGE, 1, 1.0, 1.0, 1.0), _WORKERS),
    (StageTimingReport(PORTFOLIO_CLUSTER_STAGE, 3, 9.0, 6.0, 3.0), _WORKERS),
]

_REPORTS_WITHOUT_MERGE = [
    (StageTimingReport(SPLIT_CELLS_STAGE, 2, 10.0, 8.0, 6.0), _WORKERS),
    (StageTimingReport(PORTFOLIO_CLUSTER_STAGE, 3, 9.0, 6.0, 3.0), _WORKERS),
]


def test_timings_table_lines_has_offline_summary_row_after_merge_candidates() -> None:
    lines = _timings_table_lines(_REPORTS_WITH_MERGE)
    merge_index = next(i for i, line in enumerate(lines) if MERGE_CANDIDATES_STAGE in line)
    separator = lines[merge_index + 1]
    offline_line = lines[merge_index + 2]
    assert set(separator) == {"-"}
    assert lines[merge_index + 3] == separator
    assert "OFFLINE SUMMARY" in offline_line
    assert "31.000" in offline_line
    assert "25.000" in offline_line
    assert "12.000" in offline_line


def test_timings_table_lines_has_final_total_row_summing_everything() -> None:
    lines = _timings_table_lines(_REPORTS_WITH_MERGE)
    separator = lines[-1]
    total_line = lines[-2]
    assert set(separator) == {"-"}
    assert lines[-3] == separator
    assert "TOTAL" in total_line
    assert "40.000" in total_line
    assert "31.000" in total_line
    assert "15.000" in total_line


def test_timings_table_lines_omits_offline_summary_when_merge_candidates_missing() -> None:
    lines = _timings_table_lines(_REPORTS_WITHOUT_MERGE)
    assert not any("OFFLINE SUMMARY" in line for line in lines)


def test_build_timings_latex_contains_offline_summary_and_total() -> None:
    latex = _build_timings_latex(_REPORTS_WITH_MERGE)
    assert "\\begin{tabular}" in latex
    assert "\\bottomrule" in latex
    assert "\\textbf{OFFLINE SUMMARY}" in latex
    assert "\\textbf{TOTAL}" in latex


def test_write_timings_txt_creates_parent_dirs_and_matches_lines(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "timings.txt"
    _write_timings_txt(_REPORTS_WITH_MERGE, path)
    assert path.read_text() == "\n".join(_timings_table_lines(_REPORTS_WITH_MERGE)) + "\n"


def test_write_timings_latex_creates_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "timings.tex"
    latex = _build_timings_latex(_REPORTS_WITH_MERGE)
    _write_timings_latex(latex, path)
    assert path.read_text() == latex + "\n"
