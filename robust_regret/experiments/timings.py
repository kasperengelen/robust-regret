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
from pathlib import Path

import h5py

from robust_regret.experiments._cli import add_benchmark_arg
from robust_regret.experiments.config import (
    MERGE_CANDIDATES_STAGE,
    TIMED_STAGES,
    TIMINGS_STAGE,
    stage_dir,
)
from robust_regret.timing import (
    StageTimingReport,
    WorkerTiming,
    read_stage_timings,
    summarize_stage,
)

_TIMINGS_HEADER = (
    f"{'stage':>20} {'workers':>7} {'total_wall':>11} "
    f"{'total_cpu':>10} {'stage_wall':>11}"
)
_TIMINGS_SEPARATOR = "-" * len(_TIMINGS_HEADER)


def _timings_table_lines(
    reports: list[tuple[StageTimingReport, list[WorkerTiming]]],
) -> list[str]:
    lines = [_TIMINGS_HEADER]
    total_wall = 0.0
    total_cpu = 0.0
    total_stage_wall = 0.0
    offline_wall = 0.0
    offline_cpu = 0.0
    offline_stage_wall = 0.0
    for report, _workers in reports:
        lines.append(
            f"{report.stage:>20} {report.num_workers:>7} "
            f"{report.total_wall_seconds:>11.3f} {report.total_cpu_seconds:>10.3f} "
            f"{report.stage_wall_seconds:>11.3f}"
        )
        total_wall += report.total_wall_seconds
        total_cpu += report.total_cpu_seconds
        total_stage_wall += report.stage_wall_seconds
        offline_wall += report.total_wall_seconds
        offline_cpu += report.total_cpu_seconds
        offline_stage_wall += report.stage_wall_seconds
        if report.stage == MERGE_CANDIDATES_STAGE:
            lines.append(_TIMINGS_SEPARATOR)
            lines.append(
                f"{'OFFLINE SUMMARY':>20} {'':>7} "
                f"{offline_wall:>11.3f} {offline_cpu:>10.3f} {offline_stage_wall:>11.3f}"
            )
            lines.append(_TIMINGS_SEPARATOR)
    lines.append(_TIMINGS_SEPARATOR)
    lines.append(
        f"{'TOTAL':>20} {'':>7} {total_wall:>11.3f} {total_cpu:>10.3f} {total_stage_wall:>11.3f}"
    )
    lines.append(_TIMINGS_SEPARATOR)
    return lines


def _print_timings_table(
    reports: list[tuple[StageTimingReport, list[WorkerTiming]]],
) -> None:
    print("\n=== stage timings (wall-clock + CPU seconds) ===")
    print("\n".join(_timings_table_lines(reports)))


def _write_timings_txt(
    reports: list[tuple[StageTimingReport, list[WorkerTiming]]], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_timings_table_lines(reports)) + "\n")


def _build_timings_latex(
    reports: list[tuple[StageTimingReport, list[WorkerTiming]]],
) -> str:
    lines = [
        "% Requires \\usepackage{booktabs} in the document preamble.",
        "\\begin{table}[t]",
        "  \\centering",
        "  \\begin{tabular}{lrrrr}",
        "    \\toprule",
        "    stage & workers & total wall & total cpu & stage wall \\\\",
        "    \\midrule",
    ]
    total_wall = 0.0
    total_cpu = 0.0
    total_stage_wall = 0.0
    offline_wall = 0.0
    offline_cpu = 0.0
    offline_stage_wall = 0.0
    for report, _workers in reports:
        lines.append(
            f"    {report.stage} & {report.num_workers} & "
            f"{report.total_wall_seconds:.3f} & {report.total_cpu_seconds:.3f} & "
            f"{report.stage_wall_seconds:.3f} \\\\"
        )
        total_wall += report.total_wall_seconds
        total_cpu += report.total_cpu_seconds
        total_stage_wall += report.stage_wall_seconds
        offline_wall += report.total_wall_seconds
        offline_cpu += report.total_cpu_seconds
        offline_stage_wall += report.stage_wall_seconds
        if report.stage == MERGE_CANDIDATES_STAGE:
            lines.append("    \\midrule")
            lines.append(
                f"    \\textbf{{OFFLINE SUMMARY}} & & \\textbf{{{offline_wall:.3f}}} & "
                f"\\textbf{{{offline_cpu:.3f}}} & \\textbf{{{offline_stage_wall:.3f}}} \\\\"
            )
            lines.append("    \\midrule")
    lines.append("    \\midrule")
    lines.append(
        f"    \\textbf{{TOTAL}} & & \\textbf{{{total_wall:.3f}}} & "
        f"\\textbf{{{total_cpu:.3f}}} & \\textbf{{{total_stage_wall:.3f}}} \\\\"
    )
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\caption{Stage timings (wall-clock and CPU seconds).}",
        "  \\label{tab:timings}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def _write_timings_latex(latex: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(latex + "\n")


def timings(benchmark_name: str) -> None:
    reports: list[tuple[StageTimingReport, list[WorkerTiming]]] = []
    for stage in TIMED_STAGES:
        workers = read_stage_timings(stage_dir(benchmark_name, stage))
        if not workers:
            print(f"timings: {stage}: no recorded workers, skipping")
            continue
        reports.append((summarize_stage(stage, workers), workers))

    if not reports:
        print("timings: no recorded workers for any stage")
        return

    _print_timings_table(reports)

    timings_dir = stage_dir(benchmark_name, TIMINGS_STAGE)

    timings_txt_path = timings_dir / "timings.txt"
    _write_timings_txt(reports, timings_txt_path)
    print(f"timings: wrote {timings_txt_path}")

    timings_latex_path = timings_dir / "timings.tex"
    _write_timings_latex(_build_timings_latex(reports), timings_latex_path)
    print(f"timings: wrote {timings_latex_path}")

    timings_path = timings_dir / "timings.h5"
    timings_path.parent.mkdir(parents=True, exist_ok=True)
    str_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(timings_path, "w") as file:
        file.attrs["benchmark_name"] = benchmark_name
        for report, workers in reports:
            group = file.create_group(report.stage)
            group.attrs["num_workers"] = report.num_workers
            group.attrs["total_wall_seconds"] = report.total_wall_seconds
            group.attrs["total_cpu_seconds"] = report.total_cpu_seconds
            group.attrs["stage_wall_seconds"] = report.stage_wall_seconds
            group.create_dataset(
                "worker_id", data=[w.worker_id for w in workers], dtype=str_dtype
            )
            group.create_dataset("wall_seconds", data=[w.wall_seconds for w in workers])
            group.create_dataset("cpu_seconds", data=[w.cpu_seconds for w in workers])
            group.create_dataset("start_epoch", data=[w.start_epoch for w in workers])
            group.create_dataset("end_epoch", data=[w.end_epoch for w in workers])

    print(f"\ntimings: wrote {timings_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    args = parser.parse_args()

    timings(args.benchmark)


if __name__ == "__main__":
    main()
