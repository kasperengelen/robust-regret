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
import csv
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from robust_regret.experiments.config import AGGREGATE_RESULTS_STAGE, RESULTS_ROOT

MINIMAX_ROW_LABEL = "minimax"
RANKED_GROUP_NAME = "ranked_empirical_eval"

RankedRow = tuple[int, dict[str, float | None]]


@dataclass
class MergedRow:
    k_label: str
    seed_label: str
    values: dict[str, tuple[float | None, float | None]]


def find_summary_path(results_root: Path, benchmark: str) -> Path:
    agg_dir = results_root / benchmark / AGGREGATE_RESULTS_STAGE
    summary_path = agg_dir / "summary.h5"
    if summary_path.exists():
        return summary_path
    raise FileNotFoundError(
        f"No aggregate-results summary found for benchmark {benchmark!r} "
        f"(looked for {summary_path}). Run it first, e.g.:\n"
        f"  uv run python -m robust_regret.experiments.aggregate_results "
        f"--benchmark {benchmark}"
    )


def read_benchmark_summary(path: Path) -> dict[tuple[int, int], tuple[float, float]]:
    results: dict[tuple[int, int], tuple[float, float]] = {}
    with h5py.File(path, "r") as file:
        for k_name, k_group in file.items():
            if not k_name.startswith("K"):
                continue
            k = int(k_group.attrs["k"])
            for seed_name, seed_group in k_group.items():
                if not seed_name.startswith("seed"):
                    continue
                seed = int(seed_group.attrs["seed"])
                inertia = float(seed_group.attrs["inertia"])
                max_regret = float(np.asarray(seed_group["pointwise_regret"]).max())
                results[(k, seed)] = (max_regret, inertia)
    return results


def read_benchmark_minimax_empirical(path: Path) -> float | None:
    with h5py.File(path, "r") as file:
        if "minimax_empirical_eval" not in file:
            return None
        max_regrets = [
            float(np.asarray(seed_group["pointwise_regret"]).max())
            for seed_name, seed_group in file["minimax_empirical_eval"].items()
            if seed_name.startswith("seed")
        ]
    return float(np.mean(max_regrets))


def read_benchmark_ranked_empirical(path: Path) -> dict[int, float] | None:
    results: dict[int, float] = {}
    with h5py.File(path, "r") as file:
        if RANKED_GROUP_NAME not in file:
            return None
        for k_name, k_group in file[RANKED_GROUP_NAME].items():
            if not k_name.startswith("K"):
                continue
            max_regrets = [
                float(np.asarray(seed_group["pointwise_regret"]).max())
                for seed_name, seed_group in k_group.items()
                if seed_name.startswith("seed")
            ]
            results[int(k_group.attrs["k"])] = float(np.mean(max_regrets))
    return results


def read_benchmark_num_states(path: Path) -> int:
    with h5py.File(path, "r") as file:
        return int(file.attrs["num_states"])


def build_merged_rows(
    benchmarks: list[str],
    data: dict[str, dict[tuple[int, int], tuple[float, float]]],
    minimax: dict[str, float | None],
) -> list[MergedRow]:
    all_ks = sorted({k for bench_data in data.values() for k, _seed in bench_data})
    rows: list[MergedRow] = [
        MergedRow(
            k_label=MINIMAX_ROW_LABEL,
            seed_label="avg",
            values={b: (minimax[b], None) for b in benchmarks},
        )
    ]
    for k in all_ks:
        seeds_this_k = sorted(
            {seed for bench_data in data.values() for kk, seed in bench_data if kk == k}
        )
        for seed in seeds_this_k:
            seed_values: dict[str, tuple[float | None, float | None]] = {
                b: data[b][(k, seed)] if (k, seed) in data[b] else (None, None)
                for b in benchmarks
            }
            rows.append(MergedRow(k_label=str(k), seed_label=str(seed), values=seed_values))

        avg_values: dict[str, tuple[float | None, float | None]] = {}
        for b in benchmarks:
            regrets = [data[b][(k, s)][0] for s in seeds_this_k if (k, s) in data[b]]
            inertias = [data[b][(k, s)][1] for s in seeds_this_k if (k, s) in data[b]]
            avg_values[b] = (
                float(np.mean(regrets)) if regrets else None,
                float(np.mean(inertias)) if inertias else None,
            )
        rows.append(MergedRow(k_label=str(k), seed_label="avg", values=avg_values))
    return rows


def _fmt(value: float | None) -> str:
    return "--" if value is None else f"{value:.3f}"


def print_merged_table(benchmarks: list[str], rows: list[MergedRow]) -> None:
    col_width = 12
    k_width = len(MINIMAX_ROW_LABEL)
    header = f"{'K':>{k_width}} {'seed':>6}"
    for b in benchmarks:
        header += f" {b + ' max-regret':>{col_width}} {b + ' inertia':>{col_width}}"
    print(header)
    for row in rows:
        line = f"{row.k_label:>{k_width}} {row.seed_label:>6}"
        for b in benchmarks:
            max_regret, inertia = row.values[b]
            line += f" {_fmt(max_regret):>{col_width}} {_fmt(inertia):>{col_width}}"
        print(line)
        if row.seed_label == "avg":
            print()


def write_merged_csv(benchmarks: list[str], rows: list[MergedRow], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["K", "seed"]
    for b in benchmarks:
        header += [f"{b}_max_regret", f"{b}_inertia"]
    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for row in rows:
            line = [row.k_label, row.seed_label]
            for b in benchmarks:
                max_regret, inertia = row.values[b]
                line += [
                    "" if max_regret is None else max_regret,
                    "" if inertia is None else inertia,
                ]
            writer.writerow(line)


def _escape_latex(text: str) -> str:
    return text.replace("_", "\\_")


def build_latex_table(
    benchmarks: list[str], rows: list[MergedRow], sizes: dict[str, int]
) -> str:
    num_benchmarks = len(benchmarks)
    col_spec = "cc" + "cc" * num_benchmarks

    name_cells = " & ".join(
        f"\\multicolumn{{2}}{{c}}{{{_escape_latex(b)}}}" for b in benchmarks
    )
    cmidrules = " ".join(
        f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(num_benchmarks)
    )
    size_cells = " & ".join(
        f"\\multicolumn{{2}}{{c}}{{$|S| = {sizes[b]}$}}" for b in benchmarks
    )
    subheader_cells = " & ".join("max-regret & inertia" for _ in benchmarks)

    lines = [
        "% Requires \\usepackage{booktabs} in the document preamble.",
        "\\begin{table}[t]",
        "  \\centering",
        f"  \\begin{{tabular}}{{{col_spec}}}",
        "    \\toprule",
        f"     &  & {name_cells} \\\\",
        f"    {cmidrules}",
        f"     &  & {size_cells} \\\\",
        f"    K & seed & {subheader_cells} \\\\",
        "    \\midrule",
    ]
    for i, row in enumerate(rows):
        value_cells = " & ".join(
            f"\\textbf{{{_fmt(row.values[b][0])}}} & {_fmt(row.values[b][1])}" for b in benchmarks
        )
        lines.append(f"    {row.k_label} & {row.seed_label} & {value_cells} \\\\")
        if row.seed_label == "avg" and i != len(rows) - 1:
            lines.append("    \\midrule")
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\caption{Merged benchmark results.}",
        "  \\label{tab:merged-results}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def build_ranked_rows(
    benchmarks: list[str], ranked: dict[str, dict[int, float] | None]
) -> list[RankedRow]:
    all_ks = sorted({k for values in ranked.values() if values is not None for k in values})
    return [(k, {b: (ranked[b] or {}).get(k) for b in benchmarks}) for k in all_ks]


def print_ranked_table(benchmarks: list[str], rows: list[RankedRow]) -> None:
    col_width = 12
    print(f"{'K':>3}" + "".join(f" {b:>{col_width}}" for b in benchmarks))
    for k, values in rows:
        print(f"{k:>3}" + "".join(f" {_fmt(values[b]):>{col_width}}" for b in benchmarks))


def write_ranked_csv(benchmarks: list[str], rows: list[RankedRow], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["K", *(f"{b}_avg_max_regret" for b in benchmarks)])
        for k, values in rows:
            writer.writerow([k, *("" if values[b] is None else values[b] for b in benchmarks)])


def build_ranked_latex_table(
    benchmarks: list[str], rows: list[RankedRow], sizes: dict[str, int]
) -> str:
    name_cells = " & ".join(_escape_latex(b) for b in benchmarks)
    size_cells = " & ".join(f"$|S| = {sizes[b]}$" for b in benchmarks)
    lines = [
        "% Requires \\usepackage{booktabs} in the document preamble.",
        "\\begin{table}[t]",
        "  \\centering",
        f"  \\begin{{tabular}}{{r{'c' * len(benchmarks)}}}",
        "    \\toprule",
        f"     & {name_cells} \\\\",
        f"    K & {size_cells} \\\\",
        "    \\midrule",
    ]
    for k, values in rows:
        lines.append(f"    {k} & " + " & ".join(_fmt(values[b]) for b in benchmarks) + " \\\\")
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\caption{Empirical max regret of the ranked portfolios, averaged over the seeds.}",
        "  \\label{tab:merged-ranked-results}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def write_latex_table(latex: str, latex_path: Path) -> None:
    latex_path.parent.mkdir(parents=True, exist_ok=True)
    latex_path.write_text(latex + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "benchmarks",
        nargs="+",
        help="Benchmark names to merge, e.g. coin-toss uav-large. Column order "
        "follows the order given here.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=RESULTS_ROOT,
        help=f"Root results directory (default: {RESULTS_ROOT}).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=RESULTS_ROOT / "merged_summary.csv",
        help="Output CSV path (default: %(default)s).",
    )
    parser.add_argument(
        "--latex",
        type=Path,
        default=RESULTS_ROOT / "merged_summary.tex",
        help="Output LaTeX table path (default: %(default)s).",
    )
    parser.add_argument(
        "--ranked-csv",
        type=Path,
        default=RESULTS_ROOT / "merged_ranked_summary.csv",
        help="Output CSV path of the ranked-portfolio table (default: %(default)s).",
    )
    parser.add_argument(
        "--ranked-latex",
        type=Path,
        default=RESULTS_ROOT / "merged_ranked_summary.tex",
        help="Output LaTeX path of the ranked-portfolio table (default: %(default)s).",
    )
    args = parser.parse_args()

    data = {}
    minimax: dict[str, float | None] = {}
    ranked: dict[str, dict[int, float] | None] = {}
    sizes: dict[str, int] = {}
    for benchmark in args.benchmarks:
        summary_path = find_summary_path(args.results_root, benchmark)
        data[benchmark] = read_benchmark_summary(summary_path)
        minimax[benchmark] = read_benchmark_minimax_empirical(summary_path)
        ranked[benchmark] = read_benchmark_ranked_empirical(summary_path)
        sizes[benchmark] = read_benchmark_num_states(summary_path)

    rows = build_merged_rows(args.benchmarks, data, minimax)
    print_merged_table(args.benchmarks, rows)
    write_merged_csv(args.benchmarks, rows, args.csv)
    print(f"\nwrote {args.csv}")

    latex = build_latex_table(args.benchmarks, rows, sizes)
    write_latex_table(latex, args.latex)
    print(f"wrote {args.latex}")

    ranked_rows = build_ranked_rows(args.benchmarks, ranked)
    if not ranked_rows:
        print("\nno ranked_empirical_eval group in any summary; ranked table not written")
        return
    print("\nranked portfolios (avg-max):")
    print_ranked_table(args.benchmarks, ranked_rows)
    write_ranked_csv(args.benchmarks, ranked_rows, args.ranked_csv)
    print(f"\nwrote {args.ranked_csv}")
    ranked_latex = build_ranked_latex_table(args.benchmarks, ranked_rows, sizes)
    write_latex_table(ranked_latex, args.ranked_latex)
    print(f"wrote {args.ranked_latex}")


if __name__ == "__main__":
    main()
