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

from robust_regret.benchmarks import get_benchmark, list_benchmarks
from robust_regret.visualization import render_benchmark


def _parse_valuation(raw: str) -> dict[str, float]:
    valuation = {}
    for part in raw.split(","):
        name, _, value = part.partition("=")
        valuation[name.strip()] = float(value)
    return valuation


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a benchmark's MDP graph for inspection.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--benchmark", choices=list_benchmarks(), help="Benchmark name to render.")
    group.add_argument(
        "--list", action="store_true", help="Print available benchmark names and exit."
    )
    parser.add_argument(
        "--valuation",
        default=None,
        help='Parameter valuation, e.g. "p=0.6,p2=0.3" (default: domain midpoint). '
        "Ignored if --parametric is given.",
    )
    parser.add_argument(
        "--parametric",
        action="store_true",
        help="Render the model uninstantiated, printing its symbolic parametric "
        "transitions instead of numeric probabilities (ignores --valuation). "
        "No-op if the benchmark has no parameters.",
    )
    parser.add_argument(
        "--out-dir",
        default="working_dir/viz",
        help="Output directory root; the graph is written under <out-dir>/<benchmark>/.",
    )
    args = parser.parse_args()

    if args.list:
        for name in list_benchmarks():
            print(name)
        return

    try:
        benchmark = get_benchmark(args.benchmark)
    except NotImplementedError:
        print(f"{args.benchmark}: bigger model, not visualisable (loader not yet implemented).")
        return

    if args.parametric:
        valuation = None
    elif args.valuation:
        valuation = _parse_valuation(args.valuation)
    else:
        valuation = None
    out_dir = Path(args.out_dir) / benchmark.name
    written = render_benchmark(
        benchmark.model, benchmark.domain, out_dir, valuation=valuation, parametric=args.parametric
    )
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
