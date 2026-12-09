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

from robust_regret.experiments._cli import add_benchmark_arg
from robust_regret.experiments.config import build_task_grid


def list_k_seed_pairs(benchmark_name: str, min_k: int = 1) -> None:
    for k, seed in build_task_grid(benchmark_name, min_k=min_k):
        print(f"{k} {seed}")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_benchmark_arg(parser)
    parser.add_argument(
        "--min-k",
        type=int,
        default=1,
        help="List only the pairs whose portfolio size K is at least this value.",
    )
    args = parser.parse_args()

    list_k_seed_pairs(args.benchmark, min_k=args.min_k)


if __name__ == "__main__":
    main()
