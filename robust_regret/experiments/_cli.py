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


def add_benchmark_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--benchmark",
        type=str,
        required=True,
        help="pMDP benchmark name; every stage needs it to locate the run directory.",
    )


def add_sparse_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sparse",
        action="store_true",
        help=(
            "Use the sparse MDP representation and solvers "
            "(robust_regret.planning.sparse_solvers) instead of the dense path -- for "
            "benchmarks too large for a dense (num_states, max_actions, num_states) "
            "tensor. Produces identical policies/values to the dense path; only the "
            "representation differs. Must be passed consistently to every stage of a "
            "given run -- cache filenames are NOT keyed on it, so a dense and a sparse "
            "run of the same benchmark share the same run directory and will silently "
            "read/reuse each other's cache files if interleaved. Never mix --sparse and "
            "no-'--sparse' runs of the same benchmark; use separate benchmark names or "
            "clear working_dir/results/{benchmark} between them instead."
        ),
    )
