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
import itertools

import numpy as np
from stormvogel.parametric.region import RectangularRegion

type Cell = RectangularRegion
type ParameterDomain = RectangularRegion


def midpoint(region: RectangularRegion) -> dict[str, float]:
    return {name: (lo + hi) / 2 for name, (lo, hi) in region.bounds.items()}


def split_grid(domain: RectangularRegion, num_bins: int) -> list[RectangularRegion]:
    if num_bins < 1:
        raise ValueError(f"num_bins must be at least 1, got {num_bins}.")
    param_names = list(domain.bounds.keys())
    if num_bins > 1 and not param_names:
        raise ValueError("Cannot split a domain with no parameters.")

    per_param_bins: list[list[tuple[float, float]]] = []
    for name in param_names:
        lo, hi = domain.bounds[name]
        edges = np.linspace(lo, hi, num_bins + 1)
        per_param_bins.append(
            [(float(edges[i]), float(edges[i + 1])) for i in range(num_bins)]
        )

    return [
        RectangularRegion(dict(zip(param_names, combo, strict=True)))
        for combo in itertools.product(*per_param_bins)
    ]


def sample(domain: RectangularRegion, rng: np.random.Generator) -> dict[str, float]:
    return {
        name: float(rng.uniform(lo, hi)) for name, (lo, hi) in domain.bounds.items()
    }


def cell_of(cells: list[RectangularRegion], valuation: dict[str, float]) -> int:
    for index, cell in enumerate(cells):
        if cell.contains(valuation):
            return index
    raise ValueError(f"No cell contains valuation {valuation}.")
