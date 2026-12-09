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
import pytest
from stormvogel.parametric.region import RectangularRegion

from robust_regret.domain import cell_of, midpoint, sample, split_grid


def _box(dim: int) -> RectangularRegion:
    return RectangularRegion({f"p{i}": (0.0, 1.0) for i in range(dim)})


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("num_bins", range(1, 5))
def test_split_grid_cell_count(dim: int, num_bins: int) -> None:
    cells = split_grid(_box(dim), num_bins)
    assert len(cells) == num_bins**dim


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("num_bins", range(1, 5))
def test_split_grid_tiles_without_overlap(dim: int, num_bins: int) -> None:
    cells = split_grid(_box(dim), num_bins)

    def volume(c: RectangularRegion) -> float:
        return float(np.prod([hi - lo for lo, hi in c.bounds.values()]))

    assert sum(volume(c) for c in cells) == pytest.approx(1.0)

    rng = np.random.default_rng(0)
    for _ in range(200):
        valuation = sample(_box(dim), rng)
        containing = [c for c in cells if c.contains(valuation)]
        assert len(containing) >= 1


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("num_bins", range(1, 5))
def test_split_grid_cells_pairwise_disjoint_by_bounds(dim: int, num_bins: int) -> None:
    cells = split_grid(_box(dim), num_bins)
    for a, b in itertools.combinations(cells, 2):
        assert any(
            a.bounds[k][1] <= b.bounds[k][0] or b.bounds[k][1] <= a.bounds[k][0]
            for k in a.bounds
        )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_split_grid_bins_each_dimension_uniformly(dim: int) -> None:
    num_bins = 3
    cells = split_grid(_box(dim), num_bins)
    assert len(cells) == num_bins**dim
    for cell in cells:
        for lo, hi in cell.bounds.values():
            assert hi - lo == pytest.approx(1.0 / num_bins)


def test_split_grid_rejects_less_than_one_bin() -> None:
    with pytest.raises(ValueError):
        split_grid(_box(2), 0)


def test_midpoint() -> None:
    region = RectangularRegion({"p": (0.0, 1.0), "q": (2.0, 4.0)})
    assert midpoint(region) == {"p": 0.5, "q": 3.0}


def test_sample_is_within_bounds() -> None:
    region = RectangularRegion({"p": (0.1, 0.9), "q": (-1.0, 1.0)})
    rng = np.random.default_rng(42)
    for _ in range(100):
        valuation = sample(region, rng)
        assert region.contains(valuation)


def test_cell_of() -> None:
    cells = split_grid(_box(1), 4)
    assert cell_of(cells, {"p0": 0.0}) == 0
    assert cell_of(cells, {"p0": 1.0}) == 3
    assert cell_of(cells, {"p0": 0.99}) == 3


def test_cell_of_raises_when_no_cell_contains() -> None:
    cells = split_grid(_box(1), 2)
    with pytest.raises(ValueError):
        cell_of(cells, {"p0": 5.0})
