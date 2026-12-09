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
import pytest

from robust_regret.benchmarks import get_appendix_b_model, get_two_state_chain
from robust_regret.planning.solvers import classic_value_iter

GAMMA_APPENDIX_B = 0.5


def _appendix_b_indices(array_mdp):
    return (
        array_mdp.state_by_label["s0"],
        array_mdp.state_by_label["s1"],
        array_mdp.state_by_label["s2"],
    )


def _v0_formula(p: float) -> float:
    return (8 * p + 4) / (7 * p + 8)


def _w0_formula(p: float) -> float:
    return (-4 * p - 8) / (3 * p + 4)


@pytest.mark.parametrize("p", [0.05, 0.3, 0.6, 0.95])
def test_appendix_b_vi_picks_the_better_of_the_two_policies(p: float) -> None:
    parametric_mdp = get_appendix_b_model().model
    array_mdp = parametric_mdp.instantiate({"p": p})
    s0, _s1, _s2 = _appendix_b_indices(array_mdp)

    policy, values = classic_value_iter(array_mdp, GAMMA_APPENDIX_B, tol=1e-12)

    expected_value = max(_v0_formula(p), _w0_formula(p))
    assert values[s0] == pytest.approx(expected_value, abs=1e-6)

    expected_action = "b" if _v0_formula(p) >= _w0_formula(p) else "a"
    assert policy[s0] == array_mdp.action_by_label[(s0, expected_action)]


GAMMA_CHAIN = 0.9


@pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_two_state_chain_closed_form(p: float) -> None:
    parametric_mdp = get_two_state_chain().model
    array_mdp = parametric_mdp.instantiate({"p": p})

    policy, values = classic_value_iter(array_mdp, GAMMA_CHAIN, tol=1e-12)
    expected = GAMMA_CHAIN * p / (1 - GAMMA_CHAIN * (1 - p))
    assert values[array_mdp.initial_state] == pytest.approx(expected, abs=1e-8)

    assert policy[array_mdp.initial_state] == 0
