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
import numpy as np
import pytest

from robust_regret.benchmarks import get_appendix_b_model
from robust_regret.planning.solvers import classic_policy_eval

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


@pytest.mark.parametrize("p", [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
def test_appendix_b_policy_values_match_closed_form(p: float) -> None:
    parametric_mdp = get_appendix_b_model().model
    array_mdp = parametric_mdp.instantiate({"p": p})
    s0, s1, s2 = _appendix_b_indices(array_mdp)

    policy_b = np.zeros(array_mdp.num_states, dtype=int)
    policy_b[s0] = array_mdp.action_by_label[(s0, "b")]
    policy_b[s1] = array_mdp.action_by_label[(s1, "a")]
    policy_b[s2] = array_mdp.action_by_label[(s2, "a")]
    v = classic_policy_eval(array_mdp, policy_b, GAMMA_APPENDIX_B)
    assert v[s0] == pytest.approx(_v0_formula(p), abs=1e-8)

    policy_a = np.zeros(array_mdp.num_states, dtype=int)
    policy_a[s0] = array_mdp.action_by_label[(s0, "a")]
    policy_a[s1] = array_mdp.action_by_label[(s1, "a")]
    policy_a[s2] = array_mdp.action_by_label[(s2, "a")]
    w = classic_policy_eval(array_mdp, policy_a, GAMMA_APPENDIX_B)
    assert w[s0] == pytest.approx(_w0_formula(p), abs=1e-8)
