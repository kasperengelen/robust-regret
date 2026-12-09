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
from stormvogel.parametric.region import RectangularRegion

from robust_regret.benchmarks import (
    get_appendix_b_model,
    get_single_coin,
    get_two_state_chain,
)
from robust_regret.planning.solvers import robust_eval_suilen_interval, robust_eval_value_iter


def _greedy_deterministic_policy(array_mdp) -> np.ndarray:
    return np.zeros(array_mdp.num_states, dtype=int)


@pytest.mark.parametrize(
    "get_model,bounds",
    [
        (get_appendix_b_model, (0.0, 1.0)),
        (get_appendix_b_model, (0.2, 0.7)),
        (get_two_state_chain, (0.1, 0.9)),
        (get_single_coin, (0.1, 0.9)),
    ],
)
def test_suilen_matches_robust_value_iter(get_model, bounds) -> None:
    parametric_mdp = get_model().model
    region = RectangularRegion({"p": bounds})

    interval_mdp = parametric_mdp.instantiate_interval(region)
    policy = _greedy_deterministic_policy(interval_mdp)

    vi_value = robust_eval_value_iter(interval_mdp, policy, discount=0.5, tol=1e-12)
    lp_value = robust_eval_suilen_interval(interval_mdp, policy, discount=0.5)

    assert lp_value == pytest.approx(vi_value, abs=1e-6)


def test_suilen_raises_without_gurobi(monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "gurobipy":
            raise ImportError("simulated missing gurobipy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    parametric_mdp = get_appendix_b_model().model
    region = RectangularRegion({"p": (0.0, 1.0)})
    interval_mdp = parametric_mdp.instantiate_interval(region)
    policy = _greedy_deterministic_policy(interval_mdp)

    with pytest.raises(RuntimeError, match="Gurobi unavailable"):
        robust_eval_suilen_interval(interval_mdp, policy, discount=0.5)


def test_suilen_size_guard_raises_before_calling_gurobi(monkeypatch) -> None:
    import robust_regret.planning.solvers as solvers_mod

    monkeypatch.setattr(solvers_mod, "GUROBI_FREE_LICENSE_LIMIT", 1)

    parametric_mdp = get_appendix_b_model().model
    region = RectangularRegion({"p": (0.0, 1.0)})
    interval_mdp = parametric_mdp.instantiate_interval(region)
    policy = _greedy_deterministic_policy(interval_mdp)

    with pytest.raises(ValueError, match="free-license limit"):
        robust_eval_suilen_interval(interval_mdp, policy, discount=0.5)
