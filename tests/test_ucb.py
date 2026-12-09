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
import sys

import numpy as np
import pytest

from robust_regret.planning.policy_portfolio_synthesis import PolicyPortfolio
from robust_regret.portfolio_evaluation.ucb import UCBResult, ucb_portfolio_deployment

_RETURN_MIN = -2.0
_RETURN_MAX = 3.0


class _ScriptedGen:
    def __init__(self, returns: dict[int, list[float]]) -> None:
        self.returns = returns
        self.calls: list[tuple[int, int, float]] = []
        self._cursor = {arm: 0 for arm in returns}

    def get_return(self, policy: np.ndarray, horizon: int, discount: float) -> float:
        arm = int(policy[0])
        self.calls.append((arm, horizon, discount))
        sequence = self.returns[arm]
        value = sequence[self._cursor[arm] % len(sequence)]
        self._cursor[arm] += 1
        return value


class _RecordingStdout:
    def __init__(self) -> None:
        self.text = ""
        self.flush_count = 0

    def write(self, text: str) -> int:
        self.text += text
        return len(text)

    def flush(self) -> None:
        self.flush_count += 1


def _portfolio(num_arms: int) -> PolicyPortfolio:
    return [np.array([arm]) for arm in range(num_arms)]


def _deploy(
    gen: _ScriptedGen,
    return_min: float,
    return_max: float,
    error: float,
    max_steps: int,
    horizon: int = 4,
    discount: float = 0.5,
    progress_every: int = 0,
) -> UCBResult:
    return ucb_portfolio_deployment(
        gen=gen,
        portfolio=_portfolio(num_arms=len(gen.returns)),
        horizon=horizon,
        discount=discount,
        return_min=return_min,
        return_max=return_max,
        error=error,
        max_steps=max_steps,
        progress_every=progress_every,
    )


def test_warm_up_pulls_each_arm_once_in_index_order_and_recommends_among_pulled_arms() -> None:
    gen = _ScriptedGen({0: [-0.5], 1: [-0.25], 2: [2.0]})

    result = _deploy(
        gen=gen, return_min=-1.0, return_max=3.0, error=100.0, max_steps=5, horizon=7, discount=0.35
    )

    assert result.pulled.tolist() == [0, 1, 2]
    assert result.recommended.tolist() == [0, 1, 2]
    assert result.num_iterations == 3
    assert result.deployed == 2
    assert gen.calls == [(0, 7, 0.35), (1, 7, 0.35), (2, 7, 0.35)]


@pytest.mark.parametrize(
    ("error", "max_steps", "expected_pulled"),
    [
        pytest.param(11.4, 10, [0, 1], id="stops-at-the-first-check"),
        pytest.param(11.2, 1, [0, 1, 0], id="does-not-stop-at-the-first-check"),
        pytest.param(11.0, 10, [0, 1, 0], id="stops-at-the-second-check"),
        pytest.param(10.5, 2, [0, 1, 0, 0], id="does-not-stop-at-the-second-check"),
    ],
)
def test_stop_rule_compares_the_lower_bound_of_the_best_arm_with_the_other_upper_bounds(
    error: float, max_steps: int, expected_pulled: list[int]
) -> None:
    gen = _ScriptedGen({0: [2.5], 1: [-1.0]})

    result = _deploy(
        gen=gen, return_min=_RETURN_MIN, return_max=_RETURN_MAX, error=error, max_steps=max_steps
    )

    assert result.pulled.tolist() == expected_pulled
    assert result.recommended.tolist() == [0] * len(expected_pulled)
    assert result.num_iterations == len(expected_pulled)
    assert result.deployed == 0
    assert result.deployed == int(result.recommended[-1])


def test_step_budget_gives_at_most_k_plus_max_steps_pulls_and_ties_go_to_the_lowest_index() -> None:
    gen = _ScriptedGen({0: [1.0], 1: [1.0], 2: [1.0]})

    result = _deploy(gen=gen, return_min=0.0, return_max=2.0, error=0.0, max_steps=3)

    assert result.pulled.tolist() == [0, 1, 2, 0, 1, 2]
    assert result.recommended.tolist() == [0] * 6
    assert result.num_iterations == 6
    assert result.deployed == 0


def test_ties_for_the_best_lower_bound_go_to_the_lowest_index() -> None:
    gen = _ScriptedGen({0: [0.0], 1: [1.0], 2: [1.0]})

    result = _deploy(gen=gen, return_min=0.0, return_max=2.0, error=100.0, max_steps=5)

    assert result.pulled.tolist() == [0, 1, 2]
    assert result.recommended.tolist() == [0, 1, 1]
    assert result.deployed == 1


def test_budget_running_out_deploys_the_arm_with_the_best_lower_bound() -> None:
    gen = _ScriptedGen({0: [3.0, -2.0], 1: [1.0]})

    result = _deploy(gen=gen, return_min=_RETURN_MIN, return_max=4.0, error=0.0, max_steps=2)

    assert result.pulled.tolist() == [0, 1, 0, 1]
    assert result.recommended.tolist() == [0, 0, 0, 1]
    assert result.num_iterations == 4
    assert result.deployed == 1
    assert result.deployed == int(result.recommended[-1])


def test_recommendation_prefers_the_higher_lower_bound_over_the_higher_sample_mean() -> None:
    gen = _ScriptedGen({0: [0.635], 1: [1.0, 1.0, 0.0, 0.0]})

    result = _deploy(gen=gen, return_min=0.0, return_max=1.0, error=0.0, max_steps=5)

    assert result.pulled.tolist() == [0, 1, 1, 0, 1, 0, 1]
    assert result.recommended.tolist() == [0, 1, 1, 1, 1, 1, 1]
    assert result.deployed == 1


def test_stop_deploys_the_arm_with_the_best_lower_bound_not_the_best_sample_mean(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gen = _ScriptedGen({0: [0.5], 1: [0.55, 0.35]})

    result = _deploy(
        gen=gen, return_min=0.0, return_max=1.0, error=2.85, max_steps=10, progress_every=1
    )

    assert capsys.readouterr().out.splitlines()[-1].startswith("k=2 t=1/10 a_hat=0 ")
    assert result.pulled.tolist() == [0, 1, 1]
    assert result.recommended.tolist() == [0, 1, 1]
    assert result.deployed == 1


@pytest.mark.parametrize(
    ("second_return", "expected_arm"),
    [
        pytest.param(1.8, 0, id="gap-3.9-n-is-not-2"),
        pytest.param(0.4, 1, id="gap-4.6-n-is-not-4"),
    ],
)
def test_recommendation_after_the_pull_of_step_t_uses_n_equal_to_k_plus_t_plus_1(
    second_return: float, expected_arm: int
) -> None:
    gen = _ScriptedGen({0: [10.0, second_return], 1: [9.8]})

    result = _deploy(gen=gen, return_min=0.0, return_max=10.0, error=0.0, max_steps=1)

    assert result.pulled.tolist() == [0, 1, 0]
    assert result.recommended.tolist() == [0, 0, expected_arm]


@pytest.mark.parametrize("excess", [0.0, 2.5e-9])
def test_returns_inside_the_bounds_plus_the_tolerance_are_accepted(excess: float) -> None:
    gen = _ScriptedGen({0: [_RETURN_MAX + excess], 1: [_RETURN_MIN - excess]})

    result = _deploy(
        gen=gen, return_min=_RETURN_MIN, return_max=_RETURN_MAX, error=100.0, max_steps=5
    )

    assert result.pulled.tolist() == [0, 1]


@pytest.mark.parametrize(
    "returns",
    [
        pytest.param({0: [1.0], 1: [3.5]}, id="warm-up-above-the-upper-bound"),
        pytest.param({0: [-2.5], 1: [0.0]}, id="warm-up-below-the-lower-bound"),
        pytest.param({0: [3.0 + 7.5e-9], 1: [0.0]}, id="just-above-the-tolerance"),
        pytest.param({0: [0.0], 1: [-2.0 - 7.5e-9]}, id="just-below-the-tolerance"),
        pytest.param({0: [2.5, 9.0], 1: [-1.0]}, id="in-the-main-loop"),
    ],
)
def test_a_return_outside_the_bounds_raises_value_error(returns: dict[int, list[float]]) -> None:
    gen = _ScriptedGen(returns)

    with pytest.raises(ValueError):
        _deploy(gen=gen, return_min=_RETURN_MIN, return_max=_RETURN_MAX, error=0.0, max_steps=5)


_VALID_ARGUMENTS: dict[str, float | int] = {
    "return_min": -2.0,
    "return_max": 3.0,
    "error": 0.5,
    "max_steps": 4,
    "horizon": 6,
    "progress_every": 10,
}


@pytest.mark.parametrize(
    ("num_arms", "overrides"),
    [
        pytest.param(1, {}, id="one-arm"),
        pytest.param(0, {}, id="no-arms"),
        pytest.param(2, {"return_min": 1.0, "return_max": 1.0}, id="empty-return-range"),
        pytest.param(2, {"return_min": 2.0, "return_max": 1.0}, id="reversed-return-range"),
        pytest.param(2, {"error": -0.1}, id="negative-error"),
        pytest.param(2, {"max_steps": 0}, id="no-steps"),
        pytest.param(2, {"horizon": 0}, id="horizon-below-one"),
        pytest.param(2, {"progress_every": -1}, id="negative-progress-period"),
    ],
)
def test_invalid_input_raises_value_error_before_the_first_pull(
    num_arms: int, overrides: dict[str, float | int]
) -> None:
    gen = _ScriptedGen({arm: [0.5] for arm in range(num_arms)})

    with pytest.raises(ValueError):
        _deploy(gen=gen, **{**_VALID_ARGUMENTS, **overrides})

    assert gen.calls == []


def test_progress_line_has_the_documented_format_and_is_flushed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout = _RecordingStdout()
    monkeypatch.setattr(sys, "stdout", stdout)
    gen = _ScriptedGen({0: [2.5], 1: [-1.0]})

    _deploy(
        gen=gen,
        return_min=_RETURN_MIN,
        return_max=_RETURN_MAX,
        error=11.4,
        max_steps=10,
        progress_every=1,
    )

    assert stdout.text == "k=2 t=0/10 a_hat=0 L[a_hat]=-4.91152 max_other_U-eps=-4.98848\n"
    assert stdout.flush_count >= 1


def test_progress_line_is_printed_every_progress_every_steps(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gen = _ScriptedGen({0: [1.0], 1: [0.5]})

    _deploy(gen=gen, return_min=0.0, return_max=2.0, error=0.0, max_steps=5, progress_every=2)

    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "k=2 t=0/5 a_hat=0 L[a_hat]=-1.96461 max_other_U-eps=3.46461",
        "k=2 t=2/5 a_hat=0 L[a_hat]=-1.53727 max_other_U-eps=3.03727",
        "k=2 t=4/5 a_hat=0 L[a_hat]=-0.97277 max_other_U-eps=3.28992",
    ]


def test_progress_every_zero_turns_the_progress_line_off(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gen = _ScriptedGen({0: [1.0], 1: [0.5]})

    _deploy(gen=gen, return_min=0.0, return_max=2.0, error=0.0, max_steps=5, progress_every=0)

    assert capsys.readouterr().out == ""


def test_progress_line_default_period_is_100_000_steps(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gen = _ScriptedGen({0: [1.0], 1: [0.5]})

    ucb_portfolio_deployment(
        gen=gen,
        portfolio=_portfolio(num_arms=2),
        horizon=4,
        discount=0.5,
        return_min=0.0,
        return_max=2.0,
        error=0.0,
        max_steps=3,
    )

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("k=2 t=0/3 ")
