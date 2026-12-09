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
from fractions import Fraction

import numpy as np
import pytest
from stormvogel import parametric

from robust_regret.array_mdp import ArrayMDP, count_deterministic_policies, realized_reward
from robust_regret.benchmarks import (
    get_appendix_b_model,
    get_asymmetric_reward_model,
    get_single_coin,
    get_studying_model,
    get_two_state_chain,
)
from robust_regret.benchmarks._rewards import _find_state

PARAM_VALUES = {"p_study": Fraction(9, 10), "p_no_study": Fraction(2, 5)}


def test_instantiate_matches_get_instantiated_model_directly() -> None:
    parametric_mdp = get_studying_model().model
    model = parametric_mdp.model

    via_wrapper = parametric_mdp.instantiate(PARAM_VALUES)
    via_stormvogel_directly = ArrayMDP.from_stormvogel(
        model.get_instantiated_model(PARAM_VALUES)
    )

    assert via_wrapper == via_stormvogel_directly


def test_instantiate_produces_expected_probabilities() -> None:
    parametric_mdp = get_studying_model().model
    array_mdp = parametric_mdp.instantiate(PARAM_VALUES)

    did_study = array_mdp.state_by_label["did_study"]
    did_not_study = array_mdp.state_by_label["did_not_study"]
    pass_index = array_mdp.state_by_label["pass"]
    fail_index = array_mdp.state_by_label["fail"]

    take_test = array_mdp.action_by_label[(did_study, "take_test")]
    row = array_mdp.transition_prob[did_study, take_test]
    assert row[pass_index] == pytest.approx(0.9)
    assert row[fail_index] == pytest.approx(0.1)

    take_test = array_mdp.action_by_label[(did_not_study, "take_test")]
    row = array_mdp.transition_prob[did_not_study, take_test]
    assert row[pass_index] == pytest.approx(0.4)
    assert row[fail_index] == pytest.approx(0.6)


@pytest.mark.parametrize(
    "get_model,valuation",
    [
        (get_two_state_chain, {"p": 0.37}),
        (get_appendix_b_model, {"p": 0.6}),
        (get_single_coin, {"p": 0.8}),
    ],
)
def test_row_sums_to_one(get_model, valuation: dict[str, float]) -> None:
    parametric_mdp = get_model().model
    array_mdp = parametric_mdp.instantiate(valuation)
    real_action = array_mdp.reward > -np.inf
    row_sums = array_mdp.transition_prob.sum(axis=2)
    assert row_sums[real_action] == pytest.approx(np.ones(real_action.sum()))


def test_appendix_b_matches_hand_written_table() -> None:
    bench = get_appendix_b_model()
    parametric_mdp, domain = bench.model, bench.domain
    assert domain.bounds == {"p": (0.0, 1.0)}

    p = 0.4
    array_mdp = parametric_mdp.instantiate({"p": p})
    s0 = array_mdp.state_by_label["s0"]
    s1 = array_mdp.state_by_label["s1"]
    s2 = array_mdp.state_by_label["s2"]

    a_idx = array_mdp.action_by_label[(s0, "a")]
    b_idx = array_mdp.action_by_label[(s0, "b")]
    expected_row_a = np.zeros(array_mdp.num_states)
    expected_row_a[[s1, s2]] = [0.5, 0.5]
    expected_row_b = np.zeros(array_mdp.num_states)
    expected_row_b[[s1, s2]] = [0.25, 0.75]
    assert array_mdp.transition_prob[s0, a_idx] == pytest.approx(expected_row_a)
    assert array_mdp.transition_prob[s0, b_idx] == pytest.approx(expected_row_b)
    assert array_mdp.reward[s0, a_idx] == pytest.approx(-1.0)
    assert array_mdp.reward[s0, b_idx] == pytest.approx(1.0)

    a_idx_s1 = array_mdp.action_by_label[(s1, "a")]
    expected_row_s1 = np.zeros(array_mdp.num_states)
    expected_row_s1[[s0, s1]] = [p, 1 - p]
    assert array_mdp.transition_prob[s1, a_idx_s1] == pytest.approx(expected_row_s1)
    assert array_mdp.reward[s1, a_idx_s1] == pytest.approx(-2.0)

    a_idx_s2 = array_mdp.action_by_label[(s2, "a")]
    expected_row_s2 = np.zeros(array_mdp.num_states)
    expected_row_s2[s2] = 1.0
    assert array_mdp.transition_prob[s2, a_idx_s2] == pytest.approx(expected_row_s2)
    assert array_mdp.reward[s2, a_idx_s2] == pytest.approx(0.0)


def test_arrays_are_dense_numpy_tensors() -> None:
    parametric_mdp = get_appendix_b_model().model
    array_mdp = parametric_mdp.instantiate({"p": 0.4})

    assert isinstance(array_mdp.transition_prob, np.ndarray)
    assert array_mdp.transition_prob.ndim == 3
    assert np.issubdtype(array_mdp.transition_prob.dtype, np.floating)

    assert isinstance(array_mdp.reward, np.ndarray)
    assert array_mdp.reward.ndim == 2
    assert np.issubdtype(array_mdp.reward.dtype, np.floating)

    assert np.any(np.isneginf(array_mdp.reward)), (
        "appendix B has states with fewer actions than max"
    )


def test_labels_are_direct_dicts_no_joining() -> None:
    parametric_mdp = get_appendix_b_model().model
    array_mdp = parametric_mdp.instantiate({"p": 0.4})

    assert isinstance(array_mdp.state_by_label, dict)
    assert isinstance(array_mdp.action_by_label, dict)
    assert array_mdp.state_by_label["s0"] == array_mdp.state_by_label["init"]
    for key in array_mdp.state_by_label:
        assert "," not in key
    assert all(isinstance(k, tuple) and len(k) == 2 for k in array_mdp.action_by_label)


def test_padded_actions_are_never_selected_by_value_iteration() -> None:
    from robust_regret.planning.solvers import classic_value_iter

    parametric_mdp = get_appendix_b_model().model
    array_mdp = parametric_mdp.instantiate({"p": 0.4})
    policy, values = classic_value_iter(array_mdp, discount=0.5, tol=1e-12)

    rows = np.arange(array_mdp.num_states)
    assert np.all(array_mdp.reward[rows, policy] > -np.inf)
    assert np.all(np.isfinite(values))


@pytest.mark.parametrize("p_value", [0.0, 0.2, 0.5, 0.7, 1.0])
def test_reward_averaging_matches_hand_computed_expectation(p_value: float) -> None:
    parametric_mdp = get_asymmetric_reward_model().model
    array_mdp = parametric_mdp.instantiate({"p": p_value})

    start = array_mdp.state_by_label["start"]
    act = array_mdp.action_by_label[(start, "act")]

    expected = p_value * 10.0 + (1 - p_value) * (-4.0)
    assert array_mdp.reward[start, act] == pytest.approx(expected)


def test_reward_averaging_matches_independently_reconstructed_sum() -> None:
    parametric_mdp = get_asymmetric_reward_model().model
    model = parametric_mdp.model
    p_value = 0.3728
    array_mdp = parametric_mdp.instantiate({"p": p_value})

    start = array_mdp.state_by_label["start"]
    act = array_mdp.action_by_label[(start, "act")]
    good = array_mdp.state_by_label["good"]
    bad = array_mdp.state_by_label["bad"]

    prob_good = array_mdp.transition_prob[start, act, good]
    prob_bad = array_mdp.transition_prob[start, act, bad]
    assert prob_good == pytest.approx(p_value)
    assert prob_bad == pytest.approx(1 - p_value)

    instantiated = model.get_instantiated_model({"p": p_value})
    reward_model = instantiated.rewards[0]
    start_state = _find_state(instantiated, "start")
    good_state = _find_state(instantiated, "good")
    bad_state = _find_state(instantiated, "bad")
    act_action = next(
        action for action, _ in instantiated.transitions[start_state] if action.label == "act"
    )

    reconstructed = prob_good * realized_reward(
        reward_model, start_state, act_action, good_state
    ) + prob_bad * realized_reward(reward_model, start_state, act_action, bad_state)

    assert array_mdp.reward[start, act] == pytest.approx(reconstructed)


def test_transition_rewards_are_concrete_on_an_uninstantiated_parametric_model() -> None:
    model = get_asymmetric_reward_model().model.model
    assert model.is_parametric()

    start = _find_state(model, "start")
    good = _find_state(model, "good")
    bad = _find_state(model, "bad")
    act_action = next(a for a, _ in model.transitions[start] if a.label == "act")
    reward_model = model.rewards[0]

    r_good = reward_model.get_transition_reward(start, act_action, good)
    r_bad = reward_model.get_transition_reward(start, act_action, bad)
    assert not parametric.is_parametric(r_good)
    assert not parametric.is_parametric(r_bad)
    assert float(r_good) == pytest.approx(10.0)
    assert float(r_bad) == pytest.approx(-4.0)


def test_array_mdp_refuses_an_uninstantiated_parametric_model() -> None:
    model = get_asymmetric_reward_model().model.model
    with pytest.raises(TypeError):
        ArrayMDP.from_stormvogel(model)


def test_count_deterministic_policies_does_not_overflow_int64() -> None:
    reward = np.zeros((100, 7))
    expected = 7**100
    assert count_deterministic_policies(reward) == expected
    assert expected > np.iinfo(np.int64).max
