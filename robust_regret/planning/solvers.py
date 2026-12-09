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

from robust_regret.array_mdp import ArrayMDP, IntervalMDP, Policy


def classic_value_iter(mdp: ArrayMDP, discount: float, tol: float) -> tuple[Policy, np.ndarray]:
    values = np.zeros(mdp.num_states)
    while True:
        q = mdp.reward + discount * (mdp.transition_prob @ values)
        new_values = q.max(axis=1)
        if np.max(np.abs(new_values - values)) < tol:
            values = new_values
            break
        values = new_values
    q = mdp.reward + discount * (mdp.transition_prob @ values)
    return q.argmax(axis=1), values


def classic_policy_eval(mdp: ArrayMDP, policy: Policy, discount: float) -> np.ndarray:
    rows = np.arange(mdp.num_states)
    policy_transition = mdp.transition_prob[rows, policy]
    policy_reward = mdp.reward[rows, policy]
    system = np.eye(mdp.num_states) - discount * policy_transition
    return np.asarray(np.linalg.solve(system, policy_reward), dtype=np.float64)


def _inner_min_batch(lo: np.ndarray, hi: np.ndarray, values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    lo_sorted = lo[:, order]
    hi_sorted = hi[:, order]
    values_sorted = values[order]

    capacity = hi_sorted - lo_sorted
    remaining = 1.0 - lo_sorted.sum(axis=1)
    cum_capacity_excl = np.cumsum(capacity, axis=1) - capacity
    extra = np.clip(remaining[:, np.newaxis] - cum_capacity_excl, 0.0, capacity)
    allocation_sorted = lo_sorted + extra
    return np.asarray(allocation_sorted @ values_sorted, dtype=np.float64)


def _inner_min(lo: np.ndarray, hi: np.ndarray, values: np.ndarray) -> float:
    return float(_inner_min_batch(lo[np.newaxis, :], hi[np.newaxis, :], values)[0])


def robust_eval_value_iter(
    imdp: IntervalMDP, policy: Policy, discount: float, tol: float
) -> float:
    rows = np.arange(imdp.num_states)
    policy_lo = imdp.lo[rows, policy]
    policy_hi = imdp.hi[rows, policy]
    policy_reward = imdp.reward[rows, policy]

    values = np.zeros(imdp.num_states)
    while True:
        new_values = policy_reward + discount * _inner_min_batch(policy_lo, policy_hi, values)
        if np.max(np.abs(new_values - values)) < tol:
            values = new_values
            break
        values = new_values
    return float(values[imdp.initial_state])


def robust_value_iter(
    imdp: IntervalMDP, discount: float, tol: float
) -> tuple[Policy, np.ndarray]:
    max_actions = imdp.reward.shape[1]
    lo_flat = imdp.lo.reshape(imdp.num_states * max_actions, imdp.num_states)
    hi_flat = imdp.hi.reshape(imdp.num_states * max_actions, imdp.num_states)

    def q_values(values: np.ndarray) -> np.ndarray:
        inner = _inner_min_batch(lo_flat, hi_flat, values).reshape(imdp.num_states, max_actions)
        return imdp.reward + discount * inner

    values = np.zeros(imdp.num_states)
    while True:
        new_values = q_values(values).max(axis=1)
        if np.max(np.abs(new_values - values)) < tol:
            values = new_values
            break
        values = new_values
    return q_values(values).argmax(axis=1), values


GUROBI_FREE_LICENSE_LIMIT = 2000


def robust_eval_suilen_interval(
    interval_mdp: IntervalMDP, policy: Policy, discount: float
) -> float:
    num_states = interval_mdp.num_states

    num_vars = num_states + num_states * (2 * num_states + 2)
    num_constraints = num_states + num_states * num_states
    if num_vars > GUROBI_FREE_LICENSE_LIMIT or num_constraints > GUROBI_FREE_LICENSE_LIMIT:
        raise ValueError(
            f"Suilen LP has {num_vars} variables / {num_constraints} constraints, exceeding "
            f"the Gurobi free-license limit of {GUROBI_FREE_LICENSE_LIMIT}; use "
            "robust_eval_value_iter instead."
        )

    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise RuntimeError("Gurobi unavailable: gurobipy is not installed.") from exc

    rows = np.arange(num_states)
    lo = interval_mdp.lo[rows, policy]
    hi = interval_mdp.hi[rows, policy]
    reward = interval_mdp.reward[rows, policy]

    try:
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model(env=env) as m:
                v = m.addVars(num_states, lb=-GRB.INFINITY, name="v")
                for s in range(num_states):
                    w_lo = m.addVars(num_states, lb=0.0, name=f"w_lo_{s}")
                    w_hi = m.addVars(num_states, lb=0.0, name=f"w_hi_{s}")
                    w_sum = m.addVar(lb=0.0, name=f"w_sum_{s}")
                    w_negsum = m.addVar(lb=0.0, name=f"w_negsum_{s}")

                    b_dot_w = (
                        gp.quicksum(
                            -lo[s, j] * w_lo[j] + hi[s, j] * w_hi[j] for j in range(num_states)
                        )
                        + w_sum
                        - w_negsum
                    )
                    m.addConstr(v[s] + b_dot_w <= float(reward[s]), name=f"primal_{s}")
                    for j in range(num_states):
                        m.addConstr(
                            w_lo[j] - w_hi[j] - w_sum + w_negsum == discount * v[j],
                            name=f"dual_{s}_{j}",
                        )

                m.setObjective(gp.quicksum(v[s] for s in range(num_states)), GRB.MAXIMIZE)
                m.optimize()
                if m.status != GRB.OPTIMAL:
                    raise RuntimeError(
                        f"Suilen LP did not solve to optimality (status {m.status})."
                    )
                return float(v[interval_mdp.initial_state].X)
    except gp.GurobiError as exc:
        raise RuntimeError(f"Gurobi unavailable: {exc}") from exc
