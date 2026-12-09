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
from dataclasses import dataclass, field

import numpy as np

from robust_regret.array_mdp import (
    IntervalMDP,
    ParametricArrayMDP,
    count_deterministic_policies,
    transition_reward_bounds,
)
from robust_regret.domain import ParameterDomain
from robust_regret.domain import midpoint as domain_midpoint
from robust_regret.domain import sample as domain_sample


def discounted_sum_factor(discount: float, horizon: int | None) -> float:
    if horizon is None:
        if discount == 1.0:
            raise ValueError("The horizon must be an int when the discount is 1, got None.")
        return 1.0 / (1.0 - discount)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError(f"The horizon must be an int of 1 or more, or None, got {horizon!r}.")
    if discount == 1.0:
        return float(horizon)
    return (1.0 - discount**horizon) / (1.0 - discount)


@dataclass
class Benchmark:
    name: str
    model: ParametricArrayMDP
    domain: ParameterDomain
    discount: float
    r_max: float = field(init=False)
    r_min: float = field(init=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.discount <= 1.0:
            raise ValueError(f"The discount must be in [0, 1], got {self.discount}.")
        self.r_min, self.r_max = transition_reward_bounds(model=self.model.model)

    def sample_valuation(self, rng: np.random.Generator) -> dict[str, float]:
        return domain_sample(self.domain, rng)

    def get_num_policies(self) -> int:
        reward = self.model.instantiate(domain_midpoint(self.domain)).reward
        return count_deterministic_policies(reward)

    def v_max(self, horizon: int | None = None) -> float:
        return self.r_max * discounted_sum_factor(discount=self.discount, horizon=horizon)

    def v_min(self, horizon: int | None = None) -> float:
        return self.r_min * discounted_sum_factor(discount=self.discount, horizon=horizon)


@dataclass
class IntervalBenchmark:
    name: str
    interval_mdp: IntervalMDP
    discount: float

    def get_num_policies(self) -> int:
        return count_deterministic_policies(self.interval_mdp.reward)
