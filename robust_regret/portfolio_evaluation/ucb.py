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
import math
from dataclasses import dataclass

import numpy as np

from robust_regret.planning.policy_portfolio_synthesis import PolicyPortfolio
from robust_regret.portfolio_evaluation.generative_model import GenerativeModel


@dataclass
class UCBResult:
    pulled: np.ndarray
    recommended: np.ndarray
    num_iterations: int

    @property
    def deployed(self) -> int:
        return int(self.recommended[-1])


def ucb_portfolio_deployment(
    gen: GenerativeModel,
    portfolio: PolicyPortfolio,
    horizon: int,
    discount: float,
    return_min: float,
    return_max: float,
    error: float,
    max_steps: int,
    progress_every: int = 100_000,
) -> UCBResult:
    num_arms = len(portfolio)
    if num_arms < 2:
        raise ValueError(f"UCB needs a portfolio of at least 2 policies, got {num_arms}.")
    if not return_min < return_max:
        raise ValueError(
            f"return_min must be less than return_max, got {return_min} and {return_max}."
        )
    if error < 0.0:
        raise ValueError(f"error must be 0 or more, got {error}.")
    if max_steps < 1:
        raise ValueError(f"max_steps must be 1 or more, got {max_steps}.")
    if horizon < 1:
        raise ValueError(f"horizon must be 1 or more, got {horizon}.")
    if progress_every < 0:
        raise ValueError(f"progress_every must be 0 or more, got {progress_every}.")

    value_range = return_max - return_min
    coefficient = math.sqrt(2.0) * value_range
    tolerance = 1e-9 * value_range

    mean_return = np.zeros(num_arms, dtype=float)
    num_pulls = np.zeros(num_arms, dtype=int)
    pulled: list[int] = []
    recommended: list[int] = []

    def pull(arm: int) -> None:
        value = gen.get_return(policy=portfolio[arm], horizon=horizon, discount=discount)
        if not return_min - tolerance <= value <= return_max + tolerance:
            raise ValueError(
                f"A return of {value} for arm {arm} is outside the return bounds "
                f"[{return_min}, {return_max}]."
            )
        num_pulls[arm] += 1
        mean_return[arm] += (value - mean_return[arm]) / num_pulls[arm]
        pulled.append(arm)

    for arm in range(num_arms):
        pull(arm=arm)
        recommended.append(int(np.argmax(mean_return[: arm + 1])))

    for step in range(max_steps):
        log_n = math.log(num_arms + step + 1)
        radius = coefficient * np.sqrt(log_n / num_pulls)
        upper = mean_return + radius
        a_hat = int(np.argmax(mean_return))
        lower_of_a_hat = float(mean_return[a_hat] - radius[a_hat])
        other_upper = upper.copy()
        other_upper[a_hat] = -np.inf
        threshold = float(np.max(other_upper)) - error

        if progress_every > 0 and step % progress_every == 0:
            print(
                f"k={num_arms} t={step}/{max_steps} a_hat={a_hat} "
                f"L[a_hat]={lower_of_a_hat:.6g} max_other_U-eps={threshold:.6g}",
                flush=True,
            )

        if lower_of_a_hat >= threshold:
            break

        pull(arm=int(np.argmax(upper)))
        lower = mean_return - coefficient * np.sqrt(log_n / num_pulls)
        recommended.append(int(np.argmax(lower)))

    return UCBResult(
        pulled=np.array(pulled, dtype=int),
        recommended=np.array(recommended, dtype=int),
        num_iterations=len(pulled),
    )
