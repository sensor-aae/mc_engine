"""Longstaff–Schwartz exercise policies for vanilla American options."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import NDArray

from mc_core.models import SimulationPaths
from mc_core.payoffs import AmericanOption


@dataclass
class AmericanExercisePolicy:
    """Exercise decisions fitted independently of the paths used for pricing."""

    continuation: list[tuple[int, Polynomial]]
    exercise_now: bool = False

    @classmethod
    def fit(
        cls, payoff: AmericanOption, paths: SimulationPaths, rate: float
    ) -> "AmericanExercisePolicy":
        """Work backward from expiry, expressing all cash flows at time zero."""
        discounts = np.exp(-rate * paths.t_grid)
        cashflows = discounts[-1] * payoff.exercise_value(paths.terminal_prices)
        continuation = []
        for step in range(paths.n_steps - 1, 0, -1):
            spots = paths.paths[:, step]
            exercise = discounts[step] * payoff.exercise_value(spots)
            itm = np.flatnonzero(exercise > 0)
            if not itm.size:
                continue

            itm_spots = spots[itm]
            targets = cashflows[itm]
            if itm.size < 3 or np.ptp(itm_spots) == 0:
                regression = Polynomial([targets.mean()])
            else:
                regression = Polynomial.fit(itm_spots, targets, deg=2)
            continuation.append((step, regression))

            exercise_indices = itm[exercise[itm] > regression(itm_spots)]
            cashflows[exercise_indices] = exercise[exercise_indices]

        return cls(continuation)

    def select(
        self, payoff: AmericanOption, paths: SimulationPaths, rate: float
    ) -> "AmericanExercisePolicy":
        """Compare the regression rule with immediate exercise and waiting to expiry."""
        expiry = np.exp(-rate * paths.t_grid[-1]) * payoff.exercise_value(
            paths.terminal_prices
        )
        fitted = self.discounted_payoffs(payoff, paths, rate)
        intrinsic = payoff.exercise_value(paths.paths[:1, 0]).item()
        if intrinsic >= max(fitted.mean(), expiry.mean()):
            return AmericanExercisePolicy([], exercise_now=True)
        if (fitted - expiry).mean() <= 0:
            return AmericanExercisePolicy([])
        return self

    def discounted_payoffs(
        self, payoff: AmericanOption, paths: SimulationPaths, rate: float
    ) -> NDArray[np.float64]:
        """Apply the fixed policy to a fresh batch of simulated paths."""
        if self.exercise_now:
            return payoff.exercise_value(paths.paths[:, 0])

        discounts = np.exp(-rate * paths.t_grid)
        cashflows = discounts[-1] * payoff.exercise_value(paths.terminal_prices)
        # Earlier exercise replaces any cash flow from a later date.
        for step, regression in self.continuation:
            spots = paths.paths[:, step]
            exercise = discounts[step] * payoff.exercise_value(spots)
            itm = np.flatnonzero(exercise > 0)
            exercise_indices = itm[exercise[itm] > regression(spots[itm])]
            cashflows[exercise_indices] = exercise[exercise_indices]

        return cashflows
