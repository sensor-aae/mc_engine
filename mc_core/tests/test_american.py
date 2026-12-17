"""Regression tests for American exercise and discounting."""

from unittest import TestCase

import numpy as np

from mc_core import (
    AmericanCall,
    AmericanPut,
    ConstantVol,
    EuropeanCall,
    GBMModel,
    MonteCarloEngine,
    black_scholes_call,
    black_scholes_put,
)
from mc_core.engine import VarianceReductionConfig
from mc_core.volatility import TermStructureVol


def binomial_price(*, is_call: bool, q: float) -> float:
    """Independent Cox–Ross–Rubinstein benchmark for the test contracts."""
    steps = 1_000
    dt = 1.0 / steps
    up = np.exp(0.2 * np.sqrt(dt))
    down = 1.0 / up
    probability = (np.exp((0.05 - q) * dt) - down) / (up - down)
    discount = np.exp(-0.05 * dt)

    direction = 1 if is_call else -1
    spots = 100 * up ** (2 * np.arange(steps + 1) - steps)
    values = np.maximum(direction * (spots - 100), 0)
    for _ in range(steps):
        spots = spots[:-1] / down
        continuation = discount * (
            (1 - probability) * values[:-1] + probability * values[1:]
        )
        values = np.maximum(direction * (spots - 100), continuation)
    return float(values[0])


class TestAmericanPricing(TestCase):
    def test_put_has_early_exercise_premium_and_matches_tree(self):
        engine = MonteCarloEngine(GBMModel(100, 0.05, 0, ConstantVol(0.2)), seed=42)
        result = engine.price(AmericanPut(100), 1, 60_000, 64)

        self.assertGreater(result.price, black_scholes_put(100, 100, 1, 0.05, 0, 0.2))
        self.assertAlmostEqual(result.price, binomial_price(is_call=False, q=0), delta=0.15)

    def test_dividend_paying_call_can_exercise_early(self):
        q = 0.10
        engine = MonteCarloEngine(GBMModel(100, 0.05, q, ConstantVol(0.2)), seed=42)
        settings = VarianceReductionConfig(antithetic=True)
        result = engine.price(AmericanCall(100), 1, 60_000, 64, settings)

        self.assertGreater(result.price, black_scholes_call(100, 100, 1, 0.05, q, 0.2))
        self.assertAlmostEqual(result.price, binomial_price(is_call=True, q=q), delta=0.15)

    def test_non_dividend_paying_call_matches_terminal_exercise(self):
        engine = MonteCarloEngine(GBMModel(100, 0.05, 0, ConstantVol(0.2)), seed=42)
        american = engine.price(AmericanCall(100), 1, 1_000, 32, return_payoffs=True)
        european = engine.price(EuropeanCall(100), 1, 1_000, 32, return_payoffs=True)
        np.testing.assert_array_equal(american.raw_payoffs, european.raw_payoffs)

    def test_immediate_exercise_returns_intrinsic_value(self):
        engine = MonteCarloEngine(GBMModel(70, 0.05, 0, ConstantVol(0)), seed=42)
        result = engine.price(AmericanPut(100), 1, 256, 12)

        self.assertEqual(result.price, 30)
        self.assertEqual(result.stderr, 0)
        self.assertEqual(result.ci95, (30, 30))

    def test_early_cashflow_is_discounted_from_exercise_date(self):
        engine = MonteCarloEngine(GBMModel(50, 0.05, 0.2, ConstantVol(0)), seed=42)
        result = engine.price(AmericanPut(100), 8, 256, 8)

        dates = np.arange(9)
        present_values = 100 * np.exp(-0.05 * dates) - 50 * np.exp(-0.2 * dates)
        self.assertEqual(np.argmax(present_values), 5)
        self.assertAlmostEqual(result.price, present_values[5])

    def test_control_variate_lowers_standard_error_for_put(self):
        engine = MonteCarloEngine(GBMModel(100, 0.05, 0, ConstantVol(0.2)), seed=42)
        payoff = AmericanPut(100)
        benchmark = binomial_price(is_call=False, q=0)
        for antithetic in (False, True):
            with self.subTest(antithetic=antithetic):
                plain = engine.price(
                    payoff, 1, 40_000, 32, VarianceReductionConfig(antithetic=antithetic)
                )
                control = engine.price(
                    payoff, 1, 40_000, 32,
                    VarianceReductionConfig(antithetic=antithetic, control_variate=True),
                    return_payoffs=True,
                )
                self.assertLess(control.stderr, plain.stderr)
                self.assertAlmostEqual(control.price, benchmark, delta=0.18)
                self.assertGreater(
                    control.price, black_scholes_put(100, 100, 1, 0.05, 0, 0.2)
                )
                expected_stderr = np.std(control.raw_payoffs, ddof=1) / np.sqrt(40_000)
                self.assertAlmostEqual(control.stderr, expected_stderr)

    def test_control_variate_for_dividend_paying_call(self):
        q = 0.1
        engine = MonteCarloEngine(GBMModel(100, 0.05, q, ConstantVol(0.2)), seed=42)
        payoff = AmericanCall(100)
        plain = engine.price(payoff, 1, 40_000, 32)
        control = engine.price(
            payoff, 1, 40_000, 32, VarianceReductionConfig(control_variate=True)
        )

        self.assertLess(control.stderr, plain.stderr)
        self.assertAlmostEqual(control.price, binomial_price(is_call=True, q=q), delta=0.18)
        self.assertGreater(control.price, black_scholes_call(100, 100, 1, 0.05, q, 0.2))

    def test_control_variate_uses_the_effective_term_structure_volatility(self):
        vol = TermStructureVol(np.array([0.0, 0.5]), np.array([0.15, 0.3]))
        engine = MonteCarloEngine(GBMModel(100, 0.05, 0, vol), seed=42)
        result = engine.price(
            AmericanCall(100), 1, 2_000, 16,
            VarianceReductionConfig(antithetic=True, control_variate=True),
        )

        effective_sigma = np.sqrt((0.15**2 + 0.3**2) / 2)
        self.assertAlmostEqual(
            result.price, black_scholes_call(100, 100, 1, 0.05, 0, effective_sigma)
        )
        self.assertAlmostEqual(result.stderr, 0)

    def test_control_variate_preserves_immediate_exercise_value(self):
        engine = MonteCarloEngine(GBMModel(70, 0.05, 0, ConstantVol(0)), seed=42)
        result = engine.price(
            AmericanPut(100), 1, 256, 12, VarianceReductionConfig(control_variate=True)
        )

        self.assertEqual(result.price, 30)
        self.assertEqual(result.stderr, 0)
