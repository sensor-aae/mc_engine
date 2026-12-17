"""Numerical checks for Greeks on non-European contracts."""

from unittest import TestCase

import numpy as np
from scipy.special import ndtr

from mc_core import AmericanPut, ConstantVol, GBMModel, MonteCarloEngine
from mc_core.engine import VarianceReductionConfig
from mc_core.greeks import GreeksEstimator
from mc_core.payoffs import AsianCall, BarrierCall, BarrierType, DigitalCall
from mc_core.volatility import TermStructureVol


class TestProductGreeks(TestCase):
    def test_asian_delta_uses_arithmetic_average(self):
        model = GBMModel(100, 0.05, 0, ConstantVol(0))
        result = GreeksEstimator(model, 42).compute_all(AsianCall(50), 1, 1000, 12)

        fixed_dates = np.linspace(0, 1, 13)
        expected_delta = np.exp(-0.05) * np.exp(0.05 * fixed_dates).mean()
        self.assertAlmostEqual(result.delta, expected_delta)
        self.assertAlmostEqual(result.gamma, 0)

    def test_digital_greeks_match_cash_or_nothing_benchmark(self):
        spot, rate, sigma, strike, payout = 90, 0.05, 0.2, 100, 10
        model = GBMModel(spot, rate, 0, ConstantVol(sigma))
        estimator = GreeksEstimator(model, 42)
        result = estimator.compute_all(
            DigitalCall(strike, payout), 1, 400_000,
            variance_reduction=VarianceReductionConfig(antithetic=True),
        )

        def price(s, vol):
            d2 = (np.log(s / strike) + rate - 0.5 * vol**2) / vol
            return payout * np.exp(-rate) * ndtr(d2)

        h = 0.01 * spot
        up, mid, down = price(spot + h, sigma), price(spot, sigma), price(spot - h, sigma)
        expected = (
            (up - down) / (2 * h),
            (up - 2 * mid + down) / h**2,
            (price(spot, sigma + 0.01) - price(spot, sigma - 0.01)) / 0.02,
        )
        for estimate, benchmark, stderr in zip(
            (result.delta, result.gamma, result.vega), expected,
            (result.delta_stderr, result.gamma_stderr, result.vega_stderr),
        ):
            self.assertAlmostEqual(estimate, benchmark, delta=4 * stderr)

    def test_gamma_at_knockout_uses_the_triggered_side(self):
        model = GBMModel(100, 0.05, 0, ConstantVol(0.2))
        payoff = BarrierCall(95, 100, BarrierType.UP_AND_OUT)
        result = GreeksEstimator(model, 42).compute_all(payoff, 1, 2_000, 12)

        self.assertEqual((result.delta, result.gamma, result.vega), (0, 0, 0))

    def test_immediately_exercised_american_put_has_intrinsic_greeks(self):
        model = GBMModel(70, 0.05, 0, ConstantVol(0))
        result = GreeksEstimator(model, 42).compute_all(AmericanPut(100), 1, 256, 12)

        self.assertAlmostEqual(result.delta, -1)
        self.assertAlmostEqual(result.gamma, 0)
        self.assertAlmostEqual(result.vega, 0)

    def test_term_structure_vega_shifts_the_whole_curve_at_zero_boundary(self):
        times = [0, 0.5]
        sigmas = np.array([0, 0.2])
        payoff = AsianCall(100)

        def model(shift):
            return GBMModel(100, 0.05, 0, TermStructureVol(times, sigmas + shift))

        result = GreeksEstimator(model(0), 42).compute_all(payoff, 1, 4_000, 12)
        base_price = MonteCarloEngine(model(0), 42).price(payoff, 1, 4_000, 12).price
        up_price = MonteCarloEngine(model(0.01), 42).price(payoff, 1, 4_000, 12).price

        self.assertAlmostEqual(result.vega, (up_price - base_price) / 0.01)
