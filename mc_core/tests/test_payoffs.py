"""Tests for option payoffs."""

import numpy as np
import pytest

from mc_core.models import SimulationPaths
from mc_core.payoffs import (
    EuropeanCall,
    EuropeanPut,
    AsianCall,
    AsianPut,
    BarrierCall,
    BarrierPut,
    BarrierType,
    DigitalCall,
    DigitalPut,
    OptionType,
)


def make_paths(terminal_prices: list[float], n_steps: int = 1) -> SimulationPaths:
    """Helper to create SimulationPaths for testing."""
    n_paths = len(terminal_prices)
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = 100
    paths[:, -1] = terminal_prices
    if n_steps > 1:
        for i in range(n_paths):
            paths[i, 1:-1] = np.linspace(100, terminal_prices[i], n_steps + 1)[1:-1]
    t_grid = np.linspace(0, 1, n_steps + 1)
    return SimulationPaths(paths=paths, t_grid=t_grid)


class TestEuropeanCall:
    """Tests for European call payoff."""

    def test_creation(self):
        """Test basic creation."""
        payoff = EuropeanCall(K=100)
        assert payoff.strike == 100
        assert payoff.option_type == OptionType.CALL

    def test_negative_strike_raises(self):
        """Test that negative strike raises ValueError."""
        with pytest.raises(ValueError):
            EuropeanCall(K=-100)

    def test_payoff_itm(self):
        """Test ITM call payoff."""
        payoff = EuropeanCall(K=100)
        paths = make_paths([110, 120, 130])
        result = payoff.compute(paths)
        np.testing.assert_array_equal(result, [10, 20, 30])

    def test_payoff_otm(self):
        """Test OTM call payoff."""
        payoff = EuropeanCall(K=100)
        paths = make_paths([90, 80, 70])
        result = payoff.compute(paths)
        np.testing.assert_array_equal(result, [0, 0, 0])

    def test_payoff_mixed(self):
        """Test mixed ITM/OTM payoff."""
        payoff = EuropeanCall(K=100)
        paths = make_paths([110, 90, 105, 95])
        result = payoff.compute(paths)
        np.testing.assert_array_equal(result, [10, 0, 5, 0])

    def test_payoff_derivative(self):
        """Test pathwise derivative."""
        payoff = EuropeanCall(K=100)
        paths = make_paths([110, 90, 100])
        dST_dS0 = np.array([1.1, 0.9, 1.0])
        result = payoff.payoff_derivative(paths, dST_dS0)
        np.testing.assert_array_equal(result, [1.1, 0.0, 0.0])


class TestEuropeanPut:
    """Tests for European put payoff."""

    def test_creation(self):
        """Test basic creation."""
        payoff = EuropeanPut(K=100)
        assert payoff.strike == 100
        assert payoff.option_type == OptionType.PUT

    def test_payoff_itm(self):
        """Test ITM put payoff."""
        payoff = EuropeanPut(K=100)
        paths = make_paths([90, 80, 70])
        result = payoff.compute(paths)
        np.testing.assert_array_equal(result, [10, 20, 30])

    def test_payoff_otm(self):
        """Test OTM put payoff."""
        payoff = EuropeanPut(K=100)
        paths = make_paths([110, 120, 130])
        result = payoff.compute(paths)
        np.testing.assert_array_equal(result, [0, 0, 0])

    def test_payoff_derivative(self):
        """Test pathwise derivative."""
        payoff = EuropeanPut(K=100)
        paths = make_paths([90, 110, 100])
        dST_dS0 = np.array([0.9, 1.1, 1.0])
        result = payoff.payoff_derivative(paths, dST_dS0)
        np.testing.assert_array_equal(result, [-0.9, 0.0, 0.0])


class TestAsianCall:
    """Tests for Asian call payoff."""

    def test_payoff_uses_average(self):
        """Test that Asian call uses average price."""
        payoff = AsianCall(K=100)
        paths = np.array([
            [100, 110, 120, 130],
            [100, 90, 80, 70],
        ])
        t_grid = np.array([0.0, 0.33, 0.67, 1.0])
        sim = SimulationPaths(paths=paths, t_grid=t_grid)

        result = payoff.compute(sim)
        avg1 = np.mean([100, 110, 120, 130])
        avg2 = np.mean([100, 90, 80, 70])

        expected = [max(avg1 - 100, 0), max(avg2 - 100, 0)]
        np.testing.assert_array_almost_equal(result, expected)


class TestAsianPut:
    """Tests for Asian put payoff."""

    def test_payoff_uses_average(self):
        """Test that Asian put uses average price."""
        payoff = AsianPut(K=100)
        paths = np.array([
            [100, 90, 80, 70],
            [100, 110, 120, 130],
        ])
        t_grid = np.array([0.0, 0.33, 0.67, 1.0])
        sim = SimulationPaths(paths=paths, t_grid=t_grid)

        result = payoff.compute(sim)
        avg1 = np.mean([100, 90, 80, 70])
        avg2 = np.mean([100, 110, 120, 130])

        expected = [max(100 - avg1, 0), max(100 - avg2, 0)]
        np.testing.assert_array_almost_equal(result, expected)


class TestBarrierCall:
    """Tests for barrier call payoff."""

    def test_up_and_out_knocked_out(self):
        """Test up-and-out call knocked out."""
        payoff = BarrierCall(K=100, barrier=120, barrier_type=BarrierType.UP_AND_OUT)
        paths = np.array([
            [100, 110, 125, 115],
            [100, 105, 110, 115],
        ])
        t_grid = np.linspace(0, 1, 4)
        sim = SimulationPaths(paths=paths, t_grid=t_grid)

        result = payoff.compute(sim)
        np.testing.assert_array_equal(result, [0, 15])

    def test_up_and_in_knocked_in(self):
        """Test up-and-in call knocked in."""
        payoff = BarrierCall(K=100, barrier=120, barrier_type=BarrierType.UP_AND_IN)
        paths = np.array([
            [100, 110, 125, 115],
            [100, 105, 110, 115],
        ])
        t_grid = np.linspace(0, 1, 4)
        sim = SimulationPaths(paths=paths, t_grid=t_grid)

        result = payoff.compute(sim)
        np.testing.assert_array_equal(result, [15, 0])

    def test_down_and_out_knocked_out(self):
        """Test down-and-out call knocked out."""
        payoff = BarrierCall(K=100, barrier=90, barrier_type=BarrierType.DOWN_AND_OUT)
        paths = np.array([
            [100, 95, 85, 110],
            [100, 105, 110, 115],
        ])
        t_grid = np.linspace(0, 1, 4)
        sim = SimulationPaths(paths=paths, t_grid=t_grid)

        result = payoff.compute(sim)
        np.testing.assert_array_equal(result, [0, 15])


class TestDigitalCall:
    """Tests for digital call payoff."""

    def test_payoff_itm(self):
        """Test ITM digital call pays fixed amount."""
        payoff = DigitalCall(K=100, payout=10)
        paths = make_paths([110, 120])
        result = payoff.compute(paths)
        np.testing.assert_array_equal(result, [10, 10])

    def test_payoff_otm(self):
        """Test OTM digital call pays nothing."""
        payoff = DigitalCall(K=100, payout=10)
        paths = make_paths([90, 100])
        result = payoff.compute(paths)
        np.testing.assert_array_equal(result, [0, 0])


class TestDigitalPut:
    """Tests for digital put payoff."""

    def test_payoff_itm(self):
        """Test ITM digital put pays fixed amount."""
        payoff = DigitalPut(K=100, payout=10)
        paths = make_paths([90, 80])
        result = payoff.compute(paths)
        np.testing.assert_array_equal(result, [10, 10])

    def test_payoff_otm(self):
        """Test OTM digital put pays nothing."""
        payoff = DigitalPut(K=100, payout=10)
        paths = make_paths([110, 100])
        result = payoff.compute(paths)
        np.testing.assert_array_equal(result, [0, 0])
