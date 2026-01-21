"""Tests for asset dynamics models."""

import numpy as np
import pytest

from mc_core.volatility import ConstantVol
from mc_core.models import GBMModel, SimulationPaths


class TestSimulationPaths:
    """Tests for SimulationPaths container."""

    def test_properties(self):
        """Test SimulationPaths properties."""
        paths = np.array([[100, 105, 110], [100, 95, 90]])
        t_grid = np.array([0.0, 0.5, 1.0])
        sim = SimulationPaths(paths=paths, t_grid=t_grid)

        assert sim.n_paths == 2
        assert sim.n_steps == 2
        assert sim.S0 == 100
        np.testing.assert_array_equal(sim.terminal_prices, np.array([110, 90]))


class TestGBMModel:
    """Tests for GBM model."""

    def test_creation(self):
        """Test basic creation of GBMModel."""
        vol = ConstantVol(0.2)
        model = GBMModel(S0=100, r=0.05, q=0.0, vol_model=vol)

        assert model.S0 == 100
        assert model.r == 0.05
        assert model.q == 0.0

    def test_negative_S0_raises(self):
        """Test that negative S0 raises ValueError."""
        vol = ConstantVol(0.2)
        with pytest.raises(ValueError):
            GBMModel(S0=-100, r=0.05, q=0.0, vol_model=vol)

    def test_simulate_shape(self):
        """Test simulation output shape."""
        vol = ConstantVol(0.2)
        model = GBMModel(S0=100, r=0.05, q=0.0, vol_model=vol)

        paths = model.simulate(n_paths=1000, n_steps=252, T=1.0, seed=42)

        assert paths.paths.shape == (1000, 253)
        assert paths.t_grid.shape == (253,)
        assert paths.n_paths == 1000
        assert paths.n_steps == 252

    def test_simulate_initial_price(self):
        """Test that all paths start at S0."""
        vol = ConstantVol(0.2)
        model = GBMModel(S0=100, r=0.05, q=0.0, vol_model=vol)

        paths = model.simulate(n_paths=100, n_steps=10, T=1.0, seed=42)

        np.testing.assert_array_equal(paths.paths[:, 0], np.full(100, 100))

    def test_simulate_reproducibility(self):
        """Test that same seed gives same results."""
        vol = ConstantVol(0.2)
        model = GBMModel(S0=100, r=0.05, q=0.0, vol_model=vol)

        paths1 = model.simulate(n_paths=100, n_steps=10, T=1.0, seed=42)
        paths2 = model.simulate(n_paths=100, n_steps=10, T=1.0, seed=42)

        np.testing.assert_array_equal(paths1.paths, paths2.paths)

    def test_risk_neutral_mean(self):
        """Test that E[S_T] = S_0 * exp((r-q)*T) under risk-neutral measure."""
        vol = ConstantVol(0.2)
        S0, r, q, T = 100, 0.05, 0.02, 1.0
        model = GBMModel(S0=S0, r=r, q=q, vol_model=vol)

        paths = model.simulate(n_paths=100000, n_steps=1, T=T, seed=42)

        expected_mean = S0 * np.exp((r - q) * T)
        actual_mean = np.mean(paths.terminal_prices)

        assert actual_mean == pytest.approx(expected_mean, rel=0.01)

    def test_antithetic_paths(self):
        """Test antithetic variates doubles path count."""
        vol = ConstantVol(0.2)
        model = GBMModel(S0=100, r=0.05, q=0.0, vol_model=vol)

        paths = model.simulate(n_paths=100, n_steps=10, T=1.0, seed=42, antithetic=True)

        assert paths.n_paths == 200

    def test_antithetic_reduces_variance(self):
        """Test that antithetic variates reduce variance of mean."""
        vol = ConstantVol(0.2)
        model = GBMModel(S0=100, r=0.05, q=0.0, vol_model=vol)

        n_trials = 50
        means_standard = []
        means_antithetic = []

        for seed in range(n_trials):
            paths_std = model.simulate(n_paths=1000, n_steps=1, T=1.0, seed=seed)
            means_standard.append(np.mean(paths_std.terminal_prices))

            paths_anti = model.simulate(
                n_paths=500, n_steps=1, T=1.0, seed=seed, antithetic=True
            )
            n = 500
            mean_anti = 0.5 * (
                np.mean(paths_anti.terminal_prices[:n])
                + np.mean(paths_anti.terminal_prices[n:])
            )
            means_antithetic.append(mean_anti)

        var_standard = np.var(means_standard)
        var_antithetic = np.var(means_antithetic)

        assert var_antithetic < var_standard

    def test_simulate_with_deltas(self):
        """Test simulate_with_deltas returns correct derivatives."""
        vol = ConstantVol(0.2)
        model = GBMModel(S0=100, r=0.05, q=0.0, vol_model=vol)

        paths, dST_dS0 = model.simulate_with_deltas(
            n_paths=100, n_steps=10, T=1.0, seed=42
        )

        expected_deriv = paths.terminal_prices / 100
        np.testing.assert_array_almost_equal(dST_dS0, expected_deriv)
