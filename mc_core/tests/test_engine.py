"""Tests for Monte Carlo pricing engine."""

import numpy as np
import pytest

from mc_core.volatility import ConstantVol
from mc_core.models import GBMModel
from mc_core.payoffs import EuropeanCall, EuropeanPut
from mc_core.engine import MonteCarloEngine, VarianceReductionConfig
from mc_core.black_scholes import black_scholes_call, black_scholes_put


class TestMonteCarloEngine:
    """Tests for Monte Carlo pricing engine."""

    @pytest.fixture
    def standard_model(self):
        """Create standard GBM model for testing."""
        vol = ConstantVol(0.2)
        return GBMModel(S0=100, r=0.05, q=0.0, vol_model=vol)

    def test_european_call_converges_to_bs(self, standard_model):
        """Test that MC call price converges to Black-Scholes."""
        engine = MonteCarloEngine(standard_model, seed=42)
        payoff = EuropeanCall(K=100)

        result = engine.price(payoff, T=1.0, n_paths=100000, n_steps=1)

        bs_price = black_scholes_call(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)

        assert result.price == pytest.approx(bs_price, rel=0.02)
        assert result.ci95[0] < bs_price < result.ci95[1]

    def test_european_put_converges_to_bs(self, standard_model):
        """Test that MC put price converges to Black-Scholes."""
        engine = MonteCarloEngine(standard_model, seed=42)
        payoff = EuropeanPut(K=100)

        result = engine.price(payoff, T=1.0, n_paths=100000, n_steps=1)

        bs_price = black_scholes_put(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)

        assert result.price == pytest.approx(bs_price, rel=0.02)
        assert result.ci95[0] < bs_price < result.ci95[1]

    def test_confidence_interval_coverage(self, standard_model):
        """Test that 95% CI has correct coverage."""
        bs_price = black_scholes_call(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)

        n_trials = 100
        covered = 0

        for seed in range(n_trials):
            engine = MonteCarloEngine(standard_model, seed=seed)
            payoff = EuropeanCall(K=100)
            result = engine.price(payoff, T=1.0, n_paths=10000, n_steps=1)

            if result.ci95[0] <= bs_price <= result.ci95[1]:
                covered += 1

        coverage = covered / n_trials
        assert coverage >= 0.90

    def test_antithetic_variates_reduce_variance(self, standard_model):
        """Test that antithetic variates reduce variance."""
        payoff = EuropeanCall(K=100)

        stderrs_standard = []
        stderrs_antithetic = []

        for seed in range(20):
            engine = MonteCarloEngine(standard_model, seed=seed)

            result_std = engine.price(
                payoff,
                T=1.0,
                n_paths=10000,
                n_steps=1,
                variance_reduction=VarianceReductionConfig(antithetic=False),
            )
            stderrs_standard.append(result_std.stderr)

            result_anti = engine.price(
                payoff,
                T=1.0,
                n_paths=10000,
                n_steps=1,
                variance_reduction=VarianceReductionConfig(antithetic=True),
            )
            stderrs_antithetic.append(result_anti.stderr)

        avg_stderr_std = np.mean(stderrs_standard)
        avg_stderr_anti = np.mean(stderrs_antithetic)

        assert avg_stderr_anti < avg_stderr_std

    def test_control_variate_reduces_variance(self, standard_model):
        """Test that control variate reduces variance for European options."""
        payoff = EuropeanCall(K=100)

        stderrs_standard = []
        stderrs_cv = []

        for seed in range(20):
            engine = MonteCarloEngine(standard_model, seed=seed)

            result_std = engine.price(
                payoff,
                T=1.0,
                n_paths=10000,
                n_steps=1,
                variance_reduction=VarianceReductionConfig(control_variate=False),
            )
            stderrs_standard.append(result_std.stderr)

            result_cv = engine.price(
                payoff,
                T=1.0,
                n_paths=10000,
                n_steps=1,
                variance_reduction=VarianceReductionConfig(control_variate=True),
            )
            stderrs_cv.append(result_cv.stderr)

        avg_stderr_std = np.mean(stderrs_standard)
        avg_stderr_cv = np.mean(stderrs_cv)

        assert avg_stderr_cv < avg_stderr_std

    def test_combined_variance_reduction(self, standard_model):
        """Test combined antithetic and control variate."""
        engine = MonteCarloEngine(standard_model, seed=42)
        payoff = EuropeanCall(K=100)

        result_none = engine.price(
            payoff,
            T=1.0,
            n_paths=10000,
            n_steps=1,
            variance_reduction=VarianceReductionConfig(
                antithetic=False, control_variate=False
            ),
        )

        result_both = engine.price(
            payoff,
            T=1.0,
            n_paths=10000,
            n_steps=1,
            variance_reduction=VarianceReductionConfig(
                antithetic=True, control_variate=True
            ),
        )

        assert result_both.stderr < result_none.stderr

    def test_itm_call(self, standard_model):
        """Test ITM call pricing."""
        engine = MonteCarloEngine(standard_model, seed=42)
        payoff = EuropeanCall(K=80)

        result = engine.price(payoff, T=1.0, n_paths=50000, n_steps=1)

        bs_price = black_scholes_call(S=100, K=80, T=1.0, r=0.05, q=0.0, sigma=0.2)

        assert result.price == pytest.approx(bs_price, rel=0.02)

    def test_otm_call(self, standard_model):
        """Test OTM call pricing."""
        engine = MonteCarloEngine(standard_model, seed=42)
        payoff = EuropeanCall(K=120)

        result = engine.price(payoff, T=1.0, n_paths=50000, n_steps=1)

        bs_price = black_scholes_call(S=100, K=120, T=1.0, r=0.05, q=0.0, sigma=0.2)

        assert result.price == pytest.approx(bs_price, rel=0.05)

    def test_result_contains_runtime(self, standard_model):
        """Test that result contains runtime information."""
        engine = MonteCarloEngine(standard_model, seed=42)
        payoff = EuropeanCall(K=100)

        result = engine.price(payoff, T=1.0, n_paths=1000, n_steps=1)

        assert result.runtime_ms > 0

    def test_return_payoffs(self, standard_model):
        """Test returning raw payoffs."""
        engine = MonteCarloEngine(standard_model, seed=42)
        payoff = EuropeanCall(K=100)

        result = engine.price(
            payoff, T=1.0, n_paths=1000, n_steps=1, return_payoffs=True
        )

        assert result.raw_payoffs is not None
        assert len(result.raw_payoffs) == 1000

    def test_convergence_study(self, standard_model):
        """Test convergence study method."""
        engine = MonteCarloEngine(standard_model, seed=42)
        payoff = EuropeanCall(K=100)

        path_counts = [1000, 5000, 10000]
        results = engine.convergence_study(payoff, T=1.0, path_counts=path_counts)

        assert len(results) == 3
        assert results[0].n_paths == 1000
        assert results[1].n_paths == 5000
        assert results[2].n_paths == 10000

        assert results[2].stderr < results[0].stderr


class TestMonteCarloEngineWithDividends:
    """Tests for MC engine with dividend yield."""

    def test_call_with_dividends(self):
        """Test call pricing with continuous dividends."""
        vol = ConstantVol(0.2)
        model = GBMModel(S0=100, r=0.05, q=0.03, vol_model=vol)
        engine = MonteCarloEngine(model, seed=42)
        payoff = EuropeanCall(K=100)

        result = engine.price(payoff, T=1.0, n_paths=100000, n_steps=1)

        bs_price = black_scholes_call(S=100, K=100, T=1.0, r=0.05, q=0.03, sigma=0.2)

        assert result.price == pytest.approx(bs_price, rel=0.02)

    def test_put_with_dividends(self):
        """Test put pricing with continuous dividends."""
        vol = ConstantVol(0.2)
        model = GBMModel(S0=100, r=0.05, q=0.03, vol_model=vol)
        engine = MonteCarloEngine(model, seed=42)
        payoff = EuropeanPut(K=100)

        result = engine.price(payoff, T=1.0, n_paths=100000, n_steps=1)

        bs_price = black_scholes_put(S=100, K=100, T=1.0, r=0.05, q=0.03, sigma=0.2)

        assert result.price == pytest.approx(bs_price, rel=0.02)
