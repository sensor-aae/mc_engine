"""Tests for Black-Scholes analytical formulas."""

import numpy as np
import pytest

from mc_core.black_scholes import (
    black_scholes_call,
    black_scholes_put,
    bs_delta,
    bs_gamma,
    bs_vega,
)


class TestBlackScholesCall:
    """Tests for Black-Scholes call pricing."""

    def test_atm_call(self):
        """Test ATM call price."""
        price = black_scholes_call(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        assert 10.0 < price < 11.0

    def test_deep_itm_call(self):
        """Test deep ITM call approaches intrinsic value."""
        price = black_scholes_call(S=150, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        intrinsic = 150 - 100
        assert price > intrinsic

    def test_deep_otm_call(self):
        """Test deep OTM call approaches zero."""
        price = black_scholes_call(S=50, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        assert price < 1.0

    def test_zero_time_call(self):
        """Test call at expiry equals intrinsic value."""
        price_itm = black_scholes_call(S=110, K=100, T=0.0, r=0.05, q=0.0, sigma=0.2)
        price_otm = black_scholes_call(S=90, K=100, T=0.0, r=0.05, q=0.0, sigma=0.2)

        assert price_itm == pytest.approx(10.0, abs=0.01)
        assert price_otm == pytest.approx(0.0, abs=0.01)

    def test_put_call_parity(self):
        """Test put-call parity: C - P = S*e^(-qT) - K*e^(-rT)."""
        S, K, T, r, q, sigma = 100, 100, 1.0, 0.05, 0.02, 0.2

        call = black_scholes_call(S, K, T, r, q, sigma)
        put = black_scholes_put(S, K, T, r, q, sigma)

        expected_diff = S * np.exp(-q * T) - K * np.exp(-r * T)
        actual_diff = call - put

        assert actual_diff == pytest.approx(expected_diff, rel=1e-10)


class TestBlackScholesPut:
    """Tests for Black-Scholes put pricing."""

    def test_atm_put(self):
        """Test ATM put price."""
        price = black_scholes_put(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        assert 5.0 < price < 6.5

    def test_deep_itm_put(self):
        """Test deep ITM put approaches intrinsic value."""
        price = black_scholes_put(S=50, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        lower_bound = 100 * np.exp(-0.05) - 50 * np.exp(0.0)
        assert price >= lower_bound - 1e-12

    def test_deep_otm_put(self):
        """Test deep OTM put approaches zero."""
        price = black_scholes_put(S=150, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        assert price < 1.0


class TestBSDelta:
    """Tests for Black-Scholes delta."""

    def test_call_delta_bounds(self):
        """Test call delta is between 0 and 1."""
        delta = bs_delta(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2, is_call=True)
        assert 0 < delta < 1

    def test_put_delta_bounds(self):
        """Test put delta is between -1 and 0."""
        delta = bs_delta(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2, is_call=False)
        assert -1 < delta < 0

    def test_deep_itm_call_delta(self):
        """Test deep ITM call delta approaches 1."""
        delta = bs_delta(S=200, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2, is_call=True)
        assert delta > 0.95

    def test_deep_otm_call_delta(self):
        """Test deep OTM call delta approaches 0."""
        delta = bs_delta(S=50, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2, is_call=True)
        assert delta < 0.05

    def test_put_call_delta_relationship(self):
        """Test put delta = call delta - e^(-qT)."""
        S, K, T, r, q, sigma = 100, 100, 1.0, 0.05, 0.02, 0.2

        call_delta = bs_delta(S, K, T, r, q, sigma, is_call=True)
        put_delta = bs_delta(S, K, T, r, q, sigma, is_call=False)

        expected_diff = np.exp(-q * T)
        assert call_delta - put_delta == pytest.approx(expected_diff, rel=1e-10)


class TestBSGamma:
    """Tests for Black-Scholes gamma."""

    def test_gamma_positive(self):
        """Test gamma is always positive."""
        gamma = bs_gamma(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        assert gamma > 0

    def test_gamma_max_at_atm(self):
        """Test gamma is maximized near ATM."""
        gamma_atm = bs_gamma(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        gamma_itm = bs_gamma(S=120, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        gamma_otm = bs_gamma(S=80, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)

        assert gamma_atm > gamma_itm
        assert gamma_atm > gamma_otm


class TestBSVega:
    """Tests for Black-Scholes vega."""

    def test_vega_positive(self):
        """Test vega is always positive."""
        vega = bs_vega(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        assert vega > 0

    def test_vega_max_at_atm(self):
        """Test vega is maximized near ATM."""
        vega_atm = bs_vega(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        vega_itm = bs_vega(S=120, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)
        vega_otm = bs_vega(S=80, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2)

        assert vega_atm > vega_itm
        assert vega_atm > vega_otm
