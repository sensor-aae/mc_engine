"""
Analytical Black-Scholes formulas for European options.

Used for:
1. Validation of Monte Carlo prices
2. Control variate benchmark
3. Delta computation for hedging
"""

import numpy as np
from scipy.stats import norm


def _d1(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """
    Compute d1 in the Black-Scholes formula.

    d1 = [ln(S/K) + (r - q + σ²/2)T] / (σ√T)
    """
    if T <= 0 or sigma <= 0:
        return 0.0
    return (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def _d2(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """
    Compute d2 in the Black-Scholes formula.

    d2 = d1 - σ√T
    """
    if T <= 0 or sigma <= 0:
        return 0.0
    return _d1(S, K, T, r, q, sigma) - sigma * np.sqrt(T)


def black_scholes_call(
    S: float, K: float, T: float, r: float, q: float, sigma: float
) -> float:
    """
    Compute the Black-Scholes price for a European call option.

    Parameters
    ----------
    S : float
        Current spot price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free interest rate (annualized)
    q : float
        Continuous dividend yield (annualized)
    sigma : float
        Volatility (annualized)

    Returns
    -------
    float
        Call option price

    Examples
    --------
    >>> black_scholes_call(100, 100, 1.0, 0.05, 0.0, 0.2)
    10.450583572185565
    """
    if T <= 0:
        return max(S * np.exp(-q * T) - K, 0.0)
    if sigma <= 0:
        return max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)

    d1 = _d1(S, K, T, r, q, sigma)
    d2 = _d2(S, K, T, r, q, sigma)

    call_price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return float(call_price)


def black_scholes_put(
    S: float, K: float, T: float, r: float, q: float, sigma: float
) -> float:
    """
    Compute the Black-Scholes price for a European put option.

    Parameters
    ----------
    S : float
        Current spot price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free interest rate (annualized)
    q : float
        Continuous dividend yield (annualized)
    sigma : float
        Volatility (annualized)

    Returns
    -------
    float
        Put option price

    Examples
    --------
    >>> black_scholes_put(100, 100, 1.0, 0.05, 0.0, 0.2)
    5.573526022256971
    """
    if T <= 0:
        return max(K - S * np.exp(-q * T), 0.0)
    if sigma <= 0:
        return max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)

    d1 = _d1(S, K, T, r, q, sigma)
    d2 = _d2(S, K, T, r, q, sigma)

    put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    return float(put_price)


def bs_delta(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
) -> float:
    """
    Compute the Black-Scholes delta for a European option.

    Delta measures the sensitivity of the option price to changes in the
    underlying asset price: Δ = ∂V/∂S

    Parameters
    ----------
    S : float
        Current spot price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free interest rate (annualized)
    q : float
        Continuous dividend yield (annualized)
    sigma : float
        Volatility (annualized)
    is_call : bool, default True
        True for call option, False for put option

    Returns
    -------
    float
        Delta of the option

    Examples
    --------
    >>> bs_delta(100, 100, 1.0, 0.05, 0.0, 0.2, is_call=True)
    0.6368306511756191
    """
    if T <= 0 or sigma <= 0:
        if is_call:
            return 1.0 if S > K else 0.0
        else:
            return -1.0 if S < K else 0.0

    d1 = _d1(S, K, T, r, q, sigma)
    discount = np.exp(-q * T)

    if is_call:
        return float(discount * norm.cdf(d1))
    else:
        return float(discount * (norm.cdf(d1) - 1))


def bs_gamma(
    S: float, K: float, T: float, r: float, q: float, sigma: float
) -> float:
    """
    Compute the Black-Scholes gamma for a European option.

    Gamma measures the rate of change of delta with respect to the
    underlying asset price: Γ = ∂²V/∂S²

    Parameters
    ----------
    S : float
        Current spot price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free interest rate (annualized)
    q : float
        Continuous dividend yield (annualized)
    sigma : float
        Volatility (annualized)

    Returns
    -------
    float
        Gamma of the option (same for calls and puts)

    Examples
    --------
    >>> bs_gamma(100, 100, 1.0, 0.05, 0.0, 0.2)
    0.018761925571498042
    """
    if T <= 0 or sigma <= 0:
        return 0.0

    d1 = _d1(S, K, T, r, q, sigma)
    discount = np.exp(-q * T)

    gamma = discount * norm.pdf(d1) / (S * sigma * np.sqrt(T))
    return float(gamma)


def bs_vega(
    S: float, K: float, T: float, r: float, q: float, sigma: float
) -> float:
    """
    Compute the Black-Scholes vega for a European option.

    Vega measures the sensitivity of the option price to changes in
    volatility: ν = ∂V/∂σ

    Note: Vega is typically quoted per 1% change in volatility (divided by 100).

    Parameters
    ----------
    S : float
        Current spot price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free interest rate (annualized)
    q : float
        Continuous dividend yield (annualized)
    sigma : float
        Volatility (annualized)

    Returns
    -------
    float
        Vega of the option (same for calls and puts)

    Examples
    --------
    >>> bs_vega(100, 100, 1.0, 0.05, 0.0, 0.2)
    37.52385114299608
    """
    if T <= 0 or sigma <= 0:
        return 0.0

    d1 = _d1(S, K, T, r, q, sigma)
    discount = np.exp(-q * T)

    vega = S * discount * norm.pdf(d1) * np.sqrt(T)
    return float(vega)
