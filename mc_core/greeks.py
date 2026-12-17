"""
Greeks estimation using Monte Carlo methods.

Implements:
- Pathwise (IPA) estimators for smooth payoffs
- Likelihood Ratio (LR) estimators for non-smooth payoffs
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from numpy.typing import NDArray

from mc_core.models import GBMModel
from mc_core.payoffs import Payoff
from mc_core.volatility import ConstantVol


@dataclass
class GreeksResult:
    """
    Result of Greeks computation.

    Attributes
    ----------
    delta : Optional[float]
        Delta (∂V/∂S)
    gamma : Optional[float]
        Gamma (∂²V/∂S²)
    vega : Optional[float]
        Vega (∂V/∂σ)
    delta_stderr : Optional[float]
        Standard error of delta estimate
    gamma_stderr : Optional[float]
        Standard error of gamma estimate
    vega_stderr : Optional[float]
        Standard error of vega estimate
    """

    delta: Optional[float] = None
    gamma: Optional[float] = None
    vega: Optional[float] = None
    delta_stderr: Optional[float] = None
    gamma_stderr: Optional[float] = None
    vega_stderr: Optional[float] = None


class GreeksEstimator:
    """
    Greeks estimator using Monte Carlo methods.

    Supports pathwise (IPA) and likelihood ratio (LR) methods.

    Parameters
    ----------
    model : GBMModel
        Asset dynamics model
    seed : int, optional
        Random seed for reproducibility

    Examples
    --------
    >>> from mc_core.volatility import ConstantVol
    >>> from mc_core.models import GBMModel
    >>> from mc_core.payoffs import EuropeanCall
    >>>
    >>> vol = ConstantVol(0.2)
    >>> model = GBMModel(S0=100, r=0.05, q=0.0, vol_model=vol)
    >>> estimator = GreeksEstimator(model, seed=42)
    >>> payoff = EuropeanCall(K=100)
    >>> greeks = estimator.compute_delta(payoff, T=1.0, n_paths=100000)
    >>> print(f"Delta: {greeks.delta:.4f}")
    """

    def __init__(self, model: GBMModel, seed: Optional[int] = None):
        self._model = model
        self._seed = seed

    @property
    def model(self) -> GBMModel:
        """Asset dynamics model."""
        return self._model

    def compute_delta(
        self,
        payoff: Payoff,
        T: float,
        n_paths: int,
        n_steps: int = 1,
        method: str = "pathwise",
    ) -> GreeksResult:
        """
        Compute delta using Monte Carlo.

        Parameters
        ----------
        payoff : Payoff
            Option payoff specification
        T : float
            Time to maturity
        n_paths : int
            Number of Monte Carlo paths
        n_steps : int
            Number of time steps
        method : str
            Estimation method: "pathwise" or "likelihood_ratio"

        Returns
        -------
        GreeksResult
            Result with delta estimate and standard error
        """
        if method == "pathwise":
            samples = self._pathwise_delta_samples(payoff, T, n_paths, n_steps)
        elif method == "likelihood_ratio":
            samples = self._lr_delta_samples(payoff, T, n_paths, n_steps)
        else:
            raise ValueError(f"Unknown method: {method}")
        return GreeksResult(
            delta=float(np.mean(samples)), delta_stderr=self._standard_error(samples)
        )

    @staticmethod
    def _standard_error(samples: NDArray[np.float64]) -> Optional[float]:
        if len(samples) < 2:
            return None
        return float(np.std(samples, ddof=1) / np.sqrt(len(samples)))

    def _paired_seed(self) -> int:
        # An unseeded estimate still needs the same draws on both sides of a bump.
        return self._seed if self._seed is not None else np.random.SeedSequence().entropy

    def _pathwise_delta_samples(
        self, payoff: Payoff, T: float, n_paths: int, n_steps: int
    ) -> NDArray[np.float64]:
        """
        Compute delta using pathwise (IPA) method.

        For European options:
            Delta = E[e^(-rT) * ∂payoff/∂S_T * ∂S_T/∂S_0]
                  = E[e^(-rT) * ∂payoff/∂S_T * S_T/S_0]
        """
        paths, dST_dS0 = self._model.simulate_with_deltas(
            n_paths=n_paths, n_steps=n_steps, T=T, seed=self._seed
        )

        payoff_derivative = payoff.payoff_derivative(paths, dST_dS0)

        if payoff_derivative is None:
            return self._lr_delta_samples(payoff, T, n_paths, n_steps)

        discount = np.exp(-self._model.r * T)
        return discount * payoff_derivative

    def _lr_delta_samples(
        self, payoff: Payoff, T: float, n_paths: int, n_steps: int
    ) -> NDArray[np.float64]:
        """
        Compute delta using likelihood ratio method.

        For GBM under risk-neutral measure:
            Delta = E[e^(-rT) * payoff(S_T) * score]

        where score = ∂log(p(S_T|S_0))/∂S_0

        For log-normal:
            score = (log(S_T/S_0) - (r-q-σ²/2)T) / (S_0 * σ² * T)
        """
        if not isinstance(self._model.vol_model, ConstantVol):
            raise NotImplementedError("LR method requires constant volatility")

        sigma = self._model.vol_model.sigma
        S0 = self._model.S0
        r = self._model.r
        q = self._model.q

        paths = self._model.simulate(
            n_paths=n_paths, n_steps=n_steps, T=T, seed=self._seed, antithetic=False
        )

        ST = paths.terminal_prices
        payoffs = payoff.compute(paths)

        log_return = np.log(ST / S0)
        drift = (r - q - 0.5 * sigma**2) * T
        score = (log_return - drift) / (S0 * sigma**2 * T)

        discount = np.exp(-r * T)
        return discount * payoffs * score

    def compute_gamma(
        self,
        payoff: Payoff,
        T: float,
        n_paths: int,
        n_steps: int = 1,
        bump_size: float = 0.01,
    ) -> GreeksResult:
        """
        Compute gamma using finite difference on delta.

        Gamma = (Delta(S+h) - Delta(S-h)) / (2h)

        Parameters
        ----------
        payoff : Payoff
            Option payoff specification
        T : float
            Time to maturity
        n_paths : int
            Number of Monte Carlo paths
        n_steps : int
            Number of time steps
        bump_size : float
            Relative bump size (fraction of S0)

        Returns
        -------
        GreeksResult
            Result with gamma estimate
        """
        S0 = self._model.S0
        h = bump_size * S0

        model_up = GBMModel(
            S0=S0 + h,
            r=self._model.r,
            q=self._model.q,
            vol_model=self._model.vol_model,
        )
        model_down = GBMModel(
            S0=S0 - h,
            r=self._model.r,
            q=self._model.q,
            vol_model=self._model.vol_model,
        )

        seed = self._paired_seed()
        estimator_up = GreeksEstimator(model_up, seed=seed)
        estimator_down = GreeksEstimator(model_down, seed=seed)
        delta_up = estimator_up._pathwise_delta_samples(payoff, T, n_paths, n_steps)
        delta_down = estimator_down._pathwise_delta_samples(payoff, T, n_paths, n_steps)
        samples = (delta_up - delta_down) / (2 * h)
        return GreeksResult(
            gamma=float(np.mean(samples)), gamma_stderr=self._standard_error(samples)
        )

    def compute_vega(
        self,
        payoff: Payoff,
        T: float,
        n_paths: int,
        n_steps: int = 1,
        bump_size: float = 0.01,
    ) -> GreeksResult:
        """
        Compute vega using finite difference.

        Vega = (V(σ+h) - V(σ-h)) / (2h), with a smaller bump near zero
        and a forward difference at zero volatility.

        Parameters
        ----------
        payoff : Payoff
            Option payoff specification
        T : float
            Time to maturity
        n_paths : int
            Number of Monte Carlo paths
        n_steps : int
            Number of time steps
        bump_size : float
            Absolute bump size for volatility

        Returns
        -------
        GreeksResult
            Result with vega estimate
        """
        if not isinstance(self._model.vol_model, ConstantVol):
            raise NotImplementedError("Vega computation requires constant volatility")

        sigma = self._model.vol_model.sigma
        h = min(bump_size, sigma) if sigma > 0 else bump_size

        from mc_core.engine import MonteCarloEngine

        vol_up = ConstantVol(sigma + h)
        vol_down = ConstantVol(max(sigma - h, 0.0))

        model_up = GBMModel(
            S0=self._model.S0,
            r=self._model.r,
            q=self._model.q,
            vol_model=vol_up,
        )
        model_down = GBMModel(
            S0=self._model.S0,
            r=self._model.r,
            q=self._model.q,
            vol_model=vol_down,
        )

        seed = self._paired_seed()
        engine_up = MonteCarloEngine(model_up, seed=seed)
        engine_down = MonteCarloEngine(model_down, seed=seed)
        payoffs_up = engine_up.price(
            payoff, T, n_paths, n_steps, return_payoffs=True
        ).raw_payoffs
        payoffs_down = engine_down.price(
            payoff, T, n_paths, n_steps, return_payoffs=True
        ).raw_payoffs
        assert payoffs_up is not None and payoffs_down is not None
        samples = (payoffs_up - payoffs_down) / (vol_up.sigma - vol_down.sigma)
        return GreeksResult(
            vega=float(np.mean(samples)), vega_stderr=self._standard_error(samples)
        )

    def compute_all(
        self,
        payoff: Payoff,
        T: float,
        n_paths: int,
        n_steps: int = 1,
    ) -> GreeksResult:
        """
        Compute all available Greeks.

        Parameters
        ----------
        payoff : Payoff
            Option payoff specification
        T : float
            Time to maturity
        n_paths : int
            Number of Monte Carlo paths
        n_steps : int
            Number of time steps

        Returns
        -------
        GreeksResult
            Result with all computed Greeks
        """
        delta_result = self.compute_delta(payoff, T, n_paths, n_steps)
        gamma_result = self.compute_gamma(payoff, T, n_paths, n_steps)

        vega_result = GreeksResult()
        if isinstance(self._model.vol_model, ConstantVol):
            vega_result = self.compute_vega(payoff, T, n_paths, n_steps)

        return GreeksResult(
            delta=delta_result.delta,
            delta_stderr=delta_result.delta_stderr,
            gamma=gamma_result.gamma,
            gamma_stderr=gamma_result.gamma_stderr,
            vega=vega_result.vega,
            vega_stderr=vega_result.vega_stderr,
        )
