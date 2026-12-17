"""
Greeks estimation using Monte Carlo methods.

Implements:
- Pathwise (IPA) estimators for smooth payoffs
- Likelihood Ratio (LR) estimators for terminal payoffs
- Common-random-number repricing for all supported option types
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional
import numpy as np
from numpy.typing import NDArray

from mc_core.engine import MonteCarloEngine, VarianceReductionConfig
from mc_core.models import GBMModel
from mc_core.payoffs import (
    AmericanOption,
    BarrierCall,
    BarrierPut,
    BarrierType,
    EuropeanCall,
    EuropeanPut,
    Payoff,
)
from mc_core.volatility import ConstantVol, TermStructureVol, VolModel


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

    def _discounted_samples(
        self,
        payoff: Payoff | AmericanOption,
        T: float,
        n_paths: int,
        n_steps: int,
        seed: int,
        variance_reduction: VarianceReductionConfig | None = None,
        *,
        spot: float | None = None,
        volatility: VolModel | None = None,
    ) -> NDArray[np.float64]:
        model = GBMModel(
            S0=self._model.S0 if spot is None else spot,
            r=self._model.r,
            q=self._model.q,
            vol_model=self._model.vol_model if volatility is None else volatility,
        )
        result = MonteCarloEngine(model, seed=seed).price(
            payoff, T, n_paths, n_steps, variance_reduction, return_payoffs=True
        )
        assert result.raw_payoffs is not None
        return result.raw_payoffs

    def _vega_samples(
        self, reprice: Callable[..., NDArray[np.float64]], bump_size: float
    ) -> NDArray[np.float64]:
        vol = self._model.vol_model
        if isinstance(vol, ConstantVol):
            sigma = vol.sigma
            h = min(bump_size, sigma) if sigma > 0 else bump_size
            up = ConstantVol(sigma + h)
            down = ConstantVol(max(sigma - h, 0.0))
            width = up.sigma - down.sigma
        elif isinstance(vol, TermStructureVol):
            sigmas = vol.sigmas
            # Shift every point by the same amount. Use a forward difference
            # near zero so the shifted curve still has nonnegative volatility.
            symmetric = sigmas.min() >= bump_size
            width = 2 * bump_size if symmetric else bump_size
            up = TermStructureVol(vol.times, sigmas + bump_size)
            down = TermStructureVol(vol.times, sigmas - bump_size) if symmetric else vol
        else:
            raise NotImplementedError("Vega requires a constant or term-structure volatility model")

        return (reprice(volatility=up) - reprice(volatility=down)) / width

    def compute_vega(
        self,
        payoff: Payoff | AmericanOption,
        T: float,
        n_paths: int,
        n_steps: int = 1,
        bump_size: float = 0.01,
    ) -> GreeksResult:
        """Estimate vega per unit of volatility, using a parallel curve shift if needed."""
        if not np.isfinite(bump_size) or bump_size <= 0:
            raise ValueError("Volatility bump must be finite and positive")
        seed = self._paired_seed()

        def reprice(*, volatility: VolModel) -> NDArray[np.float64]:
            return self._discounted_samples(payoff, T, n_paths, n_steps, seed, volatility=volatility)

        samples = self._vega_samples(reprice, bump_size)
        return GreeksResult(vega=float(np.mean(samples)), vega_stderr=self._standard_error(samples))

    def _spot_stencil(self, payoff: Payoff | AmericanOption, h: float) -> int:
        """Use a one-sided stencil if a bump would change the time-zero barrier event."""
        if not isinstance(payoff, (BarrierCall, BarrierPut)):
            return 0

        spot, barrier = self._model.S0, payoff.barrier
        upward = payoff.barrier_type in (BarrierType.UP_AND_IN, BarrierType.UP_AND_OUT)
        if spot - h <= barrier <= spot + h:
            if spot == barrier:
                return 1 if upward else -1
            return 1 if spot > barrier else -1
        return 0

    def compute_all(
        self,
        payoff: Payoff | AmericanOption,
        T: float,
        n_paths: int,
        n_steps: int = 1,
        *,
        variance_reduction: VarianceReductionConfig | None = None,
        base_payoffs: NDArray[np.float64] | None = None,
    ) -> GreeksResult:
        """Estimate delta, gamma and vega using the same simulation grid as the price.

        If supplied, base_payoffs must come from this model with the same seed,
        path count, step count, and variance-reduction settings.
        """
        if isinstance(payoff, (EuropeanCall, EuropeanPut)):
            delta = self.compute_delta(payoff, T, n_paths, n_steps)
            gamma = self.compute_gamma(payoff, T, n_paths, n_steps)
            vega = GreeksResult()
            if isinstance(self._model.vol_model, (ConstantVol, TermStructureVol)):
                vega = self.compute_vega(payoff, T, n_paths, n_steps)
            return GreeksResult(
                delta=delta.delta,
                gamma=gamma.gamma,
                vega=vega.vega,
                delta_stderr=delta.delta_stderr,
                gamma_stderr=gamma.gamma_stderr,
                vega_stderr=vega.vega_stderr,
            )

        seed = self._paired_seed()
        if base_payoffs is not None and (self._seed is None or len(base_payoffs) != n_paths):
            raise ValueError("Base payoffs require a matching seed and path count")

        def reprice(
            *, spot: float | None = None, volatility: VolModel | None = None
        ) -> NDArray[np.float64]:
            return self._discounted_samples(
                payoff, T, n_paths, n_steps, seed, variance_reduction,
                spot=spot, volatility=volatility,
            )

        spot = self._model.S0
        h = 0.01 * spot
        base = reprice() if base_payoffs is None else base_payoffs
        direction = self._spot_stencil(payoff, h)
        if direction:
            step = direction * h
            first_move = reprice(spot=spot + step) - base
            second_move = reprice(spot=spot + 2 * step) - base
            delta_samples = (4 * first_move - second_move) / (2 * step)
            gamma_samples = (second_move - 2 * first_move) / h**2
        else:
            up_move = reprice(spot=spot + h) - base
            down_move = reprice(spot=spot - h) - base
            delta_samples = (up_move - down_move) / (2 * h)
            gamma_samples = (up_move + down_move) / h**2

        vega_samples = self._vega_samples(reprice, bump_size=0.01)
        return GreeksResult(
            delta=float(np.mean(delta_samples)),
            gamma=float(np.mean(gamma_samples)),
            vega=float(np.mean(vega_samples)),
            delta_stderr=self._standard_error(delta_samples),
            gamma_stderr=self._standard_error(gamma_samples),
            vega_stderr=self._standard_error(vega_samples),
        )
