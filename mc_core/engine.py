"""
Monte Carlo pricing engine.

Core engine for pricing derivatives using Monte Carlo simulation
with support for variance reduction techniques.
"""

from dataclasses import dataclass
from typing import Optional
import time
import numpy as np
from numpy.typing import NDArray

from mc_core.american import AmericanExercisePolicy
from mc_core.models import GBMModel, SimulationPaths
from mc_core.payoffs import AmericanOption, EuropeanCall, EuropeanPut, OptionType, Payoff
from mc_core.volatility import ConstantVol
from mc_core.black_scholes import black_scholes_call, black_scholes_put


@dataclass
class PricingResult:
    """
    Result of Monte Carlo pricing.

    Attributes
    ----------
    price : float
        Estimated option price
    stderr : float
        Standard error of the estimate
    ci95 : tuple[float, float]
        95% confidence interval (lower, upper)
    n_paths : int
        Number of paths used
    runtime_ms : float
        Computation time in milliseconds
    raw_payoffs : Optional[NDArray[np.float64]]
        Raw discounted payoff values (if requested)
    """

    price: float
    stderr: float
    ci95: tuple[float, float]
    n_paths: int
    runtime_ms: float
    raw_payoffs: Optional[NDArray[np.float64]] = None


@dataclass
class VarianceReductionConfig:
    """
    Configuration for variance reduction techniques.

    Attributes
    ----------
    antithetic : bool
        Use antithetic variates
    control_variate : bool
        Use control variate (Black-Scholes benchmark)
    """

    antithetic: bool = False
    control_variate: bool = False


class MonteCarloEngine:
    """
    Monte Carlo pricing engine for options.

    Supports:
    - Standard Monte Carlo simulation
    - Antithetic variates
    - Control variates (using Black-Scholes as benchmark)
    - Longstaff–Schwartz exercise for American options
    - Confidence interval estimation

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
    >>> engine = MonteCarloEngine(model, seed=42)
    >>> payoff = EuropeanCall(K=100)
    >>> result = engine.price(payoff, T=1.0, n_paths=100000, n_steps=1)
    >>> print(f"Price: {result.price:.4f} +/- {result.stderr:.4f}")
    """

    def __init__(self, model: GBMModel, seed: Optional[int] = None):
        self._model = model
        self._seed = seed

    @property
    def model(self) -> GBMModel:
        """Asset dynamics model."""
        return self._model

    def price(
        self,
        payoff: Payoff | AmericanOption,
        T: float,
        n_paths: int,
        n_steps: int = 1,
        variance_reduction: Optional[VarianceReductionConfig] = None,
        return_payoffs: bool = False,
    ) -> PricingResult:
        """
        Price an option using Monte Carlo simulation.

        Parameters
        ----------
        payoff : Payoff or AmericanOption
            Option payoff specification
        T : float
            Time to maturity (in years)
        n_paths : int
            Number of Monte Carlo paths
        n_steps : int, default 1
            Number of time steps. American options require at least two steps
            and may exercise at time zero and on the simulated time grid.
        variance_reduction : VarianceReductionConfig, optional
            Variance reduction configuration
        return_payoffs : bool, default False
            If True, include raw payoffs in result

        Returns
        -------
        PricingResult
            Pricing result with price, standard error, and confidence interval
        """
        if n_paths <= 0:
            raise ValueError(f"n_paths must be positive, got {n_paths}")
        if n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}")
        start_time = time.perf_counter()

        if variance_reduction is None:
            variance_reduction = VarianceReductionConfig()

        rng = np.random.default_rng(self._seed)
        american_policy = None
        if isinstance(payoff, AmericanOption):
            if n_paths < 2 or n_steps < 2:
                raise ValueError("American options require at least two paths and two steps")
            if variance_reduction.control_variate:
                raise ValueError("Control variates are unavailable for American options")
            american_policy = self._fit_american_policy(payoff, T, n_paths, n_steps, rng)

        discount = np.exp(-self._model.r * T)
        use_antithetic = variance_reduction.antithetic

        use_control = (
            variance_reduction.control_variate
            and isinstance(self._model.vol_model, ConstantVol)
            and isinstance(payoff, (EuropeanCall, EuropeanPut))
        )
        # Limit the number of time-step values held in memory at once.
        # The European control variate fits one coefficient across all paths.
        paths_per_batch = n_paths if use_control else max(
            1, 1_000_000 // (n_steps * (2 if use_antithetic else 1))
        )
        discounted_payoffs = np.empty(n_paths, dtype=np.float64)
        for offset in range(0, n_paths, paths_per_batch):
            count = min(paths_per_batch, n_paths - offset)
            paths = self._model.simulate(
                n_paths=count,
                n_steps=n_steps,
                T=T,
                seed=rng,
                antithetic=use_antithetic,
            )
            if isinstance(payoff, AmericanOption):
                assert american_policy is not None
                payoffs = american_policy.discounted_payoffs(payoff, paths, self._model.r)
            else:
                payoffs = discount * payoff.compute(paths)
            if use_antithetic:
                payoffs = 0.5 * (payoffs[:count] + payoffs[count:])
            if use_control and isinstance(payoff, (EuropeanCall, EuropeanPut)):
                payoffs = self._apply_control_variate(payoffs, payoff, T, paths)
            discounted_payoffs[offset:offset + count] = payoffs
            del paths

        actual_n_paths = n_paths
        price = float(np.mean(discounted_payoffs))
        stderr = float(np.std(discounted_payoffs, ddof=1) / np.sqrt(actual_n_paths))

        z_95 = 1.96
        ci_lower = price - z_95 * stderr
        ci_upper = price + z_95 * stderr

        runtime_ms = (time.perf_counter() - start_time) * 1000

        return PricingResult(
            price=price,
            stderr=stderr,
            ci95=(ci_lower, ci_upper),
            n_paths=actual_n_paths,
            runtime_ms=runtime_ms,
            raw_payoffs=discounted_payoffs if return_payoffs else None,
        )

    def _fit_american_policy(
        self,
        payoff: AmericanOption,
        T: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
    ) -> AmericanExercisePolicy:
        # With no dividends and nonnegative rates, holding a call to expiry is optimal.
        if (
            payoff.option_type is OptionType.CALL
            and self._model.q <= 0
            and self._model.r >= 0
        ):
            return AmericanExercisePolicy([])

        # Bound the training matrix independently of the batched pricing paths.
        training_count = min(n_paths, max(2, 4_000_000 // (n_steps + 1)))
        training_paths = self._model.simulate(training_count, n_steps, T, seed=rng)
        policy = AmericanExercisePolicy.fit(payoff, training_paths, self._model.r)
        del training_paths

        selection_paths = self._model.simulate(
            max(2, training_count // 2), n_steps, T, seed=rng
        )
        return policy.select(payoff, selection_paths, self._model.r)

    def _apply_control_variate(
        self,
        discounted_payoffs: NDArray[np.float64],
        payoff: EuropeanCall | EuropeanPut,
        T: float,
        paths: SimulationPaths,
    ) -> NDArray[np.float64]:
        """
        Apply control variate technique using Black-Scholes as control.

        Uses the terminal stock price as control variate with known
        expected value under risk-neutral measure.

        For European options with constant volatility, we can use the
        BS price directly as control.
        """
        if not isinstance(self._model.vol_model, ConstantVol):
            return discounted_payoffs

        sigma = self._model.vol_model.sigma
        S0 = self._model.S0
        r = self._model.r
        q = self._model.q
        K = payoff.strike

        if isinstance(payoff, EuropeanCall):
            bs_price = black_scholes_call(S0, K, T, r, q, sigma)
            control_payoff = EuropeanCall(K)
        elif isinstance(payoff, EuropeanPut):
            bs_price = black_scholes_put(S0, K, T, r, q, sigma)
            control_payoff = EuropeanPut(K)
        else:
            return discounted_payoffs

        discount = np.exp(-r * T)
        control_values = discount * control_payoff.compute(paths)

        if len(control_values) != len(discounted_payoffs):
            if len(control_values) == 2 * len(discounted_payoffs):
                n = len(discounted_payoffs)
                control_values = 0.5 * (control_values[:n] + control_values[n:])
            else:
                return discounted_payoffs

        cov_matrix = np.cov(discounted_payoffs, control_values)
        if cov_matrix.shape == (2, 2):
            var_control = cov_matrix[1, 1]
            if var_control > 1e-10:
                cov_xy = cov_matrix[0, 1]
                beta = cov_xy / var_control
                adjusted_payoffs = discounted_payoffs - beta * (control_values - bs_price)
                return adjusted_payoffs

        return discounted_payoffs

    def convergence_study(
        self,
        payoff: Payoff | AmericanOption,
        T: float,
        path_counts: list[int],
        n_steps: int = 1,
        variance_reduction: Optional[VarianceReductionConfig] = None,
    ) -> list[PricingResult]:
        """
        Run convergence study with increasing number of paths.

        Useful for visualizing how the Monte Carlo estimate converges
        and how variance reduction affects the convergence.

        Parameters
        ----------
        payoff : Payoff or AmericanOption
            Option payoff specification
        T : float
            Time to maturity
        path_counts : list[int]
            List of path counts to test
        n_steps : int
            Number of time steps
        variance_reduction : VarianceReductionConfig, optional
            Variance reduction configuration

        Returns
        -------
        list[PricingResult]
            Results for each path count
        """
        results = []
        for n_paths in path_counts:
            result = self.price(
                payoff=payoff,
                T=T,
                n_paths=n_paths,
                n_steps=n_steps,
                variance_reduction=variance_reduction,
            )
            results.append(result)
        return results
