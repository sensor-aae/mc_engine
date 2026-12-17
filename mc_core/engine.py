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
        Use the matching European option as a Black-Scholes control variate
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

        seed = np.random.SeedSequence(self._seed)
        rng = np.random.default_rng(seed)
        discount = np.exp(-self._model.r * T)
        use_antithetic = variance_reduction.antithetic
        american_policy = None
        american_beta = american_control_price = 0.0
        if isinstance(payoff, AmericanOption):
            if n_paths < 2 or n_steps < 2:
                raise ValueError("American options require at least two paths and two steps")
            american_policy = self._fit_american_policy(payoff, T, n_paths, n_steps, rng)
            if variance_reduction.control_variate:
                pilot_rng = np.random.default_rng(seed.spawn(1)[0])
                american_beta, american_control_price = self._fit_american_control(
                    payoff, american_policy, T, n_paths, n_steps, use_antithetic, pilot_rng
                )

        use_european_control = (
            variance_reduction.control_variate
            and isinstance(self._model.vol_model, ConstantVol)
            and isinstance(payoff, (EuropeanCall, EuropeanPut))
        )
        # Limit the number of time-step values held in memory at once.
        # The European control variate fits one coefficient across all paths.
        batch_size = self._paths_per_batch(n_steps, use_antithetic)
        paths_per_batch = n_paths if use_european_control else batch_size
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
                payoffs = self._average_pairs(payoffs)
            if american_beta and isinstance(payoff, AmericanOption):
                control = discount * payoff.exercise_value(paths.terminal_prices)
                if use_antithetic:
                    control = self._average_pairs(control)
                payoffs -= american_beta * (control - american_control_price)
            if use_european_control and isinstance(payoff, (EuropeanCall, EuropeanPut)):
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

    @staticmethod
    def _paths_per_batch(n_steps: int, antithetic: bool) -> int:
        return max(1, 1_000_000 // (n_steps * (2 if antithetic else 1)))

    @staticmethod
    def _average_pairs(values: NDArray[np.float64]) -> NDArray[np.float64]:
        n = len(values) // 2
        return 0.5 * (values[:n] + values[n:])

    @staticmethod
    def _control_coefficient(
        payoffs: NDArray[np.float64], control: NDArray[np.float64]
    ) -> float:
        if len(control) < 2:
            return 0.0
        covariance = np.cov(payoffs, control)
        variance = covariance[1, 1]
        return float(covariance[0, 1] / variance) if variance > 1e-10 else 0.0

    def _fit_american_control(
        self,
        payoff: AmericanOption,
        policy: AmericanExercisePolicy,
        T: float,
        n_paths: int,
        n_steps: int,
        antithetic: bool,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        """Fit the control coefficient on paths separate from pricing and policy fitting."""
        if policy.exercise_now:
            return 0.0, 0.0

        # GBM uses the left endpoint of each time step. Its European terminal
        # payoff has a Black–Scholes price at the RMS volatility on that grid.
        times = np.linspace(0, T, n_steps + 1)[:-1]
        sigmas = self._model.vol_model.sigma_grid(times)
        sigma = float(np.sqrt(np.mean(sigmas**2)))
        if sigma == 0:
            return 0.0, 0.0

        benchmark = (
            black_scholes_call if payoff.option_type is OptionType.CALL else black_scholes_put
        )
        control_price = benchmark(
            self._model.S0, payoff.strike, T, self._model.r, self._model.q, sigma
        )
        if not policy.continuation:
            # If the fitted rule waits until expiry, the two payoffs coincide.
            return 1.0, control_price

        pilot_count = min(max(n_paths, 512), 4_096, self._paths_per_batch(n_steps, antithetic))
        paths = self._model.simulate(pilot_count, n_steps, T, seed=rng, antithetic=antithetic)
        payoffs = policy.discounted_payoffs(payoff, paths, self._model.r)
        control = np.exp(-self._model.r * T) * payoff.exercise_value(paths.terminal_prices)
        if antithetic:
            payoffs = self._average_pairs(payoffs)
            control = self._average_pairs(control)
        return self._control_coefficient(payoffs, control), control_price

    def _apply_control_variate(
        self,
        discounted_payoffs: NDArray[np.float64],
        payoff: EuropeanCall | EuropeanPut,
        T: float,
        paths: SimulationPaths,
    ) -> NDArray[np.float64]:
        """Adjust European payoff samples using their known Black–Scholes mean."""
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
                control_values = self._average_pairs(control_values)
            else:
                return discounted_payoffs

        beta = self._control_coefficient(discounted_payoffs, control_values)
        return discounted_payoffs - beta * (control_values - bs_price)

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
