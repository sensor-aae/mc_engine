"""
Asset dynamics models for Monte Carlo simulation.

Implements Geometric Brownian Motion (GBM) with support for
time-varying volatility through the VolModel abstraction.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from numpy.typing import NDArray

from mc_core.volatility import VolModel, ConstantVol


@dataclass
class SimulationPaths:
    """
    Container for simulated asset price paths.

    Attributes
    ----------
    paths : NDArray[np.float64]
        Simulated price paths, shape (n_paths, n_steps + 1)
        paths[:, 0] is S0 for all paths
        paths[:, -1] is terminal price S_T
    t_grid : NDArray[np.float64]
        Time grid, shape (n_steps + 1,)
    """

    paths: NDArray[np.float64]
    t_grid: NDArray[np.float64]

    @property
    def n_paths(self) -> int:
        """Number of simulated paths."""
        return self.paths.shape[0]

    @property
    def n_steps(self) -> int:
        """Number of time steps."""
        return self.paths.shape[1] - 1

    @property
    def terminal_prices(self) -> NDArray[np.float64]:
        """Terminal prices S_T for all paths."""
        return self.paths[:, -1]

    @property
    def S0(self) -> float:
        """Initial spot price."""
        return float(self.paths[0, 0])


class GBMModel:
    """
    Geometric Brownian Motion model for asset price dynamics.

    Under the risk-neutral measure:
        dS = (r - q) S dt + σ(t) S dW

    where:
        - r: risk-free rate
        - q: continuous dividend yield
        - σ(t): volatility (from VolModel)
        - W: standard Brownian motion

    Parameters
    ----------
    S0 : float
        Initial spot price
    r : float
        Risk-free interest rate (annualized)
    q : float
        Continuous dividend yield (annualized)
    vol_model : VolModel
        Volatility model

    Examples
    --------
    >>> vol = ConstantVol(0.2)
    >>> model = GBMModel(S0=100, r=0.05, q=0.0, vol_model=vol)
    >>> paths = model.simulate(n_paths=10000, n_steps=252, T=1.0, seed=42)
    >>> paths.terminal_prices.mean()  # Should be close to 100 * exp(0.05)
    """

    def __init__(
        self, S0: float, r: float, q: float, vol_model: VolModel
    ):
        if S0 <= 0:
            raise ValueError(f"S0 must be positive, got {S0}")
        self._S0 = S0
        self._r = r
        self._q = q
        self._vol_model = vol_model

    @property
    def S0(self) -> float:
        """Initial spot price."""
        return self._S0

    @property
    def r(self) -> float:
        """Risk-free rate."""
        return self._r

    @property
    def q(self) -> float:
        """Dividend yield."""
        return self._q

    @property
    def vol_model(self) -> VolModel:
        """Volatility model."""
        return self._vol_model

    def simulate(
        self,
        n_paths: int,
        n_steps: int,
        T: float,
        seed: Optional[int | np.random.Generator] = None,
        antithetic: bool = False,
    ) -> SimulationPaths:
        """
        Simulate GBM price paths.

        Uses the exact solution (log-normal distribution) at each time step:
            S_{t+dt} = S_t * exp[(r - q - σ²/2)dt + σ√dt * Z]

        Parameters
        ----------
        n_paths : int
            Number of Monte Carlo paths
        n_steps : int
            Number of time steps
        T : float
            Time to maturity (in years)
        seed : int or numpy.random.Generator, optional
            Random seed or generator for reproducibility
        antithetic : bool, default False
            If True, use antithetic variates (returns 2*n_paths paths)

        Returns
        -------
        SimulationPaths
            Container with simulated paths and time grid
        """
        if n_paths <= 0:
            raise ValueError(f"n_paths must be positive, got {n_paths}")
        if n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}")
        if T <= 0:
            raise ValueError(f"T must be positive, got {T}")

        rng = np.random.default_rng(seed)
        dt = T / n_steps
        t_grid = np.linspace(0, T, n_steps + 1)

        sigma_grid = self._vol_model.sigma_grid(t_grid[:-1])

        Z = rng.standard_normal((n_paths, n_steps))

        if antithetic:
            Z = np.vstack([Z, -Z])
            actual_paths = 2 * n_paths
        else:
            actual_paths = n_paths

        paths = np.zeros((actual_paths, n_steps + 1))
        paths[:, 0] = self._S0

        drift = (self._r - self._q - 0.5 * sigma_grid**2) * dt
        diffusion = sigma_grid * np.sqrt(dt)

        if antithetic:
            Z_full = np.vstack([Z[:n_paths], -Z[:n_paths]])
        else:
            Z_full = Z

        log_returns = drift + diffusion * Z_full
        log_S = np.log(self._S0) + np.cumsum(log_returns, axis=1)
        paths[:, 1:] = np.exp(log_S)

        return SimulationPaths(paths=paths, t_grid=t_grid)

    def simulate_with_deltas(
        self,
        n_paths: int,
        n_steps: int,
        T: float,
        seed: Optional[int] = None,
    ) -> tuple[SimulationPaths, NDArray[np.float64]]:
        """
        Simulate GBM paths and compute pathwise derivatives dS_T/dS_0.

        Used for pathwise delta estimation. For GBM:
            dS_T/dS_0 = S_T/S_0

        Parameters
        ----------
        n_paths : int
            Number of Monte Carlo paths
        n_steps : int
            Number of time steps
        T : float
            Time to maturity (in years)
        seed : int, optional
            Random seed for reproducibility

        Returns
        -------
        tuple[SimulationPaths, NDArray[np.float64]]
            Simulated paths and pathwise derivatives dS_T/dS_0
        """
        paths = self.simulate(n_paths, n_steps, T, seed, antithetic=False)
        dST_dS0 = paths.terminal_prices / self._S0
        return paths, dST_dS0

    def __repr__(self) -> str:
        return f"GBMModel(S0={self._S0}, r={self._r}, q={self._q}, vol={self._vol_model})"
