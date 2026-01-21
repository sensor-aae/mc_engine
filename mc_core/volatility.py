"""
Volatility models for Monte Carlo simulation.

Volatility is treated as a first-class abstraction, decoupling
asset dynamics from volatility modeling choices.
"""

from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray


class VolModel(ABC):
    """
    Abstract base class for volatility models.

    All volatility models must implement sigma_grid() which returns
    volatility values for a given time grid.
    """

    @abstractmethod
    def sigma_grid(self, t_grid: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return volatility values for each point in the time grid.

        Parameters
        ----------
        t_grid : NDArray[np.float64]
            Array of time points, shape (n_steps,)

        Returns
        -------
        NDArray[np.float64]
            Volatility values at each time point, shape (n_steps,)
        """
        pass

    @abstractmethod
    def sigma_at(self, t: float) -> float:
        """
        Return volatility at a specific time point.

        Parameters
        ----------
        t : float
            Time point

        Returns
        -------
        float
            Volatility at time t
        """
        pass


class ConstantVol(VolModel):
    """
    Constant volatility model.

    The simplest volatility model where σ(t) = σ for all t.

    Parameters
    ----------
    sigma : float
        Constant volatility level (annualized)

    Examples
    --------
    >>> vol = ConstantVol(0.2)
    >>> vol.sigma_at(0.5)
    0.2
    >>> vol.sigma_grid(np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
    array([0.2, 0.2, 0.2, 0.2, 0.2])
    """

    def __init__(self, sigma: float):
        if sigma < 0:
            raise ValueError(f"Volatility must be non-negative, got {sigma}")
        self._sigma = sigma

    @property
    def sigma(self) -> float:
        """Return the constant volatility level."""
        return self._sigma

    def sigma_grid(self, t_grid: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return constant volatility for all time points."""
        return np.full_like(t_grid, self._sigma)

    def sigma_at(self, t: float) -> float:
        """Return constant volatility (independent of t)."""
        return self._sigma

    def __repr__(self) -> str:
        return f"ConstantVol(sigma={self._sigma})"


class TermStructureVol(VolModel):
    """
    Term structure volatility model with piecewise constant volatility.

    Volatility is specified at discrete time points and interpolated
    (piecewise constant, using left values) for intermediate times.

    Parameters
    ----------
    times : NDArray[np.float64]
        Time points where volatility is specified (must be sorted)
    sigmas : NDArray[np.float64]
        Volatility values at each time point

    Examples
    --------
    >>> times = np.array([0.0, 0.5, 1.0])
    >>> sigmas = np.array([0.15, 0.20, 0.25])
    >>> vol = TermStructureVol(times, sigmas)
    >>> vol.sigma_at(0.3)
    0.15
    >>> vol.sigma_at(0.7)
    0.20
    """

    def __init__(self, times: NDArray[np.float64], sigmas: NDArray[np.float64]):
        times = np.asarray(times, dtype=np.float64)
        sigmas = np.asarray(sigmas, dtype=np.float64)

        if len(times) != len(sigmas):
            raise ValueError("times and sigmas must have the same length")
        if len(times) == 0:
            raise ValueError("times and sigmas must not be empty")
        if not np.all(np.diff(times) >= 0):
            raise ValueError("times must be sorted in ascending order")
        if np.any(sigmas < 0):
            raise ValueError("All volatility values must be non-negative")

        self._times = times
        self._sigmas = sigmas

    @property
    def times(self) -> NDArray[np.float64]:
        """Return the time points."""
        return self._times.copy()

    @property
    def sigmas(self) -> NDArray[np.float64]:
        """Return the volatility values."""
        return self._sigmas.copy()

    def sigma_grid(self, t_grid: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return volatility values for the time grid using piecewise constant interpolation."""
        indices = np.searchsorted(self._times, t_grid, side='right') - 1
        indices = np.clip(indices, 0, len(self._sigmas) - 1)
        return self._sigmas[indices]

    def sigma_at(self, t: float) -> float:
        """Return volatility at time t using piecewise constant interpolation."""
        idx = np.searchsorted(self._times, t, side='right') - 1
        idx = max(0, min(idx, len(self._sigmas) - 1))
        return float(self._sigmas[idx])

    def __repr__(self) -> str:
        return f"TermStructureVol(times={self._times}, sigmas={self._sigmas})"
