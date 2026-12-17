"""
Option payoff functions for Monte Carlo pricing.

Payoffs are computed from simulated price paths. Each payoff class
defines how to compute the terminal payoff from path data.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional
import numpy as np
from numpy.typing import NDArray

from mc_core.models import SimulationPaths


class OptionType(Enum):
    """Option type enumeration."""
    CALL = "call"
    PUT = "put"


class Payoff(ABC):
    """
    Abstract base class for option payoffs.

    All payoff classes must implement the compute() method which
    takes simulation paths and returns payoff values for each path.
    """

    @abstractmethod
    def compute(self, paths: SimulationPaths) -> NDArray[np.float64]:
        """
        Compute payoff values from simulated paths.

        Parameters
        ----------
        paths : SimulationPaths
            Simulated price paths

        Returns
        -------
        NDArray[np.float64]
            Payoff values for each path, shape (n_paths,)
        """
        pass

    @property
    @abstractmethod
    def strike(self) -> float:
        """Strike price."""
        pass

    @property
    @abstractmethod
    def option_type(self) -> OptionType:
        """Option type (call or put)."""
        pass

    def payoff_derivative(
        self, paths: SimulationPaths, dST_dS0: NDArray[np.float64]
    ) -> Optional[NDArray[np.float64]]:
        """
        Compute the derivative of payoff with respect to S_T, times dS_T/dS_0.

        Used for pathwise delta estimation. Returns None if the payoff
        is not differentiable (e.g., digital options).

        Parameters
        ----------
        paths : SimulationPaths
            Simulated price paths
        dST_dS0 : NDArray[np.float64]
            Pathwise derivatives dS_T/dS_0

        Returns
        -------
        Optional[NDArray[np.float64]]
            Derivative values, or None if not applicable
        """
        return None


class EuropeanCall(Payoff):
    """
    European call option payoff.

    Payoff at maturity: max(S_T - K, 0)

    Parameters
    ----------
    K : float
        Strike price

    Examples
    --------
    >>> payoff = EuropeanCall(K=100)
    >>> # With paths where terminal prices are [105, 95, 110]
    >>> # Payoffs would be [5, 0, 10]
    """

    def __init__(self, K: float):
        if K <= 0:
            raise ValueError(f"Strike must be positive, got {K}")
        self._K = K

    @property
    def strike(self) -> float:
        return self._K

    @property
    def option_type(self) -> OptionType:
        return OptionType.CALL

    def compute(self, paths: SimulationPaths) -> NDArray[np.float64]:
        """Compute call payoff: max(S_T - K, 0)."""
        return np.maximum(paths.terminal_prices - self._K, 0.0)

    def payoff_derivative(
        self, paths: SimulationPaths, dST_dS0: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """
        Pathwise derivative for call: indicator(S_T > K) * dS_T/dS_0.
        """
        indicator = (paths.terminal_prices > self._K).astype(np.float64)
        return indicator * dST_dS0

    def __repr__(self) -> str:
        return f"EuropeanCall(K={self._K})"


class EuropeanPut(Payoff):
    """
    European put option payoff.

    Payoff at maturity: max(K - S_T, 0)

    Parameters
    ----------
    K : float
        Strike price

    Examples
    --------
    >>> payoff = EuropeanPut(K=100)
    >>> # With paths where terminal prices are [105, 95, 110]
    >>> # Payoffs would be [0, 5, 0]
    """

    def __init__(self, K: float):
        if K <= 0:
            raise ValueError(f"Strike must be positive, got {K}")
        self._K = K

    @property
    def strike(self) -> float:
        return self._K

    @property
    def option_type(self) -> OptionType:
        return OptionType.PUT

    def compute(self, paths: SimulationPaths) -> NDArray[np.float64]:
        """Compute put payoff: max(K - S_T, 0)."""
        return np.maximum(self._K - paths.terminal_prices, 0.0)

    def payoff_derivative(
        self, paths: SimulationPaths, dST_dS0: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """
        Pathwise derivative for put: -indicator(S_T < K) * dS_T/dS_0.
        """
        indicator = (paths.terminal_prices < self._K).astype(np.float64)
        return -indicator * dST_dS0

    def __repr__(self) -> str:
        return f"EuropeanPut(K={self._K})"


class AmericanOption(ABC):
    """Vanilla option whose holder can exercise before or at maturity."""

    @property
    @abstractmethod
    def option_type(self) -> OptionType:
        """Option type (call or put)."""

    def __init__(self, K: float):
        if not np.isfinite(K) or K <= 0:
            raise ValueError(f"Strike must be finite and positive, got {K}")
        self._K = K

    @property
    def strike(self) -> float:
        return self._K

    def exercise_value(self, spots: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute intrinsic value at an exercise date."""
        difference = spots - self.strike
        if self.option_type is OptionType.PUT:
            difference = -difference
        return np.maximum(difference, 0.0)


class AmericanCall(AmericanOption):
    """American call option."""

    option_type = OptionType.CALL


class AmericanPut(AmericanOption):
    """American put option."""

    option_type = OptionType.PUT


class AsianCall(Payoff):
    """
    Asian call option payoff (arithmetic average).

    Payoff at maturity: max(A - K, 0)
    where A = (1/n) * sum(S_ti) is the arithmetic average price.

    Parameters
    ----------
    K : float
        Strike price

    Examples
    --------
    >>> payoff = AsianCall(K=100)
    >>> # Payoff depends on average price over the path
    """

    def __init__(self, K: float):
        if K <= 0:
            raise ValueError(f"Strike must be positive, got {K}")
        self._K = K

    @property
    def strike(self) -> float:
        return self._K

    @property
    def option_type(self) -> OptionType:
        return OptionType.CALL

    def compute(self, paths: SimulationPaths) -> NDArray[np.float64]:
        """Compute Asian call payoff: max(avg(S) - K, 0)."""
        avg_prices = np.mean(paths.paths, axis=1)
        return np.maximum(avg_prices - self._K, 0.0)

    def __repr__(self) -> str:
        return f"AsianCall(K={self._K})"


class AsianPut(Payoff):
    """
    Asian put option payoff (arithmetic average).

    Payoff at maturity: max(K - A, 0)
    where A = (1/n) * sum(S_ti) is the arithmetic average price.

    Parameters
    ----------
    K : float
        Strike price
    """

    def __init__(self, K: float):
        if K <= 0:
            raise ValueError(f"Strike must be positive, got {K}")
        self._K = K

    @property
    def strike(self) -> float:
        return self._K

    @property
    def option_type(self) -> OptionType:
        return OptionType.PUT

    def compute(self, paths: SimulationPaths) -> NDArray[np.float64]:
        """Compute Asian put payoff: max(K - avg(S), 0)."""
        avg_prices = np.mean(paths.paths, axis=1)
        return np.maximum(self._K - avg_prices, 0.0)

    def __repr__(self) -> str:
        return f"AsianPut(K={self._K})"


class BarrierType(Enum):
    """Barrier option type."""
    UP_AND_OUT = "up_and_out"
    UP_AND_IN = "up_and_in"
    DOWN_AND_OUT = "down_and_out"
    DOWN_AND_IN = "down_and_in"


class BarrierCall(Payoff):
    """
    Barrier call option payoff.

    Parameters
    ----------
    K : float
        Strike price
    barrier : float
        Barrier level
    barrier_type : BarrierType
        Type of barrier (up/down, in/out)
    """

    def __init__(self, K: float, barrier: float, barrier_type: BarrierType):
        if K <= 0:
            raise ValueError(f"Strike must be positive, got {K}")
        if barrier <= 0:
            raise ValueError(f"Barrier must be positive, got {barrier}")
        self._K = K
        self._barrier = barrier
        self._barrier_type = barrier_type

    @property
    def strike(self) -> float:
        return self._K

    @property
    def barrier(self) -> float:
        return self._barrier

    @property
    def barrier_type(self) -> BarrierType:
        return self._barrier_type

    @property
    def option_type(self) -> OptionType:
        return OptionType.CALL

    def compute(self, paths: SimulationPaths) -> NDArray[np.float64]:
        """Compute barrier call payoff based on barrier type."""
        vanilla_payoff = np.maximum(paths.terminal_prices - self._K, 0.0)

        if self._barrier_type == BarrierType.UP_AND_OUT:
            max_prices = np.max(paths.paths, axis=1)
            knocked_out = max_prices >= self._barrier
            return np.where(knocked_out, 0.0, vanilla_payoff)

        elif self._barrier_type == BarrierType.UP_AND_IN:
            max_prices = np.max(paths.paths, axis=1)
            knocked_in = max_prices >= self._barrier
            return np.where(knocked_in, vanilla_payoff, 0.0)

        elif self._barrier_type == BarrierType.DOWN_AND_OUT:
            min_prices = np.min(paths.paths, axis=1)
            knocked_out = min_prices <= self._barrier
            return np.where(knocked_out, 0.0, vanilla_payoff)

        else:  # DOWN_AND_IN
            min_prices = np.min(paths.paths, axis=1)
            knocked_in = min_prices <= self._barrier
            return np.where(knocked_in, vanilla_payoff, 0.0)

    def __repr__(self) -> str:
        return f"BarrierCall(K={self._K}, barrier={self._barrier}, type={self._barrier_type.value})"


class BarrierPut(Payoff):
    """
    Barrier put option payoff.

    Parameters
    ----------
    K : float
        Strike price
    barrier : float
        Barrier level
    barrier_type : BarrierType
        Type of barrier (up/down, in/out)
    """

    def __init__(self, K: float, barrier: float, barrier_type: BarrierType):
        if K <= 0:
            raise ValueError(f"Strike must be positive, got {K}")
        if barrier <= 0:
            raise ValueError(f"Barrier must be positive, got {barrier}")
        self._K = K
        self._barrier = barrier
        self._barrier_type = barrier_type

    @property
    def strike(self) -> float:
        return self._K

    @property
    def barrier(self) -> float:
        return self._barrier

    @property
    def barrier_type(self) -> BarrierType:
        return self._barrier_type

    @property
    def option_type(self) -> OptionType:
        return OptionType.PUT

    def compute(self, paths: SimulationPaths) -> NDArray[np.float64]:
        """Compute barrier put payoff based on barrier type."""
        vanilla_payoff = np.maximum(self._K - paths.terminal_prices, 0.0)

        if self._barrier_type == BarrierType.UP_AND_OUT:
            max_prices = np.max(paths.paths, axis=1)
            knocked_out = max_prices >= self._barrier
            return np.where(knocked_out, 0.0, vanilla_payoff)

        elif self._barrier_type == BarrierType.UP_AND_IN:
            max_prices = np.max(paths.paths, axis=1)
            knocked_in = max_prices >= self._barrier
            return np.where(knocked_in, vanilla_payoff, 0.0)

        elif self._barrier_type == BarrierType.DOWN_AND_OUT:
            min_prices = np.min(paths.paths, axis=1)
            knocked_out = min_prices <= self._barrier
            return np.where(knocked_out, 0.0, vanilla_payoff)

        else:  # DOWN_AND_IN
            min_prices = np.min(paths.paths, axis=1)
            knocked_in = min_prices <= self._barrier
            return np.where(knocked_in, vanilla_payoff, 0.0)

    def __repr__(self) -> str:
        return f"BarrierPut(K={self._K}, barrier={self._barrier}, type={self._barrier_type.value})"


class DigitalCall(Payoff):
    """
    Digital (binary) call option payoff (cash-or-nothing).

    Pays a fixed amount if S_T > K, otherwise 0.

    Parameters
    ----------
    K : float
        Strike price
    payout : float, default 1.0
        Fixed payout amount
    """

    def __init__(self, K: float, payout: float = 1.0):
        if K <= 0:
            raise ValueError(f"Strike must be positive, got {K}")
        if payout <= 0:
            raise ValueError(f"Payout must be positive, got {payout}")
        self._K = K
        self._payout = payout

    @property
    def strike(self) -> float:
        return self._K

    @property
    def option_type(self) -> OptionType:
        return OptionType.CALL

    def compute(self, paths: SimulationPaths) -> NDArray[np.float64]:
        """Compute digital call payoff: payout if S_T > K, else 0."""
        return np.where(paths.terminal_prices > self._K, self._payout, 0.0)

    def __repr__(self) -> str:
        return f"DigitalCall(K={self._K}, payout={self._payout})"


class DigitalPut(Payoff):
    """
    Digital (binary) put option payoff (cash-or-nothing).

    Pays a fixed amount if S_T < K, otherwise 0.

    Parameters
    ----------
    K : float
        Strike price
    payout : float, default 1.0
        Fixed payout amount
    """

    def __init__(self, K: float, payout: float = 1.0):
        if K <= 0:
            raise ValueError(f"Strike must be positive, got {K}")
        if payout <= 0:
            raise ValueError(f"Payout must be positive, got {payout}")
        self._K = K
        self._payout = payout

    @property
    def strike(self) -> float:
        return self._K

    @property
    def option_type(self) -> OptionType:
        return OptionType.PUT

    def compute(self, paths: SimulationPaths) -> NDArray[np.float64]:
        """Compute digital put payoff: payout if S_T < K, else 0."""
        return np.where(paths.terminal_prices < self._K, self._payout, 0.0)

    def __repr__(self) -> str:
        return f"DigitalPut(K={self._K}, payout={self._payout})"
