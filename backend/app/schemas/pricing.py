"""Pydantic schemas for pricing API."""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator, model_validator


class ProductType(str, Enum):
    """Supported option product types."""
    EUROPEAN_CALL = "EUROPEAN_CALL"
    EUROPEAN_PUT = "EUROPEAN_PUT"
    AMERICAN_CALL = "AMERICAN_CALL"
    AMERICAN_PUT = "AMERICAN_PUT"
    ASIAN_CALL = "ASIAN_CALL"
    ASIAN_PUT = "ASIAN_PUT"
    BARRIER_CALL = "BARRIER_CALL"
    BARRIER_PUT = "BARRIER_PUT"
    DIGITAL_CALL = "DIGITAL_CALL"
    DIGITAL_PUT = "DIGITAL_PUT"


class BarrierDirection(str, Enum):
    """Barrier direction."""
    UP = "UP"
    DOWN = "DOWN"


class BarrierKnockType(str, Enum):
    """Barrier knock type."""
    IN = "IN"
    OUT = "OUT"


class ProductConfig(BaseModel):
    """Option product configuration."""

    type: ProductType = Field(..., description="Option type")
    S0: float = Field(..., gt=0, description="Initial spot price")
    K: float = Field(..., gt=0, description="Strike price")
    T: float = Field(..., gt=0, le=30, description="Time to maturity in years")

    barrier: Optional[float] = Field(
        None, gt=0, description="Barrier level (for barrier options)"
    )
    barrier_direction: Optional[BarrierDirection] = Field(
        None, description="Barrier direction (UP or DOWN)"
    )
    barrier_knock_type: Optional[BarrierKnockType] = Field(
        None, description="Barrier knock type (IN or OUT)"
    )
    digital_payout: Optional[float] = Field(
        None, gt=0, description="Fixed payout for digital options"
    )

    @model_validator(mode="after")
    def validate_barrier_params(self):
        """Validate barrier parameters are provided for barrier options."""
        if self.type in [ProductType.BARRIER_CALL, ProductType.BARRIER_PUT]:
            if self.barrier is None:
                raise ValueError("Barrier level required for barrier options")
            if self.barrier_direction is None:
                raise ValueError("Barrier direction required for barrier options")
            if self.barrier_knock_type is None:
                raise ValueError("Barrier knock type required for barrier options")
        return self


class MarketConfig(BaseModel):
    """Market parameters."""

    r: float = Field(..., ge=-0.1, le=0.5, description="Risk-free rate")
    q: float = Field(0.0, ge=0, le=0.3, description="Continuous dividend yield")


class VolMode(str, Enum):
    """Volatility model mode."""
    CONSTANT = "constant"
    TERM_STRUCTURE = "term_structure"


class VolConfig(BaseModel):
    """Volatility configuration."""

    mode: VolMode = Field(VolMode.CONSTANT, description="Volatility model mode")
    params: dict = Field(
        default_factory=lambda: {"sigma": 0.2},
        description="Volatility parameters"
    )

    @field_validator("params")
    @classmethod
    def validate_params(cls, v, info):
        """Validate volatility parameters."""
        if "sigma" in v:
            sigma = v["sigma"]
            if not isinstance(sigma, (int, float)):
                raise ValueError("sigma must be a number")
            if sigma < 0 or sigma > 5:
                raise ValueError("sigma must be between 0 and 5")
        return v


class VarianceReductionSettings(BaseModel):
    """Variance reduction settings."""

    antithetic: bool = Field(False, description="Use antithetic variates")
    control_variate: bool = Field(False, description="Use control variate (BS benchmark)")


class MCConfig(BaseModel):
    """Monte Carlo simulation configuration."""

    paths: int = Field(
        100000,
        ge=2,
        le=1_000_000,
        description="Number of Monte Carlo paths"
    )
    steps: int = Field(
        252,
        gt=0,
        le=1000,
        description="Number of time steps"
    )
    variance_reduction: VarianceReductionSettings = Field(
        default_factory=VarianceReductionSettings,
        description="Variance reduction settings"
    )
    seed: Optional[int] = Field(None, ge=0, description="Random seed for reproducibility")

    @model_validator(mode="after")
    def validate_paths_times_steps(self):
        """Validate total computation doesn't exceed limit."""
        max_product = 100_000_000
        if self.paths * self.steps > max_product:
            raise ValueError(
                f"paths * steps ({self.paths * self.steps}) exceeds maximum ({max_product})"
            )
        return self


class PricingRequest(BaseModel):
    """Complete pricing request."""

    product: ProductConfig
    market: MarketConfig
    vol: VolConfig = Field(default_factory=VolConfig)
    mc: MCConfig = Field(default_factory=MCConfig)

    model_config = {"extra": "forbid"}


class GreeksResponse(BaseModel):
    """Greeks in pricing response."""

    delta: Optional[float] = Field(None, description="Delta")
    gamma: Optional[float] = Field(None, description="Gamma")
    vega: Optional[float] = Field(None, description="Vega")


class PricingResponse(BaseModel):
    """Pricing response."""

    price: float = Field(..., description="Option price")
    stderr: float = Field(..., description="Standard error of estimate")
    ci95: tuple[float, float] = Field(..., description="95% confidence interval")
    greeks: Optional[GreeksResponse] = Field(None, description="Greeks")
    runtime_ms: float = Field(..., description="Computation time in milliseconds")
    n_paths: int = Field(..., description="Number of paths used")
