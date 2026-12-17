"""Pricing service - bridge between API and mc_core engine."""

import time

import numpy as np

from mc_core.volatility import ConstantVol, TermStructureVol
from mc_core.models import GBMModel
from mc_core.payoffs import (
    Payoff,
    EuropeanCall,
    EuropeanPut,
    AmericanOption,
    AmericanCall,
    AmericanPut,
    AsianCall,
    AsianPut,
    BarrierCall,
    BarrierPut,
    BarrierType,
    DigitalCall,
    DigitalPut,
)
from mc_core.engine import MonteCarloEngine, VarianceReductionConfig
from mc_core.greeks import GreeksEstimator

from backend.app.schemas.pricing import (
    PricingRequest,
    PricingResponse,
    GreeksResponse,
    ProductType,
    VolMode,
    BarrierDirection,
    BarrierKnockType,
)


def _get_barrier_type(
    direction: BarrierDirection, knock_type: BarrierKnockType
) -> BarrierType:
    """Convert API barrier params to mc_core BarrierType."""
    mapping = {
        (BarrierDirection.UP, BarrierKnockType.OUT): BarrierType.UP_AND_OUT,
        (BarrierDirection.UP, BarrierKnockType.IN): BarrierType.UP_AND_IN,
        (BarrierDirection.DOWN, BarrierKnockType.OUT): BarrierType.DOWN_AND_OUT,
        (BarrierDirection.DOWN, BarrierKnockType.IN): BarrierType.DOWN_AND_IN,
    }
    return mapping[(direction, knock_type)]


def _create_payoff(request: PricingRequest) -> Payoff | AmericanOption:
    """Create appropriate payoff object from request."""
    product = request.product
    K = product.K

    if product.type == ProductType.EUROPEAN_CALL:
        return EuropeanCall(K=K)
    elif product.type == ProductType.EUROPEAN_PUT:
        return EuropeanPut(K=K)
    elif product.type == ProductType.AMERICAN_CALL:
        return AmericanCall(K=K)
    elif product.type == ProductType.AMERICAN_PUT:
        return AmericanPut(K=K)
    elif product.type == ProductType.ASIAN_CALL:
        return AsianCall(K=K)
    elif product.type == ProductType.ASIAN_PUT:
        return AsianPut(K=K)
    elif product.type == ProductType.BARRIER_CALL:
        barrier_type = _get_barrier_type(
            product.barrier_direction, product.barrier_knock_type
        )
        return BarrierCall(K=K, barrier=product.barrier, barrier_type=barrier_type)
    elif product.type == ProductType.BARRIER_PUT:
        barrier_type = _get_barrier_type(
            product.barrier_direction, product.barrier_knock_type
        )
        return BarrierPut(K=K, barrier=product.barrier, barrier_type=barrier_type)
    elif product.type == ProductType.DIGITAL_CALL:
        payout = product.digital_payout or 1.0
        return DigitalCall(K=K, payout=payout)
    elif product.type == ProductType.DIGITAL_PUT:
        payout = product.digital_payout or 1.0
        return DigitalPut(K=K, payout=payout)
    else:
        raise ValueError(f"Unsupported product type: {product.type}")


def _create_vol_model(request: PricingRequest):
    """Create volatility model from request."""
    vol_config = request.vol

    if vol_config.mode == VolMode.CONSTANT:
        sigma = vol_config.params.get("sigma", 0.2)
        return ConstantVol(sigma=sigma)
    elif vol_config.mode == VolMode.TERM_STRUCTURE:
        times = np.array(vol_config.params.get("times", [0.0, 1.0]))
        sigmas = np.array(vol_config.params.get("sigmas", [0.2, 0.2]))
        return TermStructureVol(times=times, sigmas=sigmas)
    else:
        raise ValueError(f"Unsupported volatility mode: {vol_config.mode}")


def price_option(request: PricingRequest, compute_greeks: bool = True) -> PricingResponse:
    """
    Price an option using Monte Carlo simulation.

    Parameters
    ----------
    request : PricingRequest
        Complete pricing request
    compute_greeks : bool
        Whether to compute Greeks (default True)

    Returns
    -------
    PricingResponse
        Pricing result with price, CI, and optionally Greeks
    """
    start = time.perf_counter()
    vol_model = _create_vol_model(request)

    model = GBMModel(
        S0=request.product.S0,
        r=request.market.r,
        q=request.market.q,
        vol_model=vol_model,
    )

    payoff = _create_payoff(request)

    is_european = isinstance(payoff, (EuropeanCall, EuropeanPut))
    reuse_base_payoffs = compute_greeks and not is_european
    seed = request.mc.seed
    if reuse_base_payoffs and seed is None:
        seed = np.random.SeedSequence().entropy
    engine = MonteCarloEngine(model, seed=seed)

    vr_config = VarianceReductionConfig(
        antithetic=request.mc.variance_reduction.antithetic,
        control_variate=request.mc.variance_reduction.control_variate,
    )

    n_steps = request.mc.steps
    if request.product.type in [
        ProductType.EUROPEAN_CALL,
        ProductType.EUROPEAN_PUT,
        ProductType.DIGITAL_CALL,
        ProductType.DIGITAL_PUT,
    ]:
        n_steps = 1

    result = engine.price(
        payoff=payoff,
        T=request.product.T,
        n_paths=request.mc.paths,
        n_steps=n_steps,
        variance_reduction=vr_config,
        return_payoffs=reuse_base_payoffs,
    )

    greeks_response = None
    if compute_greeks:
        greeks_estimator = GreeksEstimator(model, seed=seed)
        greeks_result = greeks_estimator.compute_all(
            payoff=payoff,
            T=request.product.T,
            n_paths=request.mc.paths,
            n_steps=n_steps,
            variance_reduction=vr_config,
            base_payoffs=result.raw_payoffs,
        )
        greeks_response = GreeksResponse(
            delta=greeks_result.delta,
            gamma=greeks_result.gamma,
            vega=greeks_result.vega,
        )

    return PricingResponse(
        price=result.price,
        stderr=result.stderr,
        ci95=result.ci95,
        greeks=greeks_response,
        runtime_ms=(time.perf_counter() - start) * 1000,
        n_paths=result.n_paths,
    )
