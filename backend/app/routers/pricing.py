"""Pricing API router."""

from fastapi import APIRouter, HTTPException

from backend.app.schemas.pricing import PricingRequest, PricingResponse
from backend.app.services.pricing import price_option

router = APIRouter(prefix="/v1", tags=["pricing"])


@router.post("/price", response_model=PricingResponse)
async def price_option_endpoint(request: PricingRequest) -> PricingResponse:
    """
    Price an option using Monte Carlo simulation.

    This endpoint accepts a pricing request with product specifications,
    market parameters, volatility settings, and Monte Carlo configuration.

    Returns the option price, standard error, 95% confidence interval,
    and estimates of delta, gamma, and vega. Vega is per unit of volatility,
    or per unit of a parallel shift for a volatility term structure.

    American options use Longstaff–Schwartz with exercise on the simulation
    grid. Use at least two paths and two steps. Antithetic sampling is
    supported. The control variate uses the matching European payoff and
    can be combined with antithetic sampling. For American options the
    confidence interval measures sampling error conditional on the fitted
    exercise policy and any fitted control coefficient.

    **Example Request:**
    ```json
    {
      "product": {
        "type": "EUROPEAN_CALL",
        "S0": 100,
        "K": 110,
        "T": 1.0
      },
      "market": {
        "r": 0.03,
        "q": 0.00
      },
      "vol": {
        "mode": "constant",
        "params": { "sigma": 0.2 }
      },
      "mc": {
        "paths": 200000,
        "steps": 252,
        "variance_reduction": {
          "antithetic": true,
          "control_variate": false
        }
      }
    }
    ```
    """
    try:
        result = price_option(request)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pricing error: {str(e)}")


@router.get("/product-types")
async def get_product_types():
    """Get list of supported product types."""
    return {
        "product_types": [
            {"value": "EUROPEAN_CALL", "label": "European Call"},
            {"value": "EUROPEAN_PUT", "label": "European Put"},
            {"value": "AMERICAN_CALL", "label": "American Call"},
            {"value": "AMERICAN_PUT", "label": "American Put"},
            {"value": "ASIAN_CALL", "label": "Asian Call (Arithmetic)"},
            {"value": "ASIAN_PUT", "label": "Asian Put (Arithmetic)"},
            {"value": "BARRIER_CALL", "label": "Barrier Call"},
            {"value": "BARRIER_PUT", "label": "Barrier Put"},
            {"value": "DIGITAL_CALL", "label": "Digital Call (Cash-or-Nothing)"},
            {"value": "DIGITAL_PUT", "label": "Digital Put (Cash-or-Nothing)"},
        ]
    }
