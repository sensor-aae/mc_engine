"""Health check router."""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@router.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Monte Carlo Option Pricing Lab API",
        "version": "0.1.0",
        "docs": "/docs",
    }
