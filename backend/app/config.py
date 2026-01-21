"""Application configuration."""

from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    app_name: str = "Monte Carlo Option Pricing Lab"
    app_version: str = "0.1.0"
    debug: bool = False

    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_service_role_key: str = ""

    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"

    cors_origins: str = "http://localhost:3000"

    rate_limit_requests: int = 100
    rate_limit_period: int = 60

    max_mc_paths: int = 1_000_000
    max_mc_steps: int = 1000
    max_paths_times_steps: int = 100_000_000

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
