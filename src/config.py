"""
SWAP Configuration Module

12-factor app style configuration using Pydantic Settings.
All configuration is loaded from environment variables.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, RedisDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Application
    app_name: str = "SWAP"
    app_version: str = "0.1.0"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = Field(default=False)

    # Database
    database_url: PostgresDsn = Field(
        default="postgresql+asyncpg://swap:swap_secret@localhost:5432/swap"
    )

    # Redis
    redis_url: RedisDsn = Field(default="redis://localhost:6379/0")

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "console"] = "json"

    # Audit
    audit_enabled: bool = True
    audit_hash_algorithm: str = "sha256"

    # ML Model
    model_cache_dir: str = "/tmp/swap/models"
    model_inference_timeout_seconds: int = 30

    # API
    api_rate_limit: int = 100  # requests per minute
    api_cors_origins: list[str] = Field(default_factory=lambda: ["*"])


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
