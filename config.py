"""
Centralised application configuration.

Uses pydantic-settings to read from environment variables (or a .env file).
All knobs that influence runtime behaviour are exposed here so the rest of
the codebase imports from a single source of truth.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings loaded from env / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- Anthropic ---------------------------------------------------------
    ANTHROPIC_API_KEY: Optional[str] = Field(
        default=None,
        description="API key for Anthropic SDK; required at runtime.",
    )
    MODEL: str = Field(
        default="claude-sonnet-4-6",
        description="Claude model identifier used by every agent.",
    )

    # ---- Persistence -------------------------------------------------------
    DATABASE_URL: str = Field(
        default="sqlite:///./planner.db",
        description="SQLAlchemy-style URL for the persistence layer.",
    )

    # ---- Logging -----------------------------------------------------------
    LOG_LEVEL: str = Field(default="INFO", description="Root log level.")

    # ---- Execution tuning --------------------------------------------------
    MAX_PARALLEL_STEPS: int = Field(
        default=4,
        ge=1,
        description="Upper bound on concurrent executor steps within a DAG group.",
    )
    MAX_RETRIES: int = Field(
        default=3,
        ge=0,
        description="Default number of retries for transient Anthropic errors.",
    )
    RETRY_BASE_DELAY: float = Field(
        default=1.0,
        gt=0,
        description="Base delay (seconds) for exponential backoff on retries.",
    )

    # ---- Cost guardrails ---------------------------------------------------
    COST_BUDGET_USD: float = Field(
        default=5.0,
        gt=0,
        description="Hard cost ceiling per run; orchestrator aborts if exceeded.",
    )

    # ---- Sandbox -----------------------------------------------------------
    WORKSPACE_DIR: str = Field(
        default="./workspace",
        description="Sandbox directory for tool file operations.",
    )

    # ---- Server ------------------------------------------------------------
    HOST: str = Field(default="0.0.0.0")
    PORT: int = Field(default=8000)

    # ---- Rate limiting -----------------------------------------------------
    RATE_LIMIT_PER_MINUTE: int = Field(default=60)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton accessor for Settings (cached for the process lifetime)."""
    return Settings()


# Convenience singleton — most modules import this directly.
settings = get_settings()
