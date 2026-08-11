"""Runtime configuration.

Defaults are deliberately offline: the pipeline — including the verification gate — must be
runnable and provable without any API key, otherwise the gate cannot be regression-tested.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="REGINTEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://regintel:regintel@localhost:5433/regintel"
    raw_dir: Path = Path("data/raw")

    embedding_provider: str = "hashing"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    llm_provider: str = "extractive"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    min_verified_claims: int = Field(default=2, ge=1)
    span_match_threshold: float = Field(default=0.95, gt=0.0, le=1.0)

    http_timeout_seconds: float = 60.0
    max_retries: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()
