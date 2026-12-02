"""Centralized environment-driven configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Optional
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = Field(default="Real-Time Fraud Detection Engine")
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)

    # PostgreSQL
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432)
    postgres_db: str = Field(default="fraud_engine")
    postgres_user: str = Field(default="fraud_user")
    postgres_password: str = Field(default="change_me_in_production")
    database_url_override: Optional[str] = Field(default=None, alias="DATABASE_URL")

    # Redis
    redis_host: str = Field(default="localhost")
    redis_port: int = Field(default=6379)
    redis_db: int = Field(default=0)
    redis_password: str = Field(default="")
    redis_url_override: Optional[str] = Field(default=None, alias="REDIS_URL")
    # 25 hours TTL ensures 24h rolling windows never miss tail events due to clock skew.
    redis_tx_ttl_seconds: int = Field(default=90_000)

    # Modeling, Artifacts, and Business Rules
    model_artifact_dir: Path = Field(default=Path("artifacts/models"))
    model_version: str = Field(default="v1")
    use_onnx: bool = Field(default=True)
    impossible_travel_speed_kmh: float = Field(default=800.0)
    review_threshold_ratio: float = Field(default=0.5)
    cost_false_positive: float = Field(default=5.0)
    cost_missed_fraud: float = Field(default=250.0)
    target_recall: float = Field(default=0.85)

    # Chronological Split
    train_ratio: float = Field(default=0.70)
    val_ratio: float = Field(default=0.15)
    test_ratio: float = Field(default=0.15)

    # Optional Async LLM Polishing
    llm_polish_enabled: bool = Field(default=False)
    llm_api_key: Optional[str] = Field(default=None)
    llm_model: str = Field(default="gemini-2.5-flash")
    llm_timeout_seconds: float = Field(default=5.0)

    @property
    def database_url(self) -> str:
        """Return synchronous SQLAlchemy PostgreSQL connection string."""
        if self.database_url_override:
            return self.database_url_override
        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql+psycopg2://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def psycopg2_dsn(self) -> str:
        """Return raw psycopg2 DSN string for high-speed COPY ingestion."""
        if self.database_url_override:
            return self.database_url_override.replace("postgresql+psycopg2://", "postgresql://")
        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def redis_url(self) -> str:
        """Return Redis connection URL."""
        if self.redis_url_override:
            return self.redis_url_override
        auth = f":{quote_plus(self.redis_password)}@" if self.redis_password else ""
        return f"redis://{auth}{self.redis_host}:{self.redis_port}/{self.redis_db}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
