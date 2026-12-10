"""Application configuration loaded from environment variables."""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable application settings sourced from environment variables."""

    app_name: str
    app_env: str
    log_level: str
    api_v1_prefix: str
    postgres_host: str
    postgres_port: int
    postgres_db: str
    postgres_user: str
    postgres_password: str
    database_url: str
    cors_origins: tuple[str, ...]

    def safe_database_target(self) -> str:
        """Return host:port/db string without credentials for safe logging."""
        return f"{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"


def _normalize_database_url(url: str) -> str:
    """Normalize pasted cloud Postgres URLs (quotes, psql prefix, postgres://) for psycopg v3."""
    cleaned = url.strip()
    if cleaned.lower().startswith("psql "):
        cleaned = cleaned[5:].strip()
    cleaned = cleaned.strip("'\"").strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://") :]
    return cleaned


def _build_database_url(
    explicit_url: str,
    host: str,
    port: int,
    db: str,
    user: str,
    password: str,
) -> str:
    if explicit_url.strip():
        return _normalize_database_url(explicit_url)
    encoded_user = quote_plus(user)
    encoded_password = quote_plus(password)
    return f"postgresql+psycopg://{encoded_user}:{encoded_password}@{host}:{port}/{db}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache settings from the current process environment."""
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = int(os.getenv("POSTGRES_PORT", "5432"))
    db = os.getenv("POSTGRES_DB", "finsight_db")
    user = os.getenv("POSTGRES_USER", "finsight_user")
    password = os.getenv("POSTGRES_PASSWORD", "")
    explicit_url = os.getenv("DATABASE_URL", "")
    raw_origins = os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )
    origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())

    return Settings(
        app_name=os.getenv("APP_NAME", "FinSight AI"),
        app_env=os.getenv("APP_ENV", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        api_v1_prefix=os.getenv("API_V1_PREFIX", "/api/v1"),
        postgres_host=host,
        postgres_port=port,
        postgres_db=db,
        postgres_user=user,
        postgres_password=password,
        database_url=_build_database_url(
            explicit_url=explicit_url,
            host=host,
            port=port,
            db=db,
            user=user,
            password=password,
        ),
        cors_origins=origins,
    )
