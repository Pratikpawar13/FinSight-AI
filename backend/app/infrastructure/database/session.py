"""SQLAlchemy engine, session factory, declarative Base, and DB health adapter."""

from collections.abc import Generator
import logging

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Shared SQLAlchemy declarative base for ORM models."""


def create_db_engine(settings: Settings) -> Engine:
    """Create a SQLAlchemy engine with pre-ping enabled and short connect timeout."""
    connect_args = {}
    if settings.database_url.startswith("postgresql"):
        connect_args["connect_timeout"] = 3
    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """Return lazily initialized singleton SQLAlchemy engine."""
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_db_engine(settings)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return lazily initialized SQLAlchemy sessionmaker."""
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=get_engine(),
        )
    return _session_factory


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped database session."""
    db = get_session_factory()()
    try:
        yield db
    finally:
        db.close()


class SqlAlchemyHealthChecker:
    """Infrastructure implementation of DatabaseHealthChecker using SQLAlchemy."""

    def __init__(self, engine: Engine, safe_target: str) -> None:
        self._engine = engine
        self._safe_target = safe_target

    def check_connection(self) -> tuple[bool, str]:
        """Execute SELECT 1 against PostgreSQL and return safe connection state."""
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True, f"Connected to {self._safe_target}"
        except SQLAlchemyError as exc:
            logger.warning(
                "Database health check failed for %s: %s",
                self._safe_target,
                type(exc).__name__,
            )
            return False, f"Unavailable ({type(exc).__name__} on {self._safe_target})"
