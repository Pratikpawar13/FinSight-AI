"""Database schema initialization helper."""

from sqlalchemy.engine import Engine

from app.infrastructure.database import models  # noqa: F401
from app.infrastructure.database.session import Base, get_engine


def init_db(engine: Engine | None = None) -> None:
    """Create all FinSight AI relational tables if they do not exist."""
    target_engine = engine or get_engine()
    Base.metadata.create_all(bind=target_engine)


if __name__ == "__main__":
    init_db()
    print("Database schema initialized successfully.")
