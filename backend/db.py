"""MySQL connection (SQLAlchemy + PyMySQL).

The database is optional: when neither DATABASE_URL nor MYSQL_HOST is set, `engine`
is None and the rest of the app keeps working on its JSON/joblib files.
"""
import logging
from collections.abc import Iterator
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import URL, create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config import (
    DATABASE_URL,
    MYSQL_DATABASE,
    MYSQL_HOST,
    MYSQL_PASSWORD,
    MYSQL_PORT,
    MYSQL_USER,
)

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Base class for ORM models."""


def _database_url() -> URL | str | None:
    if DATABASE_URL:
        return DATABASE_URL
    if not MYSQL_HOST:
        return None
    # URL.create escapes special characters in the password.
    return URL.create(
        "mysql+pymysql",
        username=MYSQL_USER,
        password=MYSQL_PASSWORD,
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        database=MYSQL_DATABASE,
        query={"charset": "utf8mb4"},
    )


def _create_engine() -> Engine | None:
    url = _database_url()
    if url is None:
        return None
    return create_engine(
        url,
        pool_pre_ping=True,   # drop connections MySQL closed while idle
        pool_recycle=3600,    # stay below MySQL's wait_timeout
    )


engine = _create_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def database_enabled() -> bool:
    return engine is not None


def check_connection() -> str:
    """'disabled', 'ok' or 'error: <reason>'."""
    if engine is None:
        return "disabled"
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return "ok"
    except Exception as e:
        return f"error: {e.__class__.__name__}"


def get_db() -> Iterator[Session]:
    """FastAPI dependency: `db: Session = Depends(get_db)`."""
    if engine is None:
        raise HTTPException(status_code=503, detail="Database not configured")
    with SessionLocal() as session:
        yield session


def run_migrations():
    """alembic upgrade head (called at startup and by the CLI)."""
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(Path(__file__).resolve().parent / "alembic.ini"))
    command.upgrade(cfg, "head")
