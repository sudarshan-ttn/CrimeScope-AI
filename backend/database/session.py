"""SQLAlchemy database setup."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import get_config
from backend.utils.helpers import ensure_dir
from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Declarative base for ORM models."""


_engine = None
_SessionLocal = None


def get_engine():
    """Create or return the shared SQLAlchemy engine."""
    global _engine, _SessionLocal
    if _engine is None:
        cfg = get_config()
        db_url = cfg.database.url
        if db_url.startswith("sqlite:///"):
            db_file = db_url.replace("sqlite:///", "", 1)
            ensure_dir(db_file.rsplit("/", 1)[0] if "/" in db_file else ".")
        _engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False}
            if db_url.startswith("sqlite")
            else {},
            echo=False,
        )
        _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_engine)
        logger.info("Database engine initialised: %s", db_url)
    return _engine


def get_session_factory() -> sessionmaker:
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal


def init_db() -> None:
    """Create all tables."""
    from backend.database import models  # noqa: F401

    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created.")


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Provide a transactional scope around a series of operations."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a DB session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()
