"""FastAPI database session dependency injection."""

from collections.abc import Iterator

from fastapi import Depends
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.db.session import DatabaseManager, get_database_manager


def get_db_manager(settings: Settings = Depends(get_settings)) -> DatabaseManager:
    """Return the configured shared DatabaseManager."""
    return get_database_manager(settings)


def get_db(manager: DatabaseManager = Depends(get_db_manager)) -> Iterator[Session]:
    """Yield a per-request transactional SQLAlchemy Session."""
    with manager.session_scope() as session:
        yield session
