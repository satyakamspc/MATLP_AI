"""Single SQLAlchemy 2.x Engine & session factory with pooling, timeouts, and health checks."""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import Settings
from backend.core.exceptions import DatabaseUnavailableError


class DatabaseManager:
    """Manages SQLAlchemy engine creation, connection pooling, transactions, and health verification."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.database_url = settings.require_database_url()
        self.engine = self._build_engine(settings)
        self._session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
            class_=Session,
        )

    @staticmethod
    def _build_engine(settings: Settings) -> Engine:
        url = settings.require_database_url()
        kwargs: dict[str, Any] = {
            "echo": settings.db_echo,
            "pool_pre_ping": True,
            "future": True,
        }
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False, "timeout": settings.db_connect_timeout}
        else:
            kwargs["pool_size"] = settings.db_pool_size
            kwargs["max_overflow"] = settings.db_max_overflow
            kwargs["pool_timeout"] = settings.db_pool_timeout
            kwargs["connect_args"] = {"connect_timeout": settings.db_connect_timeout}

        engine = create_engine(url, **kwargs)
        if url.startswith("sqlite"):
            @event.listens_for(engine, "connect")
            def _enable_sqlite_fks(dbapi_conn: Any, _: Any) -> None:
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA foreign_keys=ON")
                cur.close()
        return engine

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Yield a transactional SQLAlchemy Session committing on success and rolling back on error."""
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except SQLAlchemyError as exc:
            session.rollback()
            if _is_connection_error(exc):
                raise DatabaseUnavailableError(
                    "Database connection failed. Verify PostgreSQL is running and DATABASE_URL is reachable."
                ) from exc
            raise
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def create_session(self) -> Session:
        """Create a raw Session caller must close."""
        return self._session_factory()

    def check_health(self) -> tuple[bool, str]:
        """Run a lightweight connectivity check (`SELECT 1`) without exposing credentials."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True, "ok"
        except Exception as exc:
            return False, f"unavailable ({type(exc).__name__})"

    def dispose(self) -> None:
        """Dispose pooled connections cleanly on shutdown."""
        self.engine.dispose()


_MANAGERS: dict[tuple[str, int, int, float, int], DatabaseManager] = {}
_MANAGER_LOCK = Lock()


def get_database_manager(settings: Settings) -> DatabaseManager:
    """Return a cached DatabaseManager keyed by connection and pool settings (single connection system)."""
    resolved_url = settings.require_database_url()
    key = (
        resolved_url,
        settings.db_pool_size,
        settings.db_max_overflow,
        settings.db_pool_timeout,
        settings.db_connect_timeout,
    )
    with _MANAGER_LOCK:
        mgr = _MANAGERS.get(key)
        if mgr is None:
            mgr = DatabaseManager(settings)
            _MANAGERS[key] = mgr
        return mgr


def clear_database_managers() -> None:
    """Dispose and clear cached managers (for test isolation)."""
    with _MANAGER_LOCK:
        for mgr in _MANAGERS.values():
            mgr.dispose()
        _MANAGERS.clear()


def _is_connection_error(exc: SQLAlchemyError) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "operationalerror" in name or "could not connect" in msg or "connection refused" in msg
