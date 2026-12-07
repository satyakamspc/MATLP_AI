"""Alembic migration environment resolving DATABASE_URL from centralized Settings."""

import configparser
from logging.config import fileConfig
from pathlib import Path
import sys

from alembic import context
from sqlalchemy import engine_from_config, pool

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import backend.models  # noqa: F401 -- registers all ORM tables onto Base.metadata
from backend.core.config import clear_settings_cache, get_settings
from backend.db.base import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _resolve_url() -> str:
    attr_url = config.attributes.get("database_url")
    if isinstance(attr_url, str) and attr_url.strip():
        return attr_url.strip()

    explicit = (config.get_main_option("sqlalchemy.url") or "").strip()
    raw_ini_url = ""
    if config.config_file_name:
        parser = configparser.ConfigParser()
        parser.read(config.config_file_name)
        raw_ini_url = (parser.get(config.config_ini_section, "sqlalchemy.url", fallback="") or "").strip()

    # Ignore any empty, placeholder, or stale sqlalchemy.url stored in alembic.ini.
    if explicit and explicit != raw_ini_url:
        return explicit

    clear_settings_cache()
    return get_settings().require_database_url()


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode using centralized DATABASE_URL."""
    url = _resolve_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        compare_type=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode using centralized DATABASE_URL."""
    url = _resolve_url()
    section = dict(config.get_section(config.config_ini_section) or {})
    section["sqlalchemy.url"] = url

    connectable = engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            render_as_batch=url.startswith("sqlite"),
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
