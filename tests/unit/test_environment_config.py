"""Unit & integration tests for centralized environment configuration and secrets hygiene."""

from pathlib import Path
import logging

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
import pytest
from sqlalchemy import inspect

from backend.core.config import (
    Settings,
    clear_settings_cache,
    get_settings,
    sanitize_database_url,
)
from backend.core.exceptions import DatabaseUnavailableError, ExternalModelConfigurationError
from backend.core.logging import StructuredFormatter, redact_secrets
from backend.db.session import clear_database_managers, get_database_manager
from backend.integrations.watsonx.config import WatsonxConfig
from backend.main import create_app
from backend.services.auth.security import JwtManager


_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_settings_load_from_dotenv_and_aliases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "APP_ENV",
        "DATABASE_URL",
        "MATLP_DATABASE_URL",
        "STORAGE_ROOT",
        "DOCUMENT_STORAGE_PATH",
        "CHROMA_PERSIST_DIR",
        "CHROMA_PERSIST_DIRECTORY",
        "JWT_SECRET_KEY",
        "JWT_ACCESS_TOKEN_EXPIRE_MINUTES",
        "ACCESS_TOKEN_EXPIRE_MINUTES",
        "IBM_CLOUD_API_KEY",
        "WATSONX_API_KEY",
        "WATSONX_PROJECT_ID",
        "WATSONX_URL",
        "WATSONX_MODEL_ID",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "APP_NAME=MATLP_LOCAL_DEV",
                "APP_ENV=development",
                "DATABASE_URL=postgresql+psycopg://dev_user:SuperSecretDbPass!@localhost:5432/matlp_dev",
                f"DOCUMENT_STORAGE_PATH={tmp_path / 'custom_storage'}",
                f"CHROMA_PERSIST_DIRECTORY={tmp_path / 'custom_chroma'}",
                "ACCESS_TOKEN_EXPIRE_MINUTES=30",
                "JWT_SECRET_KEY=local-dotenv-jwt-secret-key-at-least-32-chars",
                "WATSONX_API_KEY=dotenv-ibm-secret-value",
                "WATSONX_PROJECT_ID=proj-dotenv",
                "WATSONX_URL=https://us-south.ml.cloud.ibm.com",
                "WATSONX_MODEL_ID=ibm/granite-3-8b-instruct",
            ]
        ),
        encoding="utf-8",
    )

    cfg = Settings(_env_file=env_file)
    assert cfg.app_name == "MATLP_LOCAL_DEV"
    assert cfg.require_database_url() == "postgresql+psycopg://dev_user:SuperSecretDbPass!@localhost:5432/matlp_dev"
    assert cfg.storage_root == tmp_path / "custom_storage"
    assert cfg.chroma_persist_dir == tmp_path / "custom_chroma"
    assert cfg.jwt_access_token_expire_minutes == 30
    assert cfg.jwt_secret_key is not None
    assert cfg.jwt_secret_key.get_secret_value() == "local-dotenv-jwt-secret-key-at-least-32-chars"
    assert cfg.ibm_cloud_api_key is not None
    assert cfg.ibm_cloud_api_key.get_secret_value() == "dotenv-ibm-secret-value"


def test_environment_variables_override_dotenv_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "APP_NAME=FROM_DOTENV",
                "DATABASE_URL=postgresql+psycopg://dotenv_user:dotenv_pw@localhost:5432/dotenv_db",
                "STORAGE_ROOT=./dotenv_data",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_NAME", "FROM_OS_ENV")
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///./env_override.db")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "env_override_storage"))

    cfg = Settings(_env_file=env_file)
    assert cfg.app_name == "FROM_OS_ENV"
    assert cfg.require_database_url() == "sqlite+pysqlite:///./env_override.db"
    assert cfg.storage_root == tmp_path / "env_override_storage"


def test_missing_mandatory_configuration_raises_clear_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("DATABASE_URL", "MATLP_DATABASE_URL", "JWT_SECRET_KEY", "MATLP_JWT_SECRET_KEY"):
        monkeypatch.delenv(var, raising=False)

    # Without hardcoded credentials in Settings, database_url defaults to None cleanly and errors clearly when used
    dev_cfg = Settings(_env_file=None)
    assert dev_cfg.database_url is None
    with pytest.raises(DatabaseUnavailableError, match="DATABASE_URL is not configured"):
        dev_cfg.require_database_url()
    with pytest.raises(DatabaseUnavailableError, match="DATABASE_URL is not configured"):
        get_database_manager(dev_cfg)

    # JWT fails cleanly when secret is missing
    with pytest.raises(ExternalModelConfigurationError, match="JWT_SECRET_KEY is not configured"):
        JwtManager(dev_cfg).create_access_token(user_id="usr_1", role="user")

    # Production mode enforces mandatory secrets & DB configuration immediately
    strong_secret = "prod-strong-random-jwt-secret-minimum-32-chars"
    with pytest.raises(ValueError, match="DATABASE_URL"):
        Settings(_env_file=None, app_env="production", jwt_secret_key=strong_secret, database_url=None)
    with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
        Settings(
            _env_file=None,
            app_env="production",
            database_url="postgresql+psycopg://u:pw@localhost:5432/prod_db",
            jwt_secret_key="replace-with-a-cryptographically-random-secret-min-32-chars",
        )


def test_fastapi_and_alembic_use_same_database_url_and_ignore_stale_ini(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_settings_cache()
    clear_database_managers()
    target_db = tmp_path / "unified_env.db"
    target_url = f"sqlite+pysqlite:///{target_db}"

    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", target_url)
    monkeypatch.setenv("JWT_SECRET_KEY", "unified-test-secret-key-at-least-32-characters")
    clear_settings_cache()

    try:
        resolved_settings = get_settings()
        assert resolved_settings.require_database_url() == target_url

        # FastAPI app + DatabaseManager bind to the exact same resolved database URL
        app = create_app()
        assert app is not None
        mgr = get_database_manager(resolved_settings)
        assert mgr.database_url == target_url

        # Create a copy of backend/alembic.ini containing a STALE/bogus sqlalchemy.url to prove env.py ignores it
        base_ini = (_REPO_ROOT / "backend" / "alembic.ini").read_text(encoding="utf-8")
        stale_ini = tmp_path / "stale_alembic.ini"
        cleaned_text = (
            base_ini.replace(
                "script_location = %(here)s/alembic",
                f"script_location = {_REPO_ROOT / 'backend' / 'alembic'}",
            ).replace(
                "prepend_sys_path = %(here)s/..",
                f"prepend_sys_path = {_REPO_ROOT}",
            )
            + "\nsqlalchemy.url = postgresql+psycopg://stale_user:stale_pw@127.0.0.1:59999/stale_db\n"
        )
        stale_ini.write_text(cleaned_text, encoding="utf-8")

        cfg = AlembicConfig(str(stale_ini))
        alembic_command.upgrade(cfg, "head")

        # Verify tables were actually created in `target_db` (resolved from DATABASE_URL), NOT the stale URL
        tables = set(inspect(mgr.engine).get_table_names())
        assert {"users", "documents", "translation_records", "export_jobs"}.issubset(tables)
    finally:
        clear_database_managers()
        clear_settings_cache()


def test_secrets_are_redacted_in_repr_summaries_and_logs() -> None:
    db_pw = "UltraSecretPostgresPassword99!"
    jwt_val = "SuperSecretJwtSigningTokenValue32Chars!"
    ibm_val = "SuperSecretIbmCloudApiKeyValue!"

    cfg = Settings(
        _env_file=None,
        app_env="test",
        database_url=f"postgresql+psycopg://matlp_admin:{db_pw}@db.internal:5432/matlp",
        jwt_secret_key=jwt_val,
        ibm_cloud_api_key=ibm_val,
        watsonx_project_id="proj-123",
        watsonx_url="https://us-south.ml.cloud.ibm.com",
        watsonx_model_id="ibm/granite-3-8b-instruct",
    )

    assert db_pw not in repr(cfg)
    assert jwt_val not in repr(cfg)
    assert ibm_val not in repr(cfg)

    summary_text = str(cfg.masked_summary())
    assert db_pw not in summary_text
    assert jwt_val not in summary_text
    assert ibm_val not in summary_text
    assert "matlp_admin:***@db.internal:5432/matlp" in summary_text

    wx_summary = str(WatsonxConfig.from_settings(cfg).masked_summary())
    assert ibm_val not in wx_summary

    assert sanitize_database_url(cfg.database_url) == "postgresql+psycopg://matlp_admin:***@db.internal:5432/matlp"

    # Log formatter masks DB URL credentials, Bearer tokens, and inline secrets
    formatter = StructuredFormatter()
    record = logging.LogRecord(
        name="matlp.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg=(
            f"Connection to postgresql+psycopg://u:{db_pw}@host:5432/db failed; "
            f"Authorization: Bearer {jwt_val}; IBM_CLOUD_API_KEY={ibm_val}"
        ),
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    assert db_pw not in formatted
    assert jwt_val not in formatted
    assert ibm_val not in formatted
    assert "***" in redact_secrets(f"postgresql+psycopg://u:{db_pw}@h:5432/d")


def test_frontend_and_templates_contain_no_backend_secrets_and_gitignore_protects_env() -> None:
    forbidden_backend_vars = (
        "JWT_SECRET_KEY",
        "IBM_CLOUD_API_KEY",
        "WATSONX_API_KEY",
        "WATSONX_PROJECT_ID",
        "DATABASE_URL",
        "PASSWORD_HASH_SCHEME",
    )

    frontend_env_example = (_REPO_ROOT / "frontend" / ".env.example").read_text(encoding="utf-8")
    assert "VITE_API_BASE_URL" in frontend_env_example

    for path in (_REPO_ROOT / "frontend" / "src").rglob("*"):
        if path.is_file() and path.suffix in {".ts", ".tsx"}:
            content = path.read_text(encoding="utf-8")
            for forbidden in forbidden_backend_vars:
                assert forbidden not in content, f"Forbidden backend config key '{forbidden}' referenced in {path}"

    # Verify root .env.example ships structure without real API keys or hardcoded matlp_ai default DB password
    root_env_example = (_REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "DATABASE_URL=" in root_env_example
    assert "matlp_ai:matlp_ai@" not in root_env_example
    assert "VITE_API_BASE_URL=" in root_env_example
    assert "# IBM_CLOUD_API_KEY=" in root_env_example

    # Verify backend/alembic.ini has no sqlalchemy.url credentials or placeholder driver URL
    alembic_ini = (_REPO_ROOT / "backend" / "alembic.ini").read_text(encoding="utf-8")
    assert "driver://user:pass@localhost/dbname" not in alembic_ini
    assert "postgresql://" not in alembic_ini
    assert "postgresql+psycopg://" not in alembic_ini

    # Verify .gitignore covers .env files and secrets while excluding templates
    gitignore = (_REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", ".env.*", "!.env.example", "!frontend/.env.example", "*.pem", "*.key"):
        assert pattern in gitignore


def test_isolated_test_settings_never_point_at_root_storage_or_dev_db(test_settings: Settings) -> None:
    assert test_settings.app_env == "test"
    assert str(test_settings.storage_root) != "./data"
    assert test_settings.require_database_url().startswith("sqlite+pysqlite:///")


def test_settings_env_file_resolves_to_repo_root_regardless_of_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    assert Path(Settings.model_config["env_file"]).resolve() == (_REPO_ROOT / ".env").resolve()

