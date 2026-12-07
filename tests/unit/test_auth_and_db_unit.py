"""Unit tests for Phase 7: Alembic migrations, DB constraints/rollbacks, Argon2id, JWT, RBAC, and config security."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
import jwt
import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from backend.core.config import Settings
from backend.core.exceptions import (
    AuthenticationError,
    DatabaseUnavailableError,
    ExternalModelConfigurationError,
    ValidationError,
)
from backend.core.security_middleware import validate_identifier
from backend.db.bootstrap import backfill_legacy_records, create_admin
from backend.db.session import DatabaseManager, clear_database_managers
from backend.models.document import DocumentModel
from backend.services.auth.security import (
    JwtManager,
    PasswordHasher,
    validate_password_strength,
)
from backend.services.document_processing.service import DocumentProcessingService
from backend.storage.local import LocalFilesystemStorage
from tests.conftest import build_academic_pdf_bytes, run_alembic_upgrade


def test_alembic_fresh_upgrade_check_downgrade_and_constraints(tmp_path: Path) -> None:
    db_path = tmp_path / "mig_test.db"
    db_url = f"sqlite+pysqlite:///{db_path}"
    cfg = AlembicConfig(str(Path(__file__).resolve().parents[2] / "backend" / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    # Fresh upgrade
    alembic_command.upgrade(cfg, "head")
    settings = Settings(app_env="test", database_url=db_url)
    db = DatabaseManager(settings)
    try:
        tables = set(inspect(db.engine).get_table_names())
        expected = {
            "users",
            "refresh_tokens",
            "documents",
            "document_pages",
            "document_sections",
            "document_blocks",
            "document_assets",
            "processing_jobs",
            "ocr_corrections",
            "privacy_reports",
            "privacy_detections",
            "privacy_sanitizations",
            "glossary_entries",
            "translation_records",
            "rag_indexes",
            "rag_chunk_refs",
            "conversations",
            "conversation_messages",
            "quizzes",
            "quiz_attempts",
            "export_jobs",
            "audio_assets",
            "voice_transcriptions",
        }
        assert expected.issubset(tables)

        # Schema consistency check against ORM metadata (no pending drift)
        alembic_command.check(cfg)

        # Foreign-key enforcement rejects unowned/missing user FK when not synthetic
        with pytest.raises(IntegrityError):
            with db.session_scope() as session:
                session.add(
                    DocumentModel(
                        id="doc_fk_bad",
                        owner_id="usr_nonexistent",
                        filename="bad.pdf",
                        stored_file_reference="x",
                        content_type="application/pdf",
                        file_format="pdf",
                        file_size_bytes=10,
                        sha256="abc",
                        page_count=1,
                    )
                )

        # Transaction rollback on exception leaves DB clean
        try:
            with db.session_scope() as session:
                session.add(
                    DocumentModel(
                        id="doc_rollback",
                        owner_id=None,
                        filename="rb.pdf",
                        stored_file_reference="x",
                        content_type="application/pdf",
                        file_format="pdf",
                        file_size_bytes=10,
                        sha256="rb",
                        page_count=1,
                    )
                )
                raise RuntimeError("simulated crash")
        except RuntimeError:
            pass
        with db.session_scope() as session:
            assert session.get(DocumentModel, "doc_rollback") is None
    finally:
        db.dispose()

    # Downgrade -> re-upgrade consistency
    alembic_command.downgrade(cfg, "base")
    alembic_command.upgrade(cfg, "head")


def test_argon2id_password_hashing_jwt_validation_and_security_configs() -> None:
    hasher = PasswordHasher()
    h1 = hasher.hash_password("CoursePass2026!")
    h2 = hasher.hash_password("CoursePass2026!")
    assert h1.startswith("$argon2id$")
    assert h1 != h2  # Unique per-password salts
    assert hasher.verify_password("CoursePass2026!", h1) is True
    assert hasher.verify_password("WrongPass2026!", h1) is False

    for bad_pw in ("short1", "onlyletters", "12345678"):
        with pytest.raises(ValidationError):
            validate_password_strength(bad_pw)

    # Missing JWT secret fails cleanly
    no_secret_jwt = JwtManager(Settings(app_env="test", jwt_secret_key=None))
    with pytest.raises(ExternalModelConfigurationError):
        no_secret_jwt.create_access_token(user_id="usr_1", role="user")

    secret = "super-strong-local-test-secret-key-32-chars-minimum"
    cfg = Settings(app_env="test", jwt_secret_key=secret, jwt_issuer="matlp-ai", jwt_audience="matlp-ai-api")
    jwt_mgr = JwtManager(cfg)
    tok, ttl = jwt_mgr.create_access_token(user_id="usr_42", role="user")
    assert ttl == 900
    claims = jwt_mgr.decode_access_token(tok)
    assert claims.user_id == "usr_42"
    assert claims.role == "user"

    # Expired token rejected cleanly
    expired_payload = {
        "sub": "usr_42",
        "role": "user",
        "type": "access",
        "iss": "matlp-ai",
        "aud": "matlp-ai-api",
        "iat": int((datetime.now(timezone.utc) - timedelta(minutes=20)).timestamp()),
        "exp": int((datetime.now(timezone.utc) - timedelta(minutes=5)).timestamp()),
    }
    expired_tok = jwt.encode(expired_payload, secret, algorithm="HS256")
    with pytest.raises(AuthenticationError) as exc_exp:
        jwt_mgr.decode_access_token(expired_tok)
    assert exc_exp.value.code == "token_expired"

    # Tampered token rejected cleanly
    with pytest.raises(AuthenticationError):
        jwt_mgr.decode_access_token(tok + "tamper")

    # Production config invariants reject unsafe defaults
    with pytest.raises(ValueError):
        Settings(app_env="production", cors_allowed_origins=["*"], jwt_secret_key=secret)
    with pytest.raises(ValueError):
        Settings(app_env="production", allow_legacy_header_auth=True, jwt_secret_key=secret)
    with pytest.raises(ValueError):
        Settings(app_env="production", jwt_secret_key=None)

    # Path traversal identifiers rejected cleanly
    for bad_id in ("../etc/passwd", "doc/123", "doc\\123", " "):
        with pytest.raises(ValidationError):
            validate_identifier(bad_id, field_name="document_id")


def test_unreachable_database_fails_cleanly_and_legacy_quarantine_works(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_settings = Settings(
        app_env="test",
        storage_root=tmp_path,
        database_url="postgresql+psycopg://nobody:secretpw@127.0.0.1:59999/nodb",
        db_connect_timeout=1,
    )
    bad_svc = DocumentProcessingService(settings=bad_settings, storage=LocalFilesystemStorage(tmp_path))
    ok, status_msg = bad_svc.db.check_health()
    assert ok is False
    assert "secretpw" not in status_msg
    with pytest.raises(DatabaseUnavailableError) as exc_db:
        bad_svc.list_documents()
    assert "secretpw" not in exc_db.value.message

    # Explicit admin creation + legacy unowned record quarantine vs explicit owner assignment
    db_url = f"sqlite+pysqlite:///{tmp_path / 'boot.db'}"
    run_alembic_upgrade(db_url)
    boot_settings = Settings(
        app_env="test",
        storage_root=tmp_path,
        database_url=db_url,
        jwt_secret_key="test-secret-key-at-least-32-characters-long",
    )
    monkeypatch.setattr("backend.db.bootstrap.get_settings", lambda: boot_settings)
    admin = create_admin(email="Admin@University.edu", password="AdminPassword2026!", full_name="Lead Admin")
    assert admin.role == "admin"
    assert admin.email == "admin@university.edu"

    # Write a legacy normalized JSON without owner_id directly to storage
    storage = LocalFilesystemStorage(tmp_path)
    pdf_doc = DocumentProcessingService(settings=boot_settings, storage=storage).process_upload(
        filename="legacy.pdf",
        content_type="application/pdf",
        data=build_academic_pdf_bytes(),
    ).document
    # Remove from DB and store legacy JSON with owner_id=None to simulate pre-Phase-7 disk file
    DocumentProcessingService(settings=boot_settings, storage=storage).delete_document(pdf_doc.document_id)
    storage.save_json(
        f"documents/{pdf_doc.document_id}/normalized/document.json",
        pdf_doc.model_copy(update={"owner_id": None}).model_dump(mode="json"),
    )

    # Without explicit owner email, unowned records are quarantined (NOT exposed/assigned silently!)
    res_quarantine = backfill_legacy_records(assign_unowned_to_email=None)
    assert res_quarantine["documents_quarantined"] == 1
    assert res_quarantine["documents_imported"] == 0

    # With explicit target email, imports cleanly under that owner
    res_import = backfill_legacy_records(assign_unowned_to_email="admin@university.edu")
    assert res_import["documents_imported"] == 1
    clear_database_managers()
