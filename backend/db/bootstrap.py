"""Explicit local CLI tools for admin creation and safe legacy filesystem data migration.

Never automatically promotes the first public signup to admin and never assigns
unowned legacy filesystem records to arbitrary users.
"""

from __future__ import annotations

import argparse
from getpass import getpass
import sys
from uuid import uuid4

from backend.core.config import get_settings
from backend.db.session import get_database_manager
from backend.models.auth import UserModel
from backend.schemas.document import Document, ProcessingJob
from backend.schemas.glossary import GlossaryEntry
from backend.schemas.privacy import PrivacyReport, SanitizationRecord
from backend.services.auth.security import PasswordHasher, normalize_email, validate_password_strength
from backend.storage.local import LocalFilesystemStorage


def create_admin(*, email: str, password: str, full_name: str | None = None) -> UserModel:
    """Explicitly bootstrap a local administrator user inside PostgreSQL."""
    settings = get_settings()
    mgr = get_database_manager(settings)
    hasher = PasswordHasher()
    norm_email = normalize_email(email)
    validate_password_strength(password)

    with mgr.session_scope() as session:
        existing = session.query(UserModel).filter(UserModel.email == norm_email).one_or_none()
        if existing is not None:
            existing.role = "admin"
            existing.is_active = True
            existing.password_hash = hasher.hash_password(password)
            if full_name:
                existing.full_name = full_name
            session.flush()
            return existing

        user = UserModel(
            id=f"usr_{uuid4().hex[:12]}",
            email=norm_email,
            full_name=full_name,
            password_hash=hasher.hash_password(password),
            role="admin",
            is_active=True,
            is_verified=True,
        )
        session.add(user)
        session.flush()
        return user


def backfill_legacy_records(*, assign_unowned_to_email: str | None = None) -> dict[str, int]:
    """Import legacy JSON storage artifacts into PostgreSQL safely without cross-user leakage."""
    from backend.repositories.document_repo import DocumentRepository
    from backend.repositories.privacy_translation_repo import GlossaryRepository

    settings = get_settings()
    mgr = get_database_manager(settings)
    storage = LocalFilesystemStorage(settings.storage_root)
    counts = {"documents_imported": 0, "documents_quarantined": 0, "glossary_imported": 0}

    explicit_owner_id: str | None = None
    with mgr.session_scope() as session:
        if assign_unowned_to_email:
            owner = (
                session.query(UserModel)
                .filter(UserModel.email == normalize_email(assign_unowned_to_email))
                .one_or_none()
            )
            if owner is None:
                raise RuntimeError(f"Target owner email '{assign_unowned_to_email}' does not exist in users table.")
            explicit_owner_id = owner.id

        doc_repo = DocumentRepository(session)
        for key in storage.list_keys("documents"):
            if not key.endswith("/normalized/document.json"):
                continue
            doc = Document.model_validate(storage.read_json(key))
            if doc.owner_id is None and explicit_owner_id is None:
                counts["documents_quarantined"] += 1
                continue
            if doc.owner_id is None:
                doc.owner_id = explicit_owner_id
            elif session.query(UserModel).filter(UserModel.id == doc.owner_id).one_or_none() is None:
                counts["documents_quarantined"] += 1
                continue
            if doc_repo.get_document_orm(doc.document_id) is None:
                job_key = doc.storage_paths.get("job")
                job = (
                    ProcessingJob.model_validate(storage.read_json(job_key))
                    if job_key and storage.exists(job_key)
                    else None
                )
                doc_repo.save_document_graph(doc, job=job)
                counts["documents_imported"] += 1

        if storage.exists("glossary/entries.json"):
            glossary_repo = GlossaryRepository(session)
            raw = storage.read_json("glossary/entries.json")
            for item in raw.get("entries", []):
                entry = GlossaryEntry.model_validate(item)
                if entry.owner_id is not None:
                    if session.query(UserModel).filter(UserModel.id == entry.owner_id).one_or_none() is None:
                        continue
                if glossary_repo.get_raw(entry.glossary_entry_id) is None:
                    glossary_repo.upsert(entry)
                    counts["glossary_imported"] += 1

    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MATLP_AI local DB & admin bootstrap tool")
    sub = parser.add_subparsers(dest="command", required=True)

    admin_p = sub.add_parser("create-admin", help="Create or promote an explicit local administrator")
    admin_p.add_argument("--email", required=True)
    admin_p.add_argument("--full-name", default=None)
    admin_p.add_argument("--password", default=None)

    mig_p = sub.add_parser("backfill-legacy", help="Import legacy JSON files safely into PostgreSQL")
    mig_p.add_argument("--assign-unowned-to-email", default=None)

    args = parser.parse_args(argv)
    if args.command == "create-admin":
        pw = args.password or getpass("Admin password: ")
        user = create_admin(email=args.email, password=pw, full_name=args.full_name)
        print(f"Admin ready: id={user.id} email={user.email}")
        return 0
    if args.command == "backfill-legacy":
        res = backfill_legacy_records(assign_unowned_to_email=args.assign_unowned_to_email)
        print(f"Legacy migration summary: {res}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
