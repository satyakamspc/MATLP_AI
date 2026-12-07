"""Unit tests for Academic Glossary CRUD, conflict resolution, import/export, and isolation."""

import pytest

from backend.core.config import Settings
from backend.core.exceptions import AuthorizationError, ValidationError
from backend.schemas.glossary import (
    GlossaryConflictPolicy,
    GlossaryCreateRequest,
    GlossaryImportRequest,
    GlossaryUpdateRequest,
)
from backend.services.translation.glossary_service import GlossaryService
from backend.storage.local import LocalFilesystemStorage


def test_glossary_crud_conflict_policies_and_lookup(
    test_settings: Settings,
    tmp_storage: LocalFilesystemStorage,
) -> None:
    svc = GlossaryService(storage=tmp_storage, settings=test_settings)

    general = svc.create_entry(
        GlossaryCreateRequest(
            term="field",
            source_language="en",
            target_language="hi",
            translated_term="क्षेत्र",
            subject="general",
            definition="General area or domain",
        ),
        owner_id="alice",
    )
    physics = svc.create_entry(
        GlossaryCreateRequest(
            term="field",
            source_language="en",
            target_language="hi",
            translated_term="भौतिक क्षेत्र",
            subject="physics",
            definition="Region where a physical force acts",
            alternatives=["बल क्षेत्र"],
        ),
        owner_id="alice",
    )
    assert general.glossary_entry_id != physics.glossary_entry_id

    # Duplicate under ERROR policy raises ValidationError
    with pytest.raises(ValidationError):
        svc.create_entry(
            GlossaryCreateRequest(
                term="field",
                source_language="en",
                target_language="hi",
                translated_term="duplicate",
                subject="physics",
                conflict_policy=GlossaryConflictPolicy.ERROR,
            ),
            owner_id="alice",
        )

    # Subject-aware lookup prefers physics entry over general entry
    matched, ver1 = svc.lookup_relevant_entries(
        text="An electric field exerts force on charged particles.",
        source_language="en",
        target_language="hi",
        subject="physics",
        owner_id="alice",
    )
    assert len(matched) == 1
    assert matched[0].glossary_entry_id == physics.glossary_entry_id

    # Updating entry bumps version and changes glossary_version digest
    updated = svc.update_entry(
        physics.glossary_entry_id,
        GlossaryUpdateRequest(preferred_translation="विद्युत क्षेत्र"),
        owner_id="alice",
    )
    assert updated.version == 2
    _, ver2 = svc.lookup_relevant_entries(
        text="An electric field exerts force.",
        source_language="en",
        target_language="hi",
        subject="physics",
        owner_id="alice",
    )
    assert ver2 != ver1

    # Cross-user isolation
    with pytest.raises(AuthorizationError):
        svc.get_entry(physics.glossary_entry_id, owner_id="bob")

    # Import & export
    imp = svc.import_entries(
        GlossaryImportRequest(
            conflict_policy=GlossaryConflictPolicy.SKIP,
            entries=[
                GlossaryCreateRequest(
                    term="field",
                    source_language="en",
                    target_language="hi",
                    translated_term="ignored",
                    subject="physics",
                ),
                GlossaryCreateRequest(
                    term="entropy",
                    source_language="en",
                    target_language="hi",
                    translated_term="एन्ट्रॉपी",
                    subject="physics",
                ),
            ],
        ),
        owner_id="alice",
    )
    assert imp.skipped == 1
    assert imp.created == 1
    exported = svc.export_entries(target_language="hi", owner_id="alice")
    assert exported.total == 3

    assert svc.delete_entry(general.glossary_entry_id, owner_id="alice") is True
