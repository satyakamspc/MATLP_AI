"""REST API routes for Academic Glossary CRUD and import/export."""

from fastapi import APIRouter, Depends, Query, status

from backend.api.dependencies import get_current_user_id, get_glossary_service, get_is_admin, rate_limit_ai_dep
from backend.core.security_middleware import validate_identifier
from backend.schemas.glossary import (
    GlossaryCreateRequest,
    GlossaryEntry,
    GlossaryExportResponse,
    GlossaryGenerateRequest,
    GlossaryGenerateResponse,
    GlossaryImportRequest,
    GlossaryImportResponse,
    GlossaryListResponse,
    GlossaryUpdateRequest,
)
from backend.services.translation.glossary_service import GlossaryService

router = APIRouter(prefix="/api/v1/glossary", tags=["glossary"])


@router.post(
    "/documents/{document_id}/generate",
    response_model=GlossaryGenerateResponse,
    dependencies=[Depends(rate_limit_ai_dep)],
)
def generate_document_glossary(
    document_id: str,
    request: GlossaryGenerateRequest,
    user_id: str | None = Depends(get_current_user_id),
    service: GlossaryService = Depends(get_glossary_service),
) -> GlossaryGenerateResponse:
    """Identify subject and extract translated technical glossary terms via IBM Granite -> Groq."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return service.generate_from_document(doc_id, request, owner_id=user_id)


@router.post("", response_model=GlossaryEntry, status_code=status.HTTP_201_CREATED)
def create_glossary_entry(
    request: GlossaryCreateRequest,
    user_id: str | None = Depends(get_current_user_id),
    service: GlossaryService = Depends(get_glossary_service),
) -> GlossaryEntry:
    """Create a new academic glossary entry."""
    return service.create_entry(request, owner_id=user_id)


@router.get("", response_model=GlossaryListResponse)
def list_glossary_entries(
    query: str | None = Query(default=None),
    source_language: str | None = Query(default=None),
    target_language: str | None = Query(default=None),
    subject: str | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
    service: GlossaryService = Depends(get_glossary_service),
) -> GlossaryListResponse:
    """Search and filter accessible glossary entries."""
    return service.list_entries(
        query=query,
        source_language=source_language,
        target_language=target_language,
        subject=subject,
        owner_id=user_id,
    )


@router.post("/import", response_model=GlossaryImportResponse)
def import_glossary_entries(
    request: GlossaryImportRequest,
    user_id: str | None = Depends(get_current_user_id),
    service: GlossaryService = Depends(get_glossary_service),
) -> GlossaryImportResponse:
    """Bulk import academic glossary entries."""
    return service.import_entries(request, owner_id=user_id)


@router.get("/export", response_model=GlossaryExportResponse)
def export_glossary_entries(
    source_language: str | None = Query(default=None),
    target_language: str | None = Query(default=None),
    subject: str | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
    service: GlossaryService = Depends(get_glossary_service),
) -> GlossaryExportResponse:
    """Export accessible glossary entries as structured JSON."""
    return service.export_entries(
        source_language=source_language,
        target_language=target_language,
        subject=subject,
        owner_id=user_id,
    )


@router.get("/{glossary_entry_id}", response_model=GlossaryEntry)
def get_glossary_entry(
    glossary_entry_id: str,
    user_id: str | None = Depends(get_current_user_id),
    is_admin: bool = Depends(get_is_admin),
    service: GlossaryService = Depends(get_glossary_service),
) -> GlossaryEntry:
    """Retrieve a single glossary entry."""
    entry_id = validate_identifier(glossary_entry_id, field_name="glossary_entry_id")
    return service.get_entry(entry_id, owner_id=user_id, is_admin=is_admin)


@router.patch("/{glossary_entry_id}", response_model=GlossaryEntry)
def update_glossary_entry(
    glossary_entry_id: str,
    request: GlossaryUpdateRequest,
    user_id: str | None = Depends(get_current_user_id),
    is_admin: bool = Depends(get_is_admin),
    service: GlossaryService = Depends(get_glossary_service),
) -> GlossaryEntry:
    """Update an existing glossary entry."""
    entry_id = validate_identifier(glossary_entry_id, field_name="glossary_entry_id")
    return service.update_entry(entry_id, request, owner_id=user_id, is_admin=is_admin)


@router.delete("/{glossary_entry_id}")
def delete_glossary_entry(
    glossary_entry_id: str,
    user_id: str | None = Depends(get_current_user_id),
    is_admin: bool = Depends(get_is_admin),
    service: GlossaryService = Depends(get_glossary_service),
) -> dict[str, object]:
    """Delete a glossary entry."""
    entry_id = validate_identifier(glossary_entry_id, field_name="glossary_entry_id")
    deleted = service.delete_entry(entry_id, owner_id=user_id, is_admin=is_admin)
    return {"glossary_entry_id": entry_id, "deleted": deleted}
