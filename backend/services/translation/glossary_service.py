"""Academic Glossary management with conflict resolution, lookup, and version tracking."""

import hashlib
import json
import re
from typing import TYPE_CHECKING
from uuid import uuid4

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AuthorizationError, ExternalModelInferenceError, ResourceNotFoundError, ValidationError
from backend.core.interfaces import TranslationModelProtocol
from backend.db.session import DatabaseManager, get_database_manager
from backend.integrations.groq import GroqChatClient
from backend.repositories.helpers import ensure_legacy_owner_if_allowed
from backend.repositories.privacy_translation_repo import GlossaryRepository
from backend.schemas.document import utc_now
from backend.schemas.glossary import (
    GlossaryConflictPolicy,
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
from backend.services.ai import (
    AIProviderHealthManager,
    AIRequestOrchestrator,
    GroqLLMProvider,
    IBMGraniteLLMProvider,
)
from backend.services.auth.authorization import assert_resource_access
from backend.storage.base import StorageBackend

if TYPE_CHECKING:
    from backend.services.document_processing.service import DocumentProcessingService


class GlossaryService:
    """Manages subject-aware academic terminology persisted in PostgreSQL with user isolation."""

    def __init__(
        self,
        *,
        storage: StorageBackend,
        settings: Settings | None = None,
        db: DatabaseManager | None = None,
        document_service: "DocumentProcessingService | None" = None,
        model_client: TranslationModelProtocol | None = None,
        groq_chat_client: GroqChatClient | None = None,
        health_manager: AIProviderHealthManager | None = None,
    ) -> None:
        self.storage = storage
        self.settings = settings or get_settings()
        self.db = db or get_database_manager(self.settings)
        self.document_service = document_service
        self.model_client = model_client
        self.groq_chat_client = groq_chat_client
        self.health_manager = health_manager
        self.ai_orchestrator = (
            AIRequestOrchestrator(
                granite_provider=IBMGraniteLLMProvider(model_client=model_client),
                groq_provider=GroqLLMProvider(client=groq_chat_client or GroqChatClient(self.settings)),
                health_manager=health_manager,
            )
            if model_client is not None
            else None
        )

    def create_entry(
        self,
        request: GlossaryCreateRequest,
        *,
        owner_id: str | None = None,
    ) -> GlossaryEntry:
        """Create a glossary entry, enforcing conflict policy on normalized (term, languages, subject)."""
        entries = self._load_all()
        preferred = (request.preferred_translation or request.translated_term).strip()
        subject = request.subject.strip().lower() or "general"
        src_lang = request.source_language.strip().lower()
        tgt_lang = request.target_language.strip().lower()
        term = request.term.strip()

        existing = self._find_conflict(
            entries,
            owner_id=owner_id,
            term=term,
            source_language=src_lang,
            target_language=tgt_lang,
            subject=subject,
        )
        if existing is not None:
            if request.conflict_policy == GlossaryConflictPolicy.ERROR:
                raise ValidationError(
                    f"Glossary entry for '{term}' ({src_lang}->{tgt_lang}, subject='{subject}') already exists.",
                    code="glossary_conflict",
                    details={"existing_id": existing.glossary_entry_id},
                )
            if request.conflict_policy == GlossaryConflictPolicy.SKIP:
                return existing
            # OVERWRITE
            existing.translated_term = request.translated_term.strip()
            existing.preferred_translation = preferred
            existing.definition = request.definition
            existing.example = request.example
            existing.alternatives = list(dict.fromkeys(a.strip() for a in request.alternatives if a.strip()))
            existing.version += 1
            existing.updated_at = utc_now()
            self._save_all(entries)
            return existing

        entry = GlossaryEntry(
            glossary_entry_id=f"glo_{uuid4().hex[:12]}",
            owner_id=owner_id,
            term=term,
            source_language=src_lang,
            target_language=tgt_lang,
            translated_term=request.translated_term.strip(),
            subject=subject,
            definition=request.definition,
            example=request.example,
            preferred_translation=preferred,
            alternatives=list(dict.fromkeys(a.strip() for a in request.alternatives if a.strip())),
        )
        entries.append(entry)
        self._save_all(entries)
        return entry

    def get_entry(
        self,
        glossary_entry_id: str,
        *,
        owner_id: str | None = None,
        is_admin: bool = False,
    ) -> GlossaryEntry:
        """Retrieve a single glossary entry with user authorization check."""
        entries = self._load_all()
        for entry in entries:
            if entry.glossary_entry_id == glossary_entry_id:
                assert_resource_access(
                    resource_owner_id=entry.owner_id,
                    current_user_id=owner_id,
                    resource_name="Glossary entry",
                    is_admin=is_admin,
                    hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
                )
                return entry
        raise ResourceNotFoundError(
            f"Glossary entry '{glossary_entry_id}' not found",
            details={"glossary_entry_id": glossary_entry_id},
        )

    def update_entry(
        self,
        glossary_entry_id: str,
        request: GlossaryUpdateRequest,
        *,
        owner_id: str | None = None,
        is_admin: bool = False,
    ) -> GlossaryEntry:
        """Update an existing glossary entry and bump its version."""
        with self.db.session_scope() as session:
            repo = GlossaryRepository(session)
            entry = repo.get_raw(glossary_entry_id)
            if entry is None:
                raise ResourceNotFoundError(
                    f"Glossary entry '{glossary_entry_id}' not found",
                    details={"glossary_entry_id": glossary_entry_id},
                )
            if entry.owner_id is None and owner_id is not None and not is_admin and self.settings.require_authentication:
                raise AuthorizationError("Only administrators can modify shared global glossary entries.")
            assert_resource_access(
                resource_owner_id=entry.owner_id,
                current_user_id=owner_id,
                resource_name="Glossary entry",
                is_admin=is_admin,
                hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
            )
            if request.translated_term is not None:
                entry.translated_term = request.translated_term.strip()
            if request.preferred_translation is not None:
                entry.preferred_translation = request.preferred_translation.strip()
            elif request.translated_term is not None:
                entry.preferred_translation = entry.translated_term
            if request.subject is not None:
                entry.subject = request.subject.strip().lower() or "general"
            if request.definition is not None:
                entry.definition = request.definition
            if request.example is not None:
                entry.example = request.example
            if request.alternatives is not None:
                entry.alternatives = list(
                    dict.fromkeys(a.strip() for a in request.alternatives if a.strip())
                )
            entry.version += 1
            entry.updated_at = utc_now()
            return repo.upsert(entry)

    def delete_entry(
        self,
        glossary_entry_id: str,
        *,
        owner_id: str | None = None,
        is_admin: bool = False,
    ) -> bool:
        """Delete a glossary entry owned by the current user (or global if admin)."""
        with self.db.session_scope() as session:
            repo = GlossaryRepository(session)
            entry = repo.get_raw(glossary_entry_id)
            if entry is None:
                raise ResourceNotFoundError(
                    f"Glossary entry '{glossary_entry_id}' not found",
                    details={"glossary_entry_id": glossary_entry_id},
                )
            if entry.owner_id is None and owner_id is not None and not is_admin and self.settings.require_authentication:
                raise AuthorizationError("Only administrators can delete shared global glossary entries.")
            assert_resource_access(
                resource_owner_id=entry.owner_id,
                current_user_id=owner_id,
                resource_name="Glossary entry",
                is_admin=is_admin,
                hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
            )
            return repo.delete(glossary_entry_id)

    def list_entries(
        self,
        *,
        query: str | None = None,
        source_language: str | None = None,
        target_language: str | None = None,
        subject: str | None = None,
        owner_id: str | None = None,
    ) -> GlossaryListResponse:
        """Search and filter accessible glossary entries (user's own + shared global entries)."""
        visible = self._visible_entries(self._load_all(), owner_id=owner_id)
        if source_language:
            src_l = source_language.strip().lower()
            visible = [e for e in visible if e.source_language == src_l]
        if target_language:
            tgt_l = target_language.strip().lower()
            visible = [e for e in visible if e.target_language == tgt_l]
        if subject:
            subj_l = subject.strip().lower()
            visible = [e for e in visible if e.subject == subj_l]
        if query:
            q = query.strip().lower()
            visible = [
                e
                for e in visible
                if q in e.term.lower()
                or q in e.translated_term.lower()
                or q in e.preferred_translation.lower()
                or (e.definition and q in e.definition.lower())
            ]

        visible.sort(key=lambda e: (e.subject, e.term.lower()))
        return GlossaryListResponse(
            entries=visible,
            total=len(visible),
            glossary_version=self.compute_version(visible),
        )

    def import_entries(
        self,
        request: GlossaryImportRequest,
        *,
        owner_id: str | None = None,
    ) -> GlossaryImportResponse:
        """Bulk import entries applying the requested conflict policy."""
        created = 0
        updated = 0
        skipped = 0
        result_entries: list[GlossaryEntry] = []

        for item in request.entries:
            item_copy = item.model_copy(update={"conflict_policy": request.conflict_policy})
            entries_before = self._load_all()
            existing = self._find_conflict(
                entries_before,
                owner_id=owner_id,
                term=item_copy.term.strip(),
                source_language=item_copy.source_language.strip().lower(),
                target_language=item_copy.target_language.strip().lower(),
                subject=item_copy.subject.strip().lower() or "general",
            )
            entry = self.create_entry(item_copy, owner_id=owner_id)
            if existing is None:
                created += 1
            elif request.conflict_policy == GlossaryConflictPolicy.SKIP:
                skipped += 1
            else:
                updated += 1
            result_entries.append(entry)

        all_visible = self._visible_entries(self._load_all(), owner_id=owner_id)
        return GlossaryImportResponse(
            created=created,
            updated=updated,
            skipped=skipped,
            glossary_version=self.compute_version(all_visible),
            entries=result_entries,
        )

    def export_entries(
        self,
        *,
        source_language: str | None = None,
        target_language: str | None = None,
        subject: str | None = None,
        owner_id: str | None = None,
    ) -> GlossaryExportResponse:
        """Export accessible glossary entries as structured JSON."""
        listed = self.list_entries(
            source_language=source_language,
            target_language=target_language,
            subject=subject,
            owner_id=owner_id,
        )
        return GlossaryExportResponse(
            glossary_version=listed.glossary_version,
            total=listed.total,
            entries=listed.entries,
        )

    def lookup_relevant_entries(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
        subject: str = "general",
        owner_id: str | None = None,
        preloaded_entries: list[GlossaryEntry] | None = None,
    ) -> tuple[list[GlossaryEntry], str]:
        """Return matching glossary entries (exact subject preferred over general) and version digest."""
        visible = (
            self._visible_entries(preloaded_entries, owner_id=owner_id)
            if preloaded_entries is not None
            else self._visible_entries(self._load_all(), owner_id=owner_id)
        )
        src_l = source_language.strip().lower()
        tgt_l = target_language.strip().lower()
        subj_l = subject.strip().lower() or "general"

        lang_filtered = [
            e
            for e in visible
            if e.target_language == tgt_l and (src_l == "auto" or e.source_language == src_l)
        ]
        version_digest = self.compute_version(lang_filtered)

        if not text or not lang_filtered:
            return [], version_digest

        # Resolve term conflicts across subjects: exact subject + user-owned wins over general/global
        best_by_term: dict[str, GlossaryEntry] = {}
        for entry in lang_filtered:
            if entry.subject not in {subj_l, "general"}:
                continue
            term_key = entry.term.lower()
            if not re.search(rf"(?<!\w){re.escape(entry.term)}(?!\w)", text, flags=re.IGNORECASE):
                continue

            current = best_by_term.get(term_key)
            if current is None:
                best_by_term[term_key] = entry
                continue
            curr_rank = (1 if current.subject == subj_l else 0, 1 if current.owner_id == owner_id and owner_id else 0)
            cand_rank = (1 if entry.subject == subj_l else 0, 1 if entry.owner_id == owner_id and owner_id else 0)
            if cand_rank > curr_rank:
                best_by_term[term_key] = entry

        matched = sorted(best_by_term.values(), key=lambda e: (-len(e.term), e.term.lower()))
        return matched, version_digest

    @staticmethod
    def compute_version(entries: list[GlossaryEntry]) -> str:
        """Compute a deterministic hash representing the current glossary entries and versions."""
        if not entries:
            return "v0_empty"
        parts = sorted(f"{e.glossary_entry_id}:{e.version}" for e in entries)
        digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]
        return f"v_{len(entries)}_{digest}"

    @staticmethod
    def _visible_entries(entries: list[GlossaryEntry], *, owner_id: str | None) -> list[GlossaryEntry]:
        return [e for e in entries if e.owner_id is None or e.owner_id == owner_id]

    @staticmethod
    def _find_conflict(
        entries: list[GlossaryEntry],
        *,
        owner_id: str | None,
        term: str,
        source_language: str,
        target_language: str,
        subject: str,
    ) -> GlossaryEntry | None:
        term_l = term.lower()
        for entry in entries:
            if (
                entry.owner_id == owner_id
                and entry.term.lower() == term_l
                and entry.source_language == source_language
                and entry.target_language == target_language
                and entry.subject == subject
            ):
                return entry
        return None

    def _load_all(self) -> list[GlossaryEntry]:
        with self.db.session_scope() as session:
            return GlossaryRepository(session).list_all_raw()

    def _save_all(self, entries: list[GlossaryEntry]) -> None:
        with self.db.session_scope() as session:
            repo = GlossaryRepository(session)
            for entry in entries:
                ensure_legacy_owner_if_allowed(session, self.settings, entry.owner_id)
                repo.upsert(entry)

    def generate_from_document(
        self,
        document_id: str,
        request: GlossaryGenerateRequest,
        *,
        owner_id: str | None = None,
    ) -> GlossaryGenerateResponse:
        """Extract technical terms, identify academic subject, and translate terms via IBM Granite -> Groq."""
        if self.document_service is None or self.ai_orchestrator is None:
            raise ValidationError(
                "AI glossary generation is not wired in the current service instance.",
                code="glossary_ai_unconfigured",
            )
        doc = self.document_service.get_document(document_id)
        assert_resource_access(
            resource_owner_id=doc.owner_id,
            current_user_id=owner_id,
            resource_name="Document",
            hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
        )
        excerpts = [
            b.content.strip()
            for p in doc.pages[:5]
            for b in p.blocks
            if (b.content or "").strip()
        ]
        if not excerpts:
            raise ValidationError(
                "Document contains no text blocks for terminology extraction.",
                code="insufficient_document_evidence",
            )
        excerpt_text = "\n\n".join(excerpts)[:6000]
        src_lang = request.source_language.strip().lower()
        tgt_lang = request.target_language.strip().lower()
        prompt = (
            f"Analyze this academic material ('{doc.title or doc.filename}') and extract up to "
            f"{request.max_terms} key technical terms.\n"
            f"Identify the academic subject (e.g. physics, computer_science, mathematics) and translate each "
            f"technical term from '{src_lang}' to '{tgt_lang}' with a concise definition.\n"
            f"{f'Subject hint: {request.subject_hint}' if request.subject_hint else ''}\n"
            'Respond ONLY with valid JSON: {"subject": "<domain>", "terms": [{"term": "...", '
            '"translated_term": "...", "definition": "..."}]}.\n\n'
            f"DOCUMENT EXCERPT:\n{excerpt_text}"
        )
        exec_res = self.ai_orchestrator.execute_text_generation(
            feature_key="glossary_generation",
            prompt=prompt,
            max_tokens=1100,
            temperature=0.1,
            json_mode=True,
            requested_provider=request.provider,
            allow_rate_limit_fallback=True,
        )
        parsed = self._parse_generated_glossary_json(exec_res.text)
        if parsed is None:
            repair_res = self.ai_orchestrator.execute_text_generation(
                feature_key="glossary_generation",
                prompt=(
                    'Convert to strict JSON {"subject": "...", "terms": [{"term": "...", "translated_term": "...", "definition": "..."}]}:\n'
                    + exec_res.text[:2500]
                ),
                max_tokens=900,
                temperature=0.0,
                json_mode=True,
                requested_provider=exec_res.provider,
            )
            parsed = self._parse_generated_glossary_json(repair_res.text)
        if parsed is None:
            raise ExternalModelInferenceError(
                "AI glossary generation returned malformed output.",
                code="glossary_malformed_output",
                status_code=502,
                details={"provider": exec_res.provider, "model_id": exec_res.model_id},
            )

        subject_identified = str(parsed.get("subject") or request.subject_hint or "general").strip().lower() or "general"
        raw_terms = parsed.get("terms") or []
        generated_entries: list[GlossaryEntry] = []
        saved_count = 0
        for item in raw_terms[: request.max_terms]:
            if not isinstance(item, dict):
                continue
            term = str(item.get("term") or "").strip()
            translated = str(item.get("translated_term") or "").strip()
            definition = str(item.get("definition") or "").strip() or None
            if not term or not translated:
                continue
            if request.save_to_glossary:
                entry = self.create_entry(
                    GlossaryCreateRequest(
                        term=term,
                        source_language=src_lang,
                        target_language=tgt_lang,
                        translated_term=translated,
                        subject=subject_identified,
                        definition=definition,
                        conflict_policy=GlossaryConflictPolicy.OVERWRITE,
                    ),
                    owner_id=owner_id,
                )
                saved_count += 1
            else:
                entry = GlossaryEntry(
                    glossary_entry_id=f"glo_preview_{uuid4().hex[:8]}",
                    owner_id=owner_id,
                    term=term,
                    source_language=src_lang,
                    target_language=tgt_lang,
                    translated_term=translated,
                    preferred_translation=translated,
                    subject=subject_identified,
                    definition=definition,
                )
            generated_entries.append(entry)

        return GlossaryGenerateResponse(
            document_id=document_id,
            subject_identified=subject_identified,
            entries=generated_entries,
            saved_count=saved_count,
            provider=exec_res.provider,
            model_id=exec_res.model_id,
            fallback_triggered=exec_res.fallback_triggered,
            fallback_reason=exec_res.fallback_reason,
        )

    @staticmethod
    def _parse_generated_glossary_json(raw_output: str) -> dict[str, object] | None:
        cleaned = (raw_output or "").strip()
        if not cleaned:
            return None
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 3:
                cleaned = "\n".join(lines[1:-1]).strip()
        try:
            obj = json.loads(cleaned)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    obj = json.loads(cleaned[start : end + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
            return None
