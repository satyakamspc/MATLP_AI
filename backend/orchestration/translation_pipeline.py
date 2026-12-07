"""Resumable orchestration pipeline for privacy-aware academic translation."""

from backend.schemas.document import ProcessingJob
from backend.schemas.translation import (
    BlockTranslationRecord,
    DeletePageTranslationResponse,
    DeleteTranslationResponse,
    DocumentTranslationsResponse,
    LanguagesResponse,
    RecentTranslationsResponse,
    RestoreTranslationsRequest,
    RestoreTranslationsResponse,
    TranslateBlockRequest,
    TranslateDocumentRequest,
    TranslateSectionRequest,
    TranslationCorrectionRequest,
    TranslationHistoryResponse,
    TranslationJobResponse,
    TranslationProviderStatusResponse,
    TranslationReviewRequest,
)
from backend.services.translation.service import TranslationService


class TranslationPipeline:
    """Coordinates privacy review/sanitization, context/glossary retrieval, and Granite translation."""

    def __init__(self, *, translation_service: TranslationService) -> None:
        self.translation_service = translation_service

    def list_languages(self) -> LanguagesResponse:
        return self.translation_service.list_languages()

    def translate_block(
        self,
        document_id: str,
        block_id: str,
        request: TranslateBlockRequest,
        *,
        current_user_id: str | None = None,
    ) -> BlockTranslationRecord:
        return self.translation_service.translate_block(
            document_id, block_id, request, current_user_id=current_user_id
        )

    def translate_section(
        self,
        document_id: str,
        section_id: str,
        request: TranslateSectionRequest,
        *,
        current_user_id: str | None = None,
    ) -> TranslationJobResponse:
        return self.translation_service.translate_section(
            document_id, section_id, request, current_user_id=current_user_id
        )

    def create_job(
        self,
        document_id: str,
        request: TranslateDocumentRequest,
        *,
        current_user_id: str | None = None,
    ) -> ProcessingJob:
        return self.translation_service.create_translation_job(
            document_id, request, current_user_id=current_user_id
        )

    def translate_document(
        self,
        document_id: str,
        request: TranslateDocumentRequest,
        *,
        current_user_id: str | None = None,
        existing_job: ProcessingJob | None = None,
    ) -> TranslationJobResponse:
        return self.translation_service.translate_document(
            document_id,
            request,
            current_user_id=current_user_id,
            existing_job=existing_job,
        )

    def get_job(self, document_id: str, job_id: str, *, current_user_id: str | None = None) -> ProcessingJob:
        return self.translation_service.get_job(document_id, job_id, current_user_id=current_user_id)

    def get_translations(
        self,
        document_id: str,
        *,
        target_language: str | None = None,
        sort: str = "newest",
        current_user_id: str | None = None,
    ) -> DocumentTranslationsResponse:
        return self.translation_service.get_translations(
            document_id,
            target_language=target_language,
            sort=sort,
            current_user_id=current_user_id,
        )

    def get_history(
        self,
        document_id: str,
        *,
        block_id: str | None = None,
        sort: str = "newest",
        current_user_id: str | None = None,
    ) -> TranslationHistoryResponse:
        return self.translation_service.get_history(
            document_id,
            block_id=block_id,
            sort=sort,
            current_user_id=current_user_id,
        )

    def delete_translation(
        self,
        translation_id: str,
        *,
        current_user_id: str | None = None,
    ) -> DeleteTranslationResponse:
        return self.translation_service.delete_translation_record(
            translation_id,
            current_user_id=current_user_id,
        )

    def delete_page_translations(
        self,
        document_id: str,
        page_number: int,
        *,
        target_language: str | None = None,
        current_user_id: str | None = None,
    ) -> DeletePageTranslationResponse:
        return self.translation_service.delete_page_translations(
            document_id,
            page_number,
            target_language=target_language,
            current_user_id=current_user_id,
        )

    def restore_translations(
        self,
        document_id: str,
        request: RestoreTranslationsRequest,
        *,
        current_user_id: str | None = None,
    ) -> RestoreTranslationsResponse:
        return self.translation_service.restore_document_translations(
            document_id,
            request,
            current_user_id=current_user_id,
        )

    def correct_translation(
        self,
        document_id: str,
        block_id: str,
        target_language: str,
        request: TranslationCorrectionRequest,
        *,
        current_user_id: str | None = None,
    ) -> BlockTranslationRecord:
        return self.translation_service.correct_translation(
            document_id,
            block_id,
            target_language,
            request,
            current_user_id=current_user_id,
        )

    def review_translation(
        self,
        document_id: str,
        block_id: str,
        request: TranslationReviewRequest,
        *,
        current_user_id: str | None = None,
    ) -> BlockTranslationRecord:
        return self.translation_service.review_translation(
            document_id,
            block_id,
            request,
            current_user_id=current_user_id,
        )

    def list_recent_translations(
        self,
        *,
        current_user_id: str | None = None,
        limit: int = 20,
    ) -> RecentTranslationsResponse:
        return self.translation_service.list_recent_translations(
            current_user_id=current_user_id,
            limit=limit,
        )

    def get_provider_status(self) -> TranslationProviderStatusResponse:
        return self.translation_service.get_provider_status()

    def reset_quota_cooldown(self) -> TranslationProviderStatusResponse:
        return self.translation_service.reset_quota_cooldown()

    def review_quality(
        self,
        document_id: str,
        *,
        target_language: str,
        requested_provider: str | None = None,
        current_user_id: str | None = None,
    ) -> dict[str, object]:
        return self.translation_service.review_translation_quality(
            document_id,
            target_language=target_language,
            requested_provider=requested_provider,
            current_user_id=current_user_id,
        )
