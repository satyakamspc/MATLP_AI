"""Builds the format-independent ReconstructedDocumentModel with strict translation policies."""

import re
from typing import Any

from backend.core.exceptions import ResourceNotFoundError, ValidationError
from backend.schemas.common import BlockType, RelationshipType
from backend.schemas.document import Asset, Block, Document, Section
from backend.schemas.glossary import GlossaryEntry
from backend.schemas.reconstruction import (
    ExportWarning,
    ReconstructedDocumentModel,
    ReconstructedElement,
    ReconstructedPage,
    ReconstructedTable,
    ReconstructionOptions,
    TextStyleSpec,
    TranslationExportPolicy,
)
from backend.schemas.translation import BlockTranslationRecord, TranslationStatus

_URL_RE = re.compile(r"https?://[^\s<>()\[\]]+", re.IGNORECASE)


class ReconstructionModelBuilder:
    """Normalizes Document + approved translations + assets into ReconstructedDocumentModel."""

    def build(
        self,
        *,
        document: Document,
        options: ReconstructionOptions,
        translations: list[BlockTranslationRecord],
        glossary_entries: list[GlossaryEntry] | None = None,
    ) -> tuple[ReconstructedDocumentModel, list[ExportWarning]]:
        """Resolve translations, apply export policy, and produce format-independent IR."""
        self._validate_options(document=document, options=options, translations=translations)

        warnings: list[ExportWarning] = []
        target_lang = (options.target_language or "").strip().lower() or None

        tx_by_block = self._index_translations(
            translations=translations,
            target_language=target_lang,
            translation_ids=options.translation_ids,
        )

        asset_by_id: dict[str, Asset] = {a.asset_id: a for a in document.assets}
        section_by_id: dict[str, Section] = {s.section_id: s for s in document.sections}

        selected_pages = set(options.page_numbers) if options.page_numbers else None
        selected_sections = set(options.section_ids) if options.section_ids else None

        ir_pages: list[ReconstructedPage] = []
        unresolved_blocks: list[dict[str, Any]] = []

        for page in document.pages:
            if selected_pages is not None and page.page_number not in selected_pages:
                continue

            elements: list[ReconstructedElement] = []
            for block in page.blocks:
                if selected_sections is not None and block.section_id not in selected_sections:
                    continue
                if block.block_type in {BlockType.HEADER, BlockType.FOOTER}:
                    continue
                if block.block_type == BlockType.IMAGE and not options.include_images:
                    continue
                if block.block_type == BlockType.CAPTION and not options.include_captions:
                    continue

                elem, blk_warnings, unresolved_info = self._build_element(
                    block=block,
                    options=options,
                    target_lang=target_lang,
                    tx_record=tx_by_block.get(block.block_id),
                    asset_by_id=asset_by_id,
                    section_by_id=section_by_id,
                )
                warnings.extend(blk_warnings)
                if unresolved_info is not None:
                    unresolved_blocks.append(unresolved_info)
                if elem is not None:
                    elements.append(elem)

            if not elements and selected_sections is not None:
                continue

            ir_pages.append(
                ReconstructedPage(
                    page_number=page.page_number,
                    width=page.width,
                    height=page.height,
                    elements=elements,
                )
            )

        if not ir_pages:
            raise ValidationError(
                "No pages or blocks matched the selected reconstruction filters.",
                code="empty_reconstruction_selection",
            )

        glossary_notes: list[dict[str, str]] = []
        if options.include_glossary and glossary_entries:
            for g in glossary_entries:
                if target_lang and g.target_language != target_lang:
                    continue
                glossary_notes.append(
                    {
                        "term": g.term,
                        "preferred_translation": g.preferred_translation,
                        "subject": g.subject,
                        "definition": g.definition or "",
                    }
                )

        model = ReconstructedDocumentModel(
            document_id=document.document_id,
            title=document.title or document.filename,
            author=document.author,
            source_format=document.file_format.value,
            target_language=target_lang,
            policy=options.translation_policy,
            mode=options.mode,
            pages=ir_pages,
            sections=document.sections,
            unresolved_blocks=unresolved_blocks,
            glossary_notes=glossary_notes,
        )
        return model, warnings

    @staticmethod
    def _validate_options(
        *,
        document: Document,
        options: ReconstructionOptions,
        translations: list[BlockTranslationRecord],
    ) -> None:
        if options.translation_policy != TranslationExportPolicy.ORIGINAL_ONLY:
            if not options.target_language or not options.target_language.strip():
                raise ValidationError(
                    "target_language is required unless translation_policy is 'original_only'.",
                    code="missing_target_language",
                )

        if options.page_numbers is not None:
            valid_pages = {p.page_number for p in document.pages}
            invalid_pages = sorted(set(options.page_numbers) - valid_pages)
            if invalid_pages:
                raise ValidationError(
                    f"Requested page_numbers do not exist in document: {invalid_pages}",
                    code="invalid_page_selection",
                )

        if options.section_ids is not None:
            valid_secs = {s.section_id for s in document.sections}
            invalid_secs = sorted(set(options.section_ids) - valid_secs)
            if invalid_secs:
                raise ValidationError(
                    f"Requested section_ids do not exist in document: {invalid_secs}",
                    code="invalid_section_selection",
                )

        if options.translation_ids is not None:
            known_ids = {t.translation_id for t in translations}
            missing_ids = [tid for tid in options.translation_ids if tid not in known_ids]
            if missing_ids:
                raise ResourceNotFoundError(
                    f"Requested translation_ids not found for document '{document.document_id}': {missing_ids}",
                    details={"missing_translation_ids": missing_ids},
                )

    @staticmethod
    def _index_translations(
        *,
        translations: list[BlockTranslationRecord],
        target_language: str | None,
        translation_ids: list[str] | None,
    ) -> dict[str, BlockTranslationRecord]:
        id_filter = set(translation_ids) if translation_ids is not None else None
        by_block: dict[str, BlockTranslationRecord] = {}
        for rec in translations:
            if target_language and rec.target_language.lower() != target_language:
                continue
            if id_filter is not None and rec.translation_id not in id_filter:
                continue
            by_block[rec.block_id] = rec
        return by_block

    def _build_element(
        self,
        *,
        block: Block,
        options: ReconstructionOptions,
        target_lang: str | None,
        tx_record: BlockTranslationRecord | None,
        asset_by_id: dict[str, Asset],
        section_by_id: dict[str, Section],
    ) -> tuple[ReconstructedElement | None, list[ExportWarning], dict[str, Any] | None]:
        warnings: list[ExportWarning] = []
        unresolved_info: dict[str, Any] | None = None

        asset = asset_by_id.get(block.asset_id) if block.asset_id else None
        asset_key = asset.storage_key if asset is not None else None

        if block.block_type == BlockType.IMAGE:
            if asset is None:
                warnings.append(
                    ExportWarning(
                        code="missing_source_image_asset",
                        message=f"Image block {block.block_id} has no stored asset; image omitted.",
                        page_number=block.page_number,
                        block_id=block.block_id,
                    )
                )
            else:
                warnings.append(
                    ExportWarning(
                        code="diagram_text_not_edited",
                        message=f"Image/diagram {block.block_id} retained in original visual form.",
                        severity="info",
                        page_number=block.page_number,
                        block_id=block.block_id,
                    )
                )

        style = self._extract_style(block)
        sec = section_by_id.get(block.section_id) if block.section_id else None
        heading_level = int(block.source_metadata.get("heading_level") or (sec.level if sec else 1))
        caption_for = next(
            (
                r.target_block_id
                for r in block.relationships
                if r.relationship_type == RelationshipType.CAPTION_FOR
            ),
            None,
        )

        orig_text = (block.content or "").strip() if block.content else None
        hyperlinks = _URL_RE.findall(orig_text or "")

        # Resolve translated vs original text according to strict policy
        rendered_text: str | None = orig_text
        translated_text: str | None = None
        tx_id: str | None = None
        tx_status = "original"
        is_translated = False
        fallback_to_original = False
        unresolved_reason: str | None = None

        if block.block_type == BlockType.IMAGE:
            rendered_text = None
        elif block.block_type == BlockType.EQUATION:
            # Never corrupt equations; preserve verbatim and link asset snapshot
            rendered_text = orig_text
            if tx_record is not None and tx_record.translated_content:
                tx_id = tx_record.translation_id
                translated_text = tx_record.translated_content
            tx_status = "preserved_equation"
        elif options.translation_policy != TranslationExportPolicy.ORIGINAL_ONLY:
            approved, status_label, reason = self._check_translation_approval(tx_record)
            if approved and tx_record is not None:
                tx_id = tx_record.translation_id
                translated_text = tx_record.translated_content
                tx_status = "approved"
                is_translated = True
                if options.translation_policy == TranslationExportPolicy.BILINGUAL and orig_text:
                    lang_tag = (target_lang or "TR").upper()
                    rendered_text = f"{orig_text}\n[{lang_tag}] {translated_text}"
                else:
                    rendered_text = translated_text
            else:
                unresolved_reason = reason
                tx_status = status_label
                unresolved_info = {
                    "block_id": block.block_id,
                    "page_number": block.page_number,
                    "status": status_label,
                    "reason": reason,
                }
                if options.translation_policy == TranslationExportPolicy.APPROVED_ONLY:
                    warnings.append(
                        ExportWarning(
                            code="unresolved_translation_omitted",
                            message=(
                                f"Block {block.block_id} omitted under 'approved_only' policy ({reason})."
                            ),
                            page_number=block.page_number,
                            block_id=block.block_id,
                        )
                    )
                    return None, warnings, unresolved_info

                fallback_to_original = True
                warnings.append(
                    ExportWarning(
                        code="fallback_to_original_for_unresolved",
                        message=(
                            f"Block {block.block_id} retained original text ({reason})."
                        ),
                        page_number=block.page_number,
                        block_id=block.block_id,
                    )
                )
                if options.translation_policy == TranslationExportPolicy.BILINGUAL and orig_text:
                    lang_tag = (target_lang or "TR").upper()
                    rendered_text = f"{orig_text}\n[{lang_tag} unresolved: {reason}]"
                else:
                    rendered_text = orig_text

        table_ir = self._build_table_ir(block=block, rendered_text=rendered_text, is_translated=is_translated)
        footnotes: list[str] = []
        if options.include_source_references and block.block_type != BlockType.IMAGE:
            sec_label = f" · {sec.title}" if sec else ""
            footnotes.append(f"[p.{block.page_number} · {block.block_id}{sec_label}]")

        elem = ReconstructedElement(
            element_id=f"el_{block.block_id}",
            original_block_id=block.block_id,
            translation_id=tx_id,
            source_reference=block.to_source_reference(),
            page_number=block.page_number,
            reading_order=block.reading_order,
            block_type=block.block_type,
            section_id=block.section_id,
            section_title=sec.title if sec else None,
            heading_level=max(1, min(6, heading_level)),
            original_text=orig_text,
            translated_text=translated_text,
            rendered_text=rendered_text,
            translation_status=tx_status,
            is_translated=is_translated,
            fallback_to_original=fallback_to_original,
            unresolved_reason=unresolved_reason,
            style=style,
            bounding_box=block.bounding_box,
            table=table_ir,
            asset_id=block.asset_id,
            asset_storage_key=asset_key,
            caption_for_block_id=caption_for,
            hyperlinks=hyperlinks,
            footnotes=footnotes,
        )
        return elem, warnings, unresolved_info

    @staticmethod
    def _check_translation_approval(
        tx_record: BlockTranslationRecord | None,
    ) -> tuple[bool, str, str]:
        if tx_record is None:
            return False, "missing", "no_translation_record"
        if tx_record.stale:
            return False, "stale", tx_record.stale_reason or "translation_marked_stale"
        if tx_record.translation_status == TranslationStatus.FAILED:
            return False, "failed", tx_record.error_message or "translation_failed"
        if tx_record.translation_status == TranslationStatus.NEEDS_REVIEW:
            return False, "needs_review", "translation_pending_manual_review"
        if tx_record.translation_status == TranslationStatus.PENDING:
            return False, "pending", "translation_pending"
        if tx_record.translation_status != TranslationStatus.COMPLETED:
            return False, tx_record.translation_status.value, "translation_not_completed"
        if not (tx_record.translated_content or "").strip():
            return False, "empty", "empty_translated_content"
        return True, "approved", ""

    @staticmethod
    def _extract_style(block: Block) -> TextStyleSpec:
        meta = block.source_metadata
        default_size = 14.0 if block.block_type == BlockType.HEADING else (10.0 if block.block_type == BlockType.CAPTION else 11.0)
        return TextStyleSpec(
            font_name=str(meta.get("dominant_font") or "Helvetica"),
            font_size=float(meta.get("dominant_font_size") or default_size),
            is_bold=bool(meta.get("is_bold", block.block_type == BlockType.HEADING)),
            is_italic=bool(meta.get("is_italic", block.block_type == BlockType.CAPTION)),
            alignment="left",
        )

    @staticmethod
    def _build_table_ir(
        *,
        block: Block,
        rendered_text: str | None,
        is_translated: bool,
    ) -> ReconstructedTable | None:
        if block.block_type != BlockType.TABLE:
            return None
        raw_table = block.source_metadata.get("table")
        orig_rows = raw_table.get("rows", []) if isinstance(raw_table, dict) else []

        if is_translated and rendered_text:
            parsed_rows = ReconstructionModelBuilder._parse_markdown_table(rendered_text)
            if parsed_rows:
                max_cols = max(len(r) for r in parsed_rows)
                padded = [r + [""] * (max_cols - len(r)) for r in parsed_rows]
                return ReconstructedTable(
                    rows=padded,
                    row_count=len(padded),
                    col_count=max_cols,
                    header_row=padded[0],
                )

        if orig_rows:
            max_cols = max(len(r) for r in orig_rows)
            padded = [list(r) + [""] * (max_cols - len(r)) for r in orig_rows]
            return ReconstructedTable(
                rows=padded,
                row_count=len(padded),
                col_count=max_cols,
                header_row=padded[0],
            )
        return None

    @staticmethod
    def _parse_markdown_table(md: str) -> list[list[str]]:
        rows: list[list[str]] = []
        for line in md.splitlines():
            stripped = line.strip()
            if not stripped.startswith("|"):
                continue
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if cells and all(set(c) <= {"-", ":"} for c in cells if c):
                continue
            if any(cells):
                rows.append(cells)
        return rows
