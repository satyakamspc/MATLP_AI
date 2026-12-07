"""Versioned academic translation prompt builder for IBM Granite."""

import json

from backend.services.translation.context_builder import TranslationContext
from backend.services.translation.language_registry import LanguageCapabilityRegistry

PROMPT_VERSION = "academic-tx-v1.0.0"


class TranslationPromptBuilder:
    """Constructs structured, glossary-aware, math-preserving prompts for Granite."""

    prompt_version = PROMPT_VERSION

    def _build_envelope(
        self,
        *,
        source_language: str,
        target_language: str,
        context: TranslationContext,
        tone: str,
        extra_rules: str = "",
        payload_text: str,
    ) -> str:
        """Assemble common academic translation prompt rules, context, and JSON payload."""
        src_cap = LanguageCapabilityRegistry.get(source_language)
        tgt_cap = LanguageCapabilityRegistry.get(target_language)

        glossary_lines = [
            f"- {entry.term} => {entry.preferred_translation}"
            + (f" (Definition: {entry.definition})" if entry.definition else "")
            for entry in context.glossary_entries
        ]
        glossary_block = "\n".join(glossary_lines) if glossary_lines else "None provided."

        equations_block = (
            "\n".join(f"- {eq}" for eq in context.related_equations)
            if context.related_equations
            else "None."
        )

        context_section = (
            f"Document Title: {context.document_title or 'Untitled'}\n"
            f"Subject: {context.subject}\n"
            f"Section/Chapter: {context.chapter_or_section or 'General'}\n"
            f"Previous Paragraph: {context.previous_paragraph or 'N/A'}\n"
            f"Following Paragraph: {context.following_paragraph or 'N/A'}\n"
            f"Related Equations on Page:\n{equations_block}\n"
            f"Mandatory Glossary Terms:\n{glossary_block}"
        )

        return (
            f"You are an expert academic translator ({tone} register). "
            f"Translate the target segment from {src_cap.name} ({src_cap.code}) "
            f"into {tgt_cap.name} ({tgt_cap.code}, script: {tgt_cap.script}).\n\n"
            "STRICT RULES:\n"
            "1. Preserve the exact academic meaning and technical accuracy.\n"
            "2. Use the provided glossary translations consistently.\n"
            "3. Preserve all placeholder tokens exactly as written (e.g. [[MATH_0]], [[CHEM_0]], [[UNIT_0]], [[CODE_0]], [[REF_0]], [[PRIV_0]]).\n"
            "4. Preserve equations, mathematical notation, chemical symbols, SI units, variables, numerical values, personal names, surnames, organization and institution names, locations, addresses, dates, technical identifiers, and registration or reference numbers with their original spelling unless explicitly asked to transliterate.\n"
            "5. Do NOT summarize, omit sentences, or add unsupported explanations.\n"
            "6. Preserve paragraph structure where possible.\n"
            f"{extra_rules}"
            "7. Return ONLY valid JSON matching: "
            '{"translated_text": "<translation>", "notes": "<optional brief note or empty>"}\n\n'
            f"CONTEXT:\n{context_section}\n\n"
            f"TARGET SEGMENT TO TRANSLATE:\n{json.dumps({'text': payload_text}, ensure_ascii=False)}"
        )

    def build_prompt(
        self,
        *,
        protected_text: str,
        source_language: str,
        target_language: str,
        context: TranslationContext,
        tone: str = "academic",
    ) -> str:
        """Build a deterministic, versioned prompt for IBM Granite."""
        return self._build_envelope(
            source_language=source_language,
            target_language=target_language,
            context=context,
            tone=tone,
            payload_text=protected_text,
        )

    def build_batch_prompt(
        self,
        *,
        protected_blocks: list[str],
        source_language: str,
        target_language: str,
        context: TranslationContext,
        tone: str = "academic",
    ) -> str:
        """Build an ordered page-chunk prompt keeping per-block delimiters inside translated_text."""
        if len(protected_blocks) == 1:
            return self.build_prompt(
                protected_text=protected_blocks[0],
                source_language=source_language,
                target_language=target_language,
                context=context,
                tone=tone,
            )

        grouped = "\n\n".join(
            f"<<<BLOCK_{idx}>>>\n{seg}\n<<<END_BLOCK_{idx}>>>"
            for idx, seg in enumerate(protected_blocks)
        )
        extra_rules = (
            "6b. The target segment contains multiple ordered blocks wrapped in <<<BLOCK_i>>> and <<<END_BLOCK_i>>> delimiters. "
            "Translate EVERY block completely in the exact same order, keeping EVERY exact <<<BLOCK_i>>> and <<<END_BLOCK_i>>> marker around its translation inside \"translated_text\".\n"
        )
        return self._build_envelope(
            source_language=source_language,
            target_language=target_language,
            context=context,
            tone=tone,
            extra_rules=extra_rules,
            payload_text=grouped,
        )
