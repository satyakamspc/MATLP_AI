"""Mode-specific structured prompts for IBM Granite Learning Assistant."""

import json

from backend.schemas.learning import LearningMode
from backend.services.learning_assistant.context_builder import LearningContext
from backend.services.translation.language_registry import LanguageCapabilityRegistry

_MODE_INSTRUCTIONS: dict[LearningMode, str] = {
    LearningMode.EXPLAIN: (
        "Explain the concept clearly: start with basic intuition, progress to technical details, "
        "preserve domain terminology, and reference relevant equations."
    ),
    LearningMode.SIMPLIFY: (
        "Rewrite and explain the academic passage in simpler, accessible language without altering "
        "its underlying meaning or corrupting technical terms and mathematical symbols."
    ),
    LearningMode.WORKED_EXAMPLE: (
        "Provide a step-by-step numerical or conceptual worked example explaining why each step is "
        "performed. Do NOT invent a formula and attribute it to the uploaded document."
    ),
    LearningMode.ANALOGY: (
        "Explain the abstract concept using a clear real-world analogy, AND explicitly populate "
        "'analogy_limitations' describing where the analogy stops being accurate."
    ),
    LearningMode.PREREQUISITES: (
        "Identify prerequisite concepts needed to understand this topic. Separate concepts explicitly "
        "mentioned in the document ('explicit_prerequisites') from inferred background prerequisites ('inferred_prerequisites')."
    ),
    LearningMode.COMPARE: (
        "Provide a structured comparison highlighting similarities, differences, assumptions, and "
        "applications of the two concepts/methods."
    ),
    LearningMode.QUIZ: (
        "Generate practice questions (mix of 'mcq' and 'short_answer') strictly answerable from the "
        "retrieved document chunks. Return separate 'correct_answer', 'explanation', and 'chunk_refs' per question."
    ),
    LearningMode.CHAPTER_SUMMARY: (
        "Summarize the chapter/section while preserving key definitions, equations, assumptions, and "
        "conclusions. Do not reduce technical content to vague generalities."
    ),
}


class LearningPromptBuilder:
    """Build grounded, multilingual, mode-aware prompts for the configured text provider."""

    prompt_version = "learning-assistant-v1.1.0"

    def build_prompt(self, *, ctx: LearningContext, num_questions: int = 3) -> str:
        ans_cap = LanguageCapabilityRegistry.get(ctx.answer_language)
        q_cap = LanguageCapabilityRegistry.get(ctx.question_language)

        evidence_lines: list[str] = []
        for tag, hit in ctx.chunk_tag_map.items():
            sec = f" | Section: {hit.section_title}" if hit.section_title else ""
            evidence_lines.append(
                f"[{tag}] (doc={hit.source_document_id}, page={hit.page_number}, "
                f"block={hit.source_block_id}, lang={hit.content_language}, "
                f"provenance={hit.provenance.value}{sec}):\n{hit.text}"
            )
        evidence_block = "\n\n".join(evidence_lines) if evidence_lines else "NO RETRIEVED EVIDENCE."

        glossary_block = (
            "\n".join(f"- {g.term} => {g.preferred_translation}" for g in ctx.glossary_entries)
            if ctx.glossary_entries
            else "None."
        )
        eq_block = "\n".join(f"- {e}" for e in ctx.related_equations) if ctx.related_equations else "None."
        sec_block = " | ".join(ctx.section_hierarchy) if ctx.section_hierarchy else "General"

        history_lines = [
            f"{m.role.upper()}: {' '.join(m.content.split())[:280]}"
            for m in ctx.recent_messages
        ]
        if ctx.conversation_summary:
            history_lines.insert(0, f"EARLIER SUMMARY: {ctx.conversation_summary}")
        history_block = "\n".join(history_lines) if history_lines else "None."

        ext_block = (
            "\n".join(f"- [EXTERNAL:{e.provider}] {e.title}: {e.snippet}" for e in ctx.external_resources)
            if ctx.external_resources
            else "None."
        )

        if ctx.learning_mode == LearningMode.QUIZ:
            json_contract = (
                '{\n'
                '  "answer": "<brief intro>",\n'
                '  "insufficient_evidence": false,\n'
                '  "questions": [\n'
                '    {\n'
                '      "question_type": "mcq" | "short_answer",\n'
                '      "prompt": "...",\n'
                '      "options": ["A) ...", "B) ...", "C) ...", "D) ..."],\n'
                '      "correct_answer": "...",\n'
                '      "explanation": "...",\n'
                '      "chunk_refs": ["C1"]\n'
                '    }\n'
                '  ],\n'
                '  "document_grounded_claims": [{"claim": "...", "chunk_refs": ["C1"]}],\n'
                '  "general_context_notes": []\n'
                '}'
            )
        else:
            json_contract = (
                '{\n'
                '  "answer": "<full pedagogical response in target language>",\n'
                '  "insufficient_evidence": false,\n'
                '  "document_grounded_claims": [{"claim": "...", "chunk_refs": ["C1"]}],\n'
                '  "general_context_notes": ["<any general educational background clearly separated>"],\n'
                '  "analogy_limitations": "<required for analogy mode else null>",\n'
                '  "explicit_prerequisites": ["<for prerequisites mode>"],\n'
                '  "inferred_prerequisites": ["<for prerequisites mode>"]\n'
                '}'
            )

        mode_instruction = _MODE_INSTRUCTIONS[ctx.learning_mode]
        quiz_hint = f" Generate {num_questions} questions." if ctx.learning_mode == LearningMode.QUIZ else ""

        return (
            "You are MATLP AI, an academic Learning Assistant. Follow these rules regardless of which model provider is serving this request.\n"
            f"Document: {ctx.document_title or 'Uploaded Academic Material'} | Subject: {ctx.subject}\n"
            f"Sections: {sec_block}\n"
            f"Question Language: {q_cap.name} ({q_cap.code}) | Preferred Answer Language: {ans_cap.name} ({ans_cap.code}, script: {ans_cap.script})\n"
            f"Learning Mode: {ctx.learning_mode.value} — {mode_instruction}{quiz_hint}\n\n"
            "STRICT GROUNDING & CITATION RULES:\n"
            "1. Base document-specific facts ONLY on the retrieved evidence chunks [C1], [C2], ... below. Never infer a document fact from its title or from general knowledge.\n"
            "2. Attach exact chunk tags (e.g. 'C1') in 'document_grounded_claims' for every claim taken from the document; each tag must directly support its claim.\n"
            "3. If retrieved evidence does not directly support the answer, set 'insufficient_evidence': true. You may give brief general educational context, but clearly label it as general context and never present it as a fact from the document. Do not fabricate document facts or citations.\n"
            "4. Put general background knowledge in 'general_context_notes' and distinguish it from claims grounded in the document.\n"
            "5. Preserve mathematical equations, variable symbols, chemical formulas, units, and code verbatim.\n"
            "6. Start with a direct answer, then explain it in short paragraphs. Use Markdown headings for multi-part answers, numbered steps for procedures, bullets for lists, and bold key terms. Keep equations on their own line and preserve symbols and units. Do not use raw HTML.\n"
            "7. Respond ONLY with valid JSON matching:\n"
            f"{json_contract}\n\n"
            f"GLOSSARY:\n{glossary_block}\n\n"
            f"PAGE EQUATIONS:\n{eq_block}\n\n"
            f"RECENT CONVERSATION MEMORY (do not override document evidence):\n{history_block}\n\n"
            f"EXTERNAL RESOURCES:\n{ext_block}\n\n"
            f"RETRIEVED DOCUMENT EVIDENCE:\n{evidence_block}\n\n"
            f"STUDENT QUESTION:\n{json.dumps(ctx.question, ensure_ascii=False)}"
        )
