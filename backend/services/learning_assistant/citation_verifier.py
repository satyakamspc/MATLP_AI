"""Grounded response parser and strict citation verifier (never fabricates citations)."""

import json
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from backend.schemas.learning import CitationItem
from backend.schemas.rag import RetrievalResultItem


@dataclass
class VerifiedAssistantPayload:
    """Parsed and citation-verified output from Granite."""

    answer: str
    insufficient_evidence: bool
    citations: list[CitationItem] = field(default_factory=list)
    document_grounded_claims: list[str] = field(default_factory=list)
    general_context_notes: list[str] = field(default_factory=list)
    analogy_limitations: str | None = None
    explicit_prerequisites: list[str] = field(default_factory=list)
    inferred_prerequisites: list[str] = field(default_factory=list)
    quiz_items: list[dict[str, Any]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


class CitationVerifier:
    """Validates assistant outputs and binds citations strictly to actual retrieved chunks."""

    def parse_and_verify(
        self,
        *,
        raw_output: str,
        chunk_tag_map: dict[str, RetrievalResultItem],
    ) -> VerifiedAssistantPayload:
        parsed = self._safe_parse_json(raw_output)
        limitations: list[str] = []

        if parsed is None:
            limitations.append("non_structured_model_response")
            if not chunk_tag_map:
                limitations.append("no_source_citations_available")
            return VerifiedAssistantPayload(
                answer=(
                    "I couldn't verify this response against the document. Please rephrase the question "
                    "or ask about a specific section."
                ),
                insufficient_evidence=True,
                citations=[],
                limitations=limitations,
            )

        answer = str(parsed.get("answer") or "").strip()
        insufficient = bool(parsed.get("insufficient_evidence", False))
        general_notes = [str(x).strip() for x in (parsed.get("general_context_notes") or []) if str(x).strip()]
        analogy_lim = parsed.get("analogy_limitations")
        analogy_lim_str = str(analogy_lim).strip() if isinstance(analogy_lim, str) and analogy_lim.strip() else None
        explicit_prereqs = [str(x).strip() for x in (parsed.get("explicit_prerequisites") or []) if str(x).strip()]
        inferred_prereqs = [str(x).strip() for x in (parsed.get("inferred_prerequisites") or []) if str(x).strip()]

        claims_out: list[str] = []
        citations: list[CitationItem] = []
        seen_cite_keys: set[tuple[str, str]] = set()
        dropped_invalid_refs: list[str] = []

        raw_claims = parsed.get("document_grounded_claims") or []
        for item in raw_claims:
            if not isinstance(item, dict):
                continue
            claim_text = str(item.get("claim") or "").strip()
            if claim_text:
                claims_out.append(claim_text)
            for raw_ref in item.get("chunk_refs") or []:
                tag = str(raw_ref).strip().upper()
                hit = chunk_tag_map.get(tag)
                if hit is None:
                    dropped_invalid_refs.append(tag)
                    continue
                cite_key = (hit.source_block_id, claim_text or tag)
                if cite_key in seen_cite_keys:
                    continue
                seen_cite_keys.add(cite_key)
                citations.append(self._to_citation(hit, claim_text=claim_text or None))

        # Verify quiz item chunk_refs too
        verified_quiz: list[dict[str, Any]] = []
        for q_item in parsed.get("questions") or []:
            if not isinstance(q_item, dict):
                continue
            q_cites: list[CitationItem] = []
            for raw_ref in q_item.get("chunk_refs") or []:
                tag = str(raw_ref).strip().upper()
                hit = chunk_tag_map.get(tag)
                if hit is None:
                    dropped_invalid_refs.append(tag)
                    continue
                cite = self._to_citation(hit, claim_text=str(q_item.get("prompt") or "")[:140])
                q_cites.append(cite)
                if (hit.source_block_id, cite.claim_text or tag) not in seen_cite_keys:
                    seen_cite_keys.add((hit.source_block_id, cite.claim_text or tag))
                    citations.append(cite)
            verified_quiz.append({**q_item, "verified_citations": q_cites})

        if dropped_invalid_refs:
            limitations.append(
                f"discarded_unverifiable_chunk_refs:{','.join(sorted(set(dropped_invalid_refs)))}"
            )
        if not citations:
            insufficient = True
            answer = (
                "I found document text, but couldn't verify a source passage for this answer. "
                "Please rephrase the question or ask about a specific section."
            )
            if not chunk_tag_map:
                limitations.append("no_matching_document_passages_retrieved")
            else:
                limitations.append("model_response_did_not_attach_verifiable_chunk_citations")
        elif insufficient and answer:
            # Keep useful general teaching context, but never present it as if the
            # selected document fully supports the whole answer.
            disclaimer = "Some parts of this explanation are general context and aren't fully supported by the retrieved document passages."
            if disclaimer.casefold() not in answer.casefold():
                answer = f"_{disclaimer}_\n\n{answer}"

        return VerifiedAssistantPayload(
            answer=answer,
            insufficient_evidence=insufficient,
            citations=citations,
            document_grounded_claims=claims_out,
            general_context_notes=general_notes,
            analogy_limitations=analogy_lim_str,
            explicit_prerequisites=explicit_prereqs,
            inferred_prerequisites=inferred_prereqs,
            quiz_items=verified_quiz,
            limitations=limitations,
        )

    @staticmethod
    def _to_citation(hit: RetrievalResultItem, *, claim_text: str | None = None) -> CitationItem:
        return CitationItem(
            citation_id=f"cit_{uuid4().hex[:10]}",
            document_id=hit.source_document_id,
            page_number=hit.page_number,
            section_heading=hit.section_title,
            block_id=hit.source_block_id,
            excerpt=hit.text[:240],
            content_language=hit.content_language,
            provenance=hit.provenance,
            bounding_box=hit.bounding_box,
            claim_text=claim_text,
            source_reference=hit.source_reference,
        )

    @staticmethod
    def _safe_parse_json(raw_output: str) -> dict[str, Any] | None:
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
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    obj = json.loads(cleaned[start : end + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
            return None
