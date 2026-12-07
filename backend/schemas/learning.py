"""Module 6 Document-Aware Learning Assistant, Conversation Memory, and Quiz schemas."""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from backend.schemas.common import BoundingBox
from backend.schemas.document import SourceReference, utc_now
from backend.schemas.rag import ContentProvenance


class LearningMode(StrEnum):
    """Supported pedagogical interaction modes."""

    EXPLAIN = "explain"
    SIMPLIFY = "simplify"
    WORKED_EXAMPLE = "worked_example"
    ANALOGY = "analogy"
    PREREQUISITES = "prerequisites"
    COMPARE = "compare"
    QUIZ = "quiz"
    CHAPTER_SUMMARY = "chapter_summary"


class CitationItem(BaseModel):
    """Verified citation linking an assistant claim back to an exact document block/region."""

    citation_id: str
    document_id: str
    page_number: int = Field(..., ge=1)
    section_heading: str | None = None
    block_id: str
    excerpt: str
    content_language: str = "en"
    provenance: ContentProvenance = ContentProvenance.ORIGINAL
    bounding_box: BoundingBox | None = None
    claim_text: str | None = None
    source_reference: SourceReference


class ExternalResourceSnippet(BaseModel):
    """External academic knowledge snippet clearly distinguished from uploaded documents."""

    title: str
    url: str | None = None
    snippet: str
    provider: str
    is_external: bool = True


class ChatMessage(BaseModel):
    """Single turn in a document-scoped learning conversation."""

    message_id: str
    conversation_id: str
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str
    spoken_content: str | None = None
    learning_mode: LearningMode = LearningMode.EXPLAIN
    question_language: str = "en"
    answer_language: str = "en"
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    citations: list[CitationItem] = Field(default_factory=list)
    document_grounded_claims: list[str] = Field(default_factory=list)
    general_context_notes: list[str] = Field(default_factory=list)
    external_resources: list[ExternalResourceSnippet] = Field(default_factory=list)
    insufficient_evidence: bool = False
    limitations: list[str] = Field(default_factory=list)
    provider: str | None = None
    model_id: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    token_usage: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class LearningConversation(BaseModel):
    """Persistent document-scoped learning conversation with memory window."""

    conversation_id: str
    user_id: str | None = None
    document_id: str
    document_ids: list[str] = Field(default_factory=list)
    title: str
    learning_mode: LearningMode = LearningMode.EXPLAIN
    preferred_answer_language: str = "en"
    messages: list[ChatMessage] = Field(default_factory=list)
    summary_memory: str | None = None
    pinned_definitions: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ConversationSummary(BaseModel):
    """Lightweight summary for conversation listing."""

    conversation_id: str
    document_id: str
    title: str
    learning_mode: LearningMode
    preferred_answer_language: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """List of conversations owned by the current user."""

    conversations: list[ConversationSummary]
    total: int


class CreateConversationRequest(BaseModel):
    """Request to open a document-scoped learning conversation."""

    document_id: str
    document_ids: list[str] | None = None
    title: str | None = None
    learning_mode: LearningMode = LearningMode.EXPLAIN
    preferred_answer_language: str = "en"


class SendMessageRequest(BaseModel):
    """User question inside an active learning conversation."""

    question: str = Field(..., min_length=1)
    learning_mode: LearningMode | None = None
    question_language: str = "auto"
    answer_language: str | None = None
    section_id: str | None = None
    subject: str = "general"
    top_k: int = Field(default=5, ge=1, le=15)
    include_external_resources: bool = False
    provider: str | None = None


class ExplainSelectionRequest(BaseModel):
    """Explain or simplify a selected passage or block."""

    selected_text: str = Field(..., min_length=1)
    block_id: str | None = None
    mode: LearningMode = LearningMode.EXPLAIN
    answer_language: str = "en"
    subject: str = "general"
    provider: str | None = None


class SummarizeSectionRequest(BaseModel):
    """Summarize a chapter or section preserving definitions and equations."""

    section_id: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    answer_language: str = "en"
    subject: str = "general"
    provider: str | None = None


class CompareConceptsRequest(BaseModel):
    """Structured comparison between two concepts, methods, or equations."""

    concept_a: str = Field(..., min_length=1)
    concept_b: str = Field(..., min_length=1)
    answer_language: str = "en"
    subject: str = "general"
    provider: str | None = None


class QuizQuestion(BaseModel):
    """Practice question grounded in indexed document passages."""

    question_id: str
    question_type: str = Field(..., pattern="^(mcq|multiple_correct|true_false|short_answer)$")
    prompt: str = ""
    question_text: str = ""
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    options: list[str] = Field(default_factory=list)
    correct_answer: str = ""
    correct_answers: list[str] = Field(default_factory=list)
    explanation: str
    source_page: int | None = None
    source_section: str | None = None
    source_document_id: str | None = None
    citations: list[CitationItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_fields(self) -> "QuizQuestion":
        if self.prompt and not self.question_text:
            self.question_text = self.prompt
        elif self.question_text and not self.prompt:
            self.prompt = self.question_text
        if self.correct_answers and not self.correct_answer:
            self.correct_answer = ", ".join(self.correct_answers)
        elif self.correct_answer and not self.correct_answers and self.question_type == "multiple_correct":
            self.correct_answers = [s.strip() for s in self.correct_answer.split(",") if s.strip()]
        if self.citations:
            first_cit = self.citations[0]
            if self.source_page is None:
                self.source_page = first_cit.page_number
            if self.source_section is None:
                self.source_section = first_cit.section_heading
            if self.source_document_id is None:
                self.source_document_id = first_cit.document_id
        return self


class QuizSet(BaseModel):
    """Generated quiz from a document or section."""

    quiz_id: str
    document_id: str
    owner_id: str | None = None
    section_id: str | None = None
    topic: str | None = None
    difficulty: str = "mixed"
    answer_language: str = "en"
    requested_num_questions: int | None = None
    provider: str | None = None
    model_id: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    insufficient_evidence: bool = False
    sufficiency_note: str | None = None
    questions: list[QuizQuestion] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class GenerateQuizRequest(BaseModel):
    """Request to generate grounded practice questions."""

    section_id: str | None = None
    topic: str | None = None
    num_questions: int = Field(default=3, ge=1, le=20)
    question_types: list[Literal["mcq", "multiple_correct", "true_false", "short_answer"]] = Field(
        default_factory=lambda: ["mcq", "short_answer"]
    )
    difficulty: Literal["easy", "medium", "hard", "mixed"] = "mixed"
    allow_general_knowledge: bool = False
    provider: str | None = None
    answer_language: str = "en"
    subject: str = "general"


class SubmitQuizRequest(BaseModel):
    """User answers submitted for quiz evaluation."""

    answers: dict[str, str] = Field(..., min_length=1)


class QuizQuestionFeedback(BaseModel):
    """Evaluation feedback for a single quiz question."""

    question_id: str
    submitted_answer: str
    correct_answer: str
    is_correct: bool
    explanation: str
    citations: list[CitationItem] = Field(default_factory=list)
    evaluation_provider: str | None = None
    evaluation_model_id: str | None = None


class QuizAttempt(BaseModel):
    """Persisted quiz attempt and score."""

    attempt_id: str
    quiz_id: str
    document_id: str
    user_id: str | None = None
    score: int
    total: int
    percentage: float
    feedback: list[QuizQuestionFeedback] = Field(default_factory=list)
    submitted_at: datetime = Field(default_factory=utc_now)


class AssistantAnswerResponse(BaseModel):
    """Standalone response for explain, summarize, or compare endpoints."""

    document_id: str
    learning_mode: LearningMode
    question_language: str
    answer_language: str
    answer: str
    spoken_answer: str | None = None
    insufficient_evidence: bool = False
    document_grounded_claims: list[str] = Field(default_factory=list)
    general_context_notes: list[str] = Field(default_factory=list)
    analogy_limitations: str | None = None
    explicit_prerequisites: list[str] = Field(default_factory=list)
    inferred_prerequisites: list[str] = Field(default_factory=list)
    external_resources: list[ExternalResourceSnippet] = Field(default_factory=list)
    citations: list[CitationItem] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    provider: str | None = None
    model_id: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None


class QuizListResponse(BaseModel):
    """List of generated practice quizzes for a document."""

    quizzes: list[QuizSet] = Field(default_factory=list)
    total: int = 0
