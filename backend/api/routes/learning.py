"""Module 6 REST API endpoints for Learning Assistant conversations, modes, quizzes, and citations."""

from typing import Any

from fastapi import APIRouter, Depends, status

from backend.api.dependencies import get_current_user_id, get_learning_pipeline, rate_limit_ai_dep
from backend.core.security_middleware import validate_identifier
from backend.orchestration.learning_pipeline import LearningPipeline
from backend.schemas.learning import (
    AssistantAnswerResponse,
    ChatMessage,
    CitationItem,
    CompareConceptsRequest,
    ConversationListResponse,
    CreateConversationRequest,
    ExplainSelectionRequest,
    GenerateQuizRequest,
    LearningConversation,
    QuizAttempt,
    QuizListResponse,
    QuizSet,
    SendMessageRequest,
    SubmitQuizRequest,
    SummarizeSectionRequest,
)

router = APIRouter(prefix="/api/v1/learning", tags=["learning"])


@router.post("/conversations", response_model=LearningConversation, status_code=status.HTTP_201_CREATED)
def create_conversation(
    request: CreateConversationRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> LearningConversation:
    """Create a document-scoped learning conversation."""
    return pipeline.create_conversation(request, current_user_id=user_id)


@router.get("/conversations", response_model=ConversationListResponse)
def list_conversations(
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> ConversationListResponse:
    """List conversations belonging to the current user."""
    return pipeline.list_conversations(current_user_id=user_id)


@router.get("/conversations/{conversation_id}", response_model=LearningConversation)
def get_conversation(
    conversation_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> LearningConversation:
    """Retrieve a full conversation including messages and citations."""
    conv_id = validate_identifier(conversation_id, field_name="conversation_id")
    return pipeline.get_conversation(conv_id, current_user_id=user_id)


@router.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> dict[str, Any]:
    """Delete a conversation owned by the current user."""
    conv_id = validate_identifier(conversation_id, field_name="conversation_id")
    return pipeline.delete_conversation(conv_id, current_user_id=user_id)


@router.post(
    "/conversations/{conversation_id}/messages",
    response_model=ChatMessage,
    dependencies=[Depends(rate_limit_ai_dep)],
)
def send_question(
    conversation_id: str,
    request: SendMessageRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> ChatMessage:
    """Send a question inside a learning conversation and receive a cited Granite response."""
    conv_id = validate_identifier(conversation_id, field_name="conversation_id")
    return pipeline.send_message(conv_id, request, current_user_id=user_id)


@router.get("/conversations/{conversation_id}/messages", response_model=list[ChatMessage])
def get_message_history(
    conversation_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> list[ChatMessage]:
    """Retrieve message history for a conversation."""
    conv_id = validate_identifier(conversation_id, field_name="conversation_id")
    return pipeline.get_messages(conv_id, current_user_id=user_id)


@router.get("/conversations/{conversation_id}/citations", response_model=list[CitationItem])
def get_conversation_citations(
    conversation_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> list[CitationItem]:
    """Retrieve all verified citations attached across a conversation."""
    conv_id = validate_identifier(conversation_id, field_name="conversation_id")
    return pipeline.get_citations(conv_id, current_user_id=user_id)


@router.post(
    "/documents/{document_id}/explain",
    response_model=AssistantAnswerResponse,
    dependencies=[Depends(rate_limit_ai_dep)],
)
def explain_selected_text(
    document_id: str,
    request: ExplainSelectionRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> AssistantAnswerResponse:
    """Explain, simplify, or illustrate a selected passage using document context."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.explain_selection(doc_id, request, current_user_id=user_id)


@router.post("/documents/{document_id}/summarize", response_model=AssistantAnswerResponse)
def summarize_section(
    document_id: str,
    request: SummarizeSectionRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> AssistantAnswerResponse:
    """Summarize a chapter or section preserving equations, definitions, and conclusions."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.summarize_section(doc_id, request, current_user_id=user_id)


@router.post("/documents/{document_id}/compare", response_model=AssistantAnswerResponse)
def compare_concepts(
    document_id: str,
    request: CompareConceptsRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> AssistantAnswerResponse:
    """Compare two concepts, equations, or methods grounded in document passages."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.compare_concepts(doc_id, request, current_user_id=user_id)


@router.get("/quiz/providers/status")
def get_quiz_provider_status(
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> dict[str, object]:
    """Return active quiz provider hierarchy (IBM Granite primary, Groq fallback) and quota state."""
    return pipeline.get_quiz_provider_status()


@router.post(
    "/documents/{document_id}/quiz",
    response_model=QuizSet,
    dependencies=[Depends(rate_limit_ai_dep)],
)
def generate_quiz(
    document_id: str,
    request: GenerateQuizRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> QuizSet:
    """Generate grounded practice questions (MCQ and short-answer) from a document/section."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.generate_quiz(doc_id, request, current_user_id=user_id)


@router.get("/documents/{document_id}/quizzes", response_model=QuizListResponse)
def list_document_quizzes(
    document_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> QuizListResponse:
    """List generated quizzes for an authorized document."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.list_quizzes(doc_id, current_user_id=user_id)


@router.get("/documents/{document_id}/quiz/{quiz_id}", response_model=QuizSet)
def get_quiz(
    document_id: str,
    quiz_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> QuizSet:
    """Retrieve a generated quiz for resuming or reviewing attempts."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    q_id = validate_identifier(quiz_id, field_name="quiz_id")
    return pipeline.get_quiz(doc_id, q_id, current_user_id=user_id)


@router.post("/documents/{document_id}/quiz/{quiz_id}/submit", response_model=QuizAttempt)
def submit_quiz_answers(
    document_id: str,
    quiz_id: str,
    request: SubmitQuizRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> QuizAttempt:
    """Evaluate submitted quiz answers and return explanations and citations."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    q_id = validate_identifier(quiz_id, field_name="quiz_id")
    return pipeline.submit_quiz(doc_id, q_id, request, current_user_id=user_id)


@router.get("/documents/{document_id}/quiz/{quiz_id}/attempts", response_model=list[QuizAttempt])
def list_quiz_attempts(
    document_id: str,
    quiz_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: LearningPipeline = Depends(get_learning_pipeline),
) -> list[QuizAttempt]:
    """Retrieve quiz attempts for the current user."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    q_id = validate_identifier(quiz_id, field_name="quiz_id")
    return pipeline.list_quiz_attempts(doc_id, q_id, current_user_id=user_id)
