"""Orchestration workflow for Module 6 Document-Aware Learning Assistant."""

from typing import Any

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
from backend.services.learning_assistant.service import LearningAssistantService


class LearningPipeline:
    """Coordinates RAG retrieval, Granite explanation modes, citation verification, and memory."""

    def __init__(self, *, learning_service: LearningAssistantService) -> None:
        self.learning_service = learning_service

    def create_conversation(
        self,
        request: CreateConversationRequest,
        *,
        current_user_id: str | None = None,
    ) -> LearningConversation:
        return self.learning_service.create_conversation(request, current_user_id=current_user_id)

    def list_conversations(self, *, current_user_id: str | None = None) -> ConversationListResponse:
        return self.learning_service.list_conversations(current_user_id=current_user_id)

    def get_conversation(
        self,
        conversation_id: str,
        *,
        current_user_id: str | None = None,
    ) -> LearningConversation:
        return self.learning_service.get_conversation(conversation_id, current_user_id=current_user_id)

    def delete_conversation(
        self,
        conversation_id: str,
        *,
        current_user_id: str | None = None,
    ) -> dict[str, Any]:
        return self.learning_service.delete_conversation(conversation_id, current_user_id=current_user_id)

    def send_message(
        self,
        conversation_id: str,
        request: SendMessageRequest,
        *,
        current_user_id: str | None = None,
    ) -> ChatMessage:
        return self.learning_service.send_message(conversation_id, request, current_user_id=current_user_id)

    def get_messages(
        self,
        conversation_id: str,
        *,
        current_user_id: str | None = None,
    ) -> list[ChatMessage]:
        return self.learning_service.get_messages(conversation_id, current_user_id=current_user_id)

    def get_citations(
        self,
        conversation_id: str,
        *,
        current_user_id: str | None = None,
    ) -> list[CitationItem]:
        return self.learning_service.get_citations(conversation_id, current_user_id=current_user_id)

    def explain_selection(
        self,
        document_id: str,
        request: ExplainSelectionRequest,
        *,
        current_user_id: str | None = None,
    ) -> AssistantAnswerResponse:
        return self.learning_service.explain_selection(document_id, request, current_user_id=current_user_id)

    def summarize_section(
        self,
        document_id: str,
        request: SummarizeSectionRequest,
        *,
        current_user_id: str | None = None,
    ) -> AssistantAnswerResponse:
        return self.learning_service.summarize_section(document_id, request, current_user_id=current_user_id)

    def compare_concepts(
        self,
        document_id: str,
        request: CompareConceptsRequest,
        *,
        current_user_id: str | None = None,
    ) -> AssistantAnswerResponse:
        return self.learning_service.compare_concepts(document_id, request, current_user_id=current_user_id)

    def generate_quiz(
        self,
        document_id: str,
        request: GenerateQuizRequest,
        *,
        current_user_id: str | None = None,
    ) -> QuizSet:
        return self.learning_service.generate_quiz(document_id, request, current_user_id=current_user_id)

    def submit_quiz(
        self,
        document_id: str,
        quiz_id: str,
        request: SubmitQuizRequest,
        *,
        current_user_id: str | None = None,
    ) -> QuizAttempt:
        return self.learning_service.submit_quiz(document_id, quiz_id, request, current_user_id=current_user_id)

    def list_quiz_attempts(
        self,
        document_id: str,
        quiz_id: str,
        *,
        current_user_id: str | None = None,
    ) -> list[QuizAttempt]:
        return self.learning_service.list_quiz_attempts(document_id, quiz_id, current_user_id=current_user_id)

    def list_quizzes(
        self,
        document_id: str,
        *,
        current_user_id: str | None = None,
    ) -> QuizListResponse:
        return self.learning_service.list_quizzes(document_id, current_user_id=current_user_id)

    def get_quiz(
        self,
        document_id: str,
        quiz_id: str,
        *,
        current_user_id: str | None = None,
    ) -> QuizSet:
        return self.learning_service.get_quiz(document_id, quiz_id, current_user_id=current_user_id)

    def get_quiz_provider_status(self) -> dict[str, object]:
        return self.learning_service.get_quiz_provider_status()
