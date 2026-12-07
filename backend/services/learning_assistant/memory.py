"""Document-scoped conversation memory windowing and compact summary management."""

from backend.schemas.learning import ChatMessage, LearningConversation


class ConversationMemoryManager:
    """Maintains a bounded recent message window and compact summary without overriding source evidence."""

    def __init__(self, *, window_size: int = 6) -> None:
        self.window_size = max(2, window_size)

    def get_recent_window(self, conversation: LearningConversation) -> list[ChatMessage]:
        """Return only the most recent window_size messages."""
        if len(conversation.messages) <= self.window_size:
            return list(conversation.messages)
        return list(conversation.messages[-self.window_size :])

    def refresh_summary_if_needed(self, conversation: LearningConversation) -> None:
        """Compact older messages outside the recent window into a concise memory note."""
        if len(conversation.messages) <= self.window_size:
            return
        older = conversation.messages[: -self.window_size]
        snippets: list[str] = []
        for msg in older[-6:]:
            role = "Student" if msg.role == "user" else "Assistant"
            short = " ".join(msg.content.split())[:140]
            snippets.append(f"{role}: {short}")
        conversation.summary_memory = " | ".join(snippets)
