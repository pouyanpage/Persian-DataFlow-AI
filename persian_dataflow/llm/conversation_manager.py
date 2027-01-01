
from __future__ import annotations

from copy import deepcopy
from uuid import uuid4

from persian_dataflow.llm.llm_manager import LLMManager


class LLMConversationManager:
    """Manage conversation sessions and generate context-aware responses."""

    def __init__(self, max_history_messages: int = 20) -> None:
        if isinstance(max_history_messages, bool) or not isinstance(
            max_history_messages, int
        ):
            raise TypeError("max_history_messages must be an integer.")

        if max_history_messages <= 0:
            raise ValueError("max_history_messages must be greater than zero.")

        self.max_history_messages = max_history_messages
        self._sessions: dict[str, list[dict[str, str]]] = {}

    def create_session(self) -> str:
        """Create a new conversation session."""
        session_id = str(uuid4())
        self._sessions[session_id] = []
        return session_id

    def _validate_session(self, session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        if session_id not in self._sessions:
            raise KeyError(f"Session '{session_id}' was not found.")

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> None:
        """Add a user or assistant message to a session."""
        self._validate_session(session_id)

        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'.")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string.")

        history = self._sessions[session_id]
        history.append({"role": role, "content": content})

        if len(history) > self.max_history_messages:
            del history[:-self.max_history_messages]

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        """Return a copy of a session's conversation history."""
        self._validate_session(session_id)
        return deepcopy(self._sessions[session_id])

    def build_prompt(
        self,
        session_id: str,
        user_message: str,
    ) -> str:
        """Build a prompt containing previous messages and the new message."""
        self._validate_session(session_id)

        if not isinstance(user_message, str) or not user_message.strip():
            raise ValueError("user_message must be a non-empty string.")

        parts = []

        for message in self._sessions[session_id]:
            label = "User" if message["role"] == "user" else "Assistant"
            parts.append(f"{label}: {message['content']}")

        parts.append(f"User: {user_message}")
        parts.append("Assistant:")

        return "\n".join(parts)

    def chat(
        self,
        llm_manager: LLMManager,
        session_id: str,
        user_message: str,
        system_prompt: str,
    ) -> str:
        """Generate a response while preserving conversation history."""
        self._validate_session(session_id)

        if not isinstance(llm_manager, LLMManager):
            raise TypeError("llm_manager must be an LLMManager instance.")

        prompt = self.build_prompt(session_id, user_message)

        responses = llm_manager.generate(
            user_inputs=[prompt],
            system_prompt=system_prompt,
        )

        response = responses[0]

        self.add_message(session_id, "user", user_message)
        self.add_message(session_id, "assistant", response)

        return response

    def clear_session(self, session_id: str) -> None:
        """Remove all messages from a session without deleting it."""
        self._validate_session(session_id)
        self._sessions[session_id].clear()

    def delete_session(self, session_id: str) -> bool:
        """Delete a conversation session."""
        self._validate_session(session_id)
        del self._sessions[session_id]
        return True

    def session_ids(self) -> list[str]:
        return sorted(self._sessions)

    def __contains__(self, session_id: object) -> bool:
        return isinstance(session_id, str) and session_id in self._sessions

    def __len__(self) -> int:
        return len(self._sessions)
