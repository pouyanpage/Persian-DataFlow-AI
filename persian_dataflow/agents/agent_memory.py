
from __future__ import annotations

from typing import Any


class AgentMemory:
    """
    Manage conversation history for Persian DataFlow agents.
    """

    def __init__(self, max_messages: int = 20) -> None:
        if not isinstance(max_messages, int) or isinstance(max_messages, bool):
            raise TypeError("max_messages must be an integer.")

        if max_messages < 2:
            raise ValueError("max_messages must be at least 2.")

        self.max_messages = max_messages
        self._messages: list[dict[str, str]] = []

    def add_message(self, role: str, content: str) -> None:
        """Add a message to conversation history."""

        if role not in {"user", "assistant", "system"}:
            raise ValueError("Unsupported message role.")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content must be a non-empty string.")

        self._messages.append({
            "role": role,
            "content": content.strip(),
        })

        self._trim()

    def add_exchange(self, user_message: str, assistant_message: str) -> None:
        """Add a complete user-assistant exchange."""

        if not isinstance(user_message, str) or not user_message.strip():
            raise ValueError("user_message must be a non-empty string.")

        if not isinstance(assistant_message, str) or not assistant_message.strip():
            raise ValueError("assistant_message must be a non-empty string.")

        self.add_message("user", user_message)
        self.add_message("assistant", assistant_message)

    def get_messages(self) -> list[dict[str, str]]:
        """Return a copy of conversation history."""

        return [message.copy() for message in self._messages]

    def get_context(self) -> str:
        """Return conversation history as formatted text."""

        return "\n".join(
            f"{message['role']}: {message['content']}"
            for message in self._messages
        )

    def clear(self) -> None:
        """Clear conversation history."""

        self._messages.clear()

    def _trim(self) -> None:
        """Keep only the latest messages."""

        if len(self._messages) > self.max_messages:
            self._messages = self._messages[-self.max_messages:]

    def __len__(self) -> int:
        return len(self._messages)

    def __bool__(self) -> bool:
        return bool(self._messages)
