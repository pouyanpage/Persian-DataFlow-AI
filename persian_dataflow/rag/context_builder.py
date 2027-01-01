
from __future__ import annotations

from typing import Any, Sequence


class ContextBuilder:
    """
    Build a structured context from retrieved documents.
    """

    def __init__(
        self,
        context_separator: str = "\n\n",
    ) -> None:
        if not isinstance(context_separator, str) or not context_separator:
            raise ValueError(
                "context_separator must be a non-empty string."
            )

        self.context_separator = context_separator

    def build(
        self,
        documents: Sequence[dict[str, Any]],
    ) -> str:
        """
        Convert retrieved documents into an LLM-ready context.
        """

        if not isinstance(documents, (list, tuple)):
            raise TypeError(
                "documents must be a list or tuple."
            )

        if not documents:
            return ""

        sections: list[str] = []

        for index, document in enumerate(documents, start=1):
            if not isinstance(document, dict):
                raise TypeError(
                    f"Document at index {index - 1} must be a dictionary."
                )

            text = document.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Document at index {index - 1} has invalid text."
                )

            score = document.get("score")

            if score is not None:
                if isinstance(score, bool) or not isinstance(
                    score, (int, float)
                ):
                    raise TypeError(
                        f"Document at index {index - 1} has invalid score."
                    )

                if not 0.0 <= score <= 1.0:
                    raise ValueError(
                        f"Document at index {index - 1} has invalid score."
                    )

            metadata = document.get("metadata", {})

            if not isinstance(metadata, dict):
                raise TypeError(
                    f"Document at index {index - 1} has invalid metadata."
                )

            section = f"[سند {index}]\n{text.strip()}"

            if score is not None:
                section += f"\nامتیاز ارتباط: {score:.4f}"

            sections.append(section)

        return self.context_separator.join(sections)

    def build_user_prompt(
        self,
        question: str,
        context: str,
    ) -> str:
        """
        Combine the user's question with retrieved context.
        """

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                "question must be a non-empty string."
            )

        if not isinstance(context, str):
            raise TypeError("context must be a string.")

        return (
            "اسناد بازیابی‌شده:\n"
            f"{context or 'هیچ سند مرتبطی پیدا نشد.'}\n\n"
            "پرسش کاربر:\n"
            f"{question.strip()}\n\n"
            "پاسخ را فقط بر اساس اسناد بالا ارائه کن."
        )
