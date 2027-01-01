
from __future__ import annotations

from typing import Any


class ResponseHandler:
    """Validate, normalize, and structure LLM responses."""

    def __init__(
        self,
        strip_whitespace: bool = True,
        allow_empty: bool = False,
    ) -> None:
        if not isinstance(strip_whitespace, bool):
            raise TypeError("strip_whitespace must be a boolean.")

        if not isinstance(allow_empty, bool):
            raise TypeError("allow_empty must be a boolean.")

        self.strip_whitespace = strip_whitespace
        self.allow_empty = allow_empty

    def clean(self, response: str) -> str:
        """Validate and clean a single LLM response."""

        if not isinstance(response, str):
            raise TypeError("Response must be a string.")

        cleaned = response.strip() if self.strip_whitespace else response

        if not self.allow_empty and not cleaned.strip():
            raise ValueError("Response cannot be empty.")

        return cleaned

    def clean_many(self, responses: list[str]) -> list[str]:
        """Validate and clean multiple LLM responses."""

        if not isinstance(responses, list):
            raise TypeError("responses must be a list of strings.")

        return [self.clean(response) for response in responses]

    def to_records(
        self,
        responses: list[str],
        column_name: str = "response",
    ) -> list[dict[str, str]]:
        """Convert responses into a list of dictionary records."""

        if not isinstance(column_name, str) or not column_name.strip():
            raise ValueError("column_name must be a non-empty string.")

        cleaned = self.clean_many(responses)

        return [
            {column_name: response}
            for response in cleaned
        ]

    def to_dict(
        self,
        response: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Convert a response into a structured dictionary."""

        cleaned = self.clean(response)

        if metadata is None:
            metadata = {}

        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary.")

        return {
            "response": cleaned,
            "metadata": metadata.copy(),
        }

    def process(
        self,
        response: str | list[str],
    ) -> str | list[str]:
        """Automatically process a single response or a response list."""

        if isinstance(response, str):
            return self.clean(response)

        if isinstance(response, list):
            return self.clean_many(response)

        raise TypeError(
            "response must be a string or a list of strings."
        )
