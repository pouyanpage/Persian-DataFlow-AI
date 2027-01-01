
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


@dataclass
class VectorMetadata:
    """
    Metadata associated with a stored document embedding.
    """

    text: str
    vector_id: str = field(default_factory=lambda: str(uuid4()))
    metadata: dict[str, Any] = field(default_factory=dict)
    dimension: int | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self):
        if not isinstance(self.text, str):
            raise TypeError("text must be a string.")

        if not self.text.strip():
            raise ValueError("text cannot be empty.")

        if not isinstance(self.vector_id, str) or not self.vector_id.strip():
            raise ValueError("vector_id must be a non-empty string.")

        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary.")

        if self.dimension is not None:
            if isinstance(self.dimension, bool) or not isinstance(
                self.dimension, int
            ):
                raise TypeError("dimension must be an integer or None.")

            if self.dimension < 1:
                raise ValueError("dimension must be positive.")

        if not isinstance(self.created_at, str) or not self.created_at.strip():
            raise ValueError("created_at must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "vector_id": self.vector_id,
            "text": self.text,
            "metadata": self.metadata.copy(),
            "dimension": self.dimension,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VectorMetadata:
        if not isinstance(data, dict):
            raise TypeError("data must be a dictionary.")

        required = {"vector_id", "text", "metadata", "dimension", "created_at"}

        missing = required - data.keys()

        if missing:
            raise ValueError(
                f"Missing required fields: {sorted(missing)}"
            )

        return cls(
            vector_id=data["vector_id"],
            text=data["text"],
            metadata=data["metadata"],
            dimension=data["dimension"],
            created_at=data["created_at"],
        )