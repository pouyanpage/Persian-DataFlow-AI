
from __future__ import annotations

from typing import Any, Iterable

from ..embeddings.embedding_manager import EmbeddingManager
from .vector_store import VectorStore


class VectorRetriever:
    """
    High-level Persian document retriever.

    Connects EmbeddingManager to VectorStore and provides
    document insertion and semantic retrieval.
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        vector_store: VectorStore,
    ) -> None:
        if not isinstance(embedding_manager, EmbeddingManager):
            raise TypeError("embedding_manager must be an EmbeddingManager instance")

        if not isinstance(vector_store, VectorStore):
            raise TypeError("vector_store must be a VectorStore instance")

        self.embedding_manager = embedding_manager
        self.vector_store = vector_store

    def add_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Embed and store a single document."""

        self._validate_text(text)

        vector = self.embedding_manager.encode_one(
            text,
            normalize_embeddings=True,
        )

        return self.vector_store.add(
            vector=vector,
            text=text,
            metadata=metadata,
        )

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Iterable[dict[str, Any] | None] | None = None,
    ) -> list[str]:
        """Embed and store multiple documents."""

        texts = list(texts)

        if not texts:
            raise ValueError("texts cannot be empty")

        for text in texts:
            self._validate_text(text)

        if metadatas is None:
            metadata_list = [None] * len(texts)
        else:
            metadata_list = list(metadatas)

            if len(metadata_list) != len(texts):
                raise ValueError(
                    "texts and metadatas must have the same length"
                )

        for metadata in metadata_list:
            if metadata is not None and not isinstance(metadata, dict):
                raise TypeError("Each metadata must be a dictionary or None")

        vectors = self.embedding_manager.encode(
            texts,
            normalize_embeddings=True,
        )

        return self.vector_store.add_many(
            vectors=vectors,
            texts=texts,
            metadatas=metadata_list,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the most semantically similar documents."""

        self._validate_text(query)

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        query_vector = self.embedding_manager.encode_one(
            query,
            normalize_embeddings=True,
        )

        return self.vector_store.search(
            query_vector=query_vector,
            top_k=top_k,
            min_score=min_score,
        )

    def save(self) -> None:
        """Persist the vector store to disk."""
        self.vector_store.save()

    @staticmethod
    def _validate_text(text: str) -> None:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if not text.strip():
            raise ValueError("text cannot be empty or whitespace")

    def cleanup(self) -> None:
        """Release embedding model resources."""
        self.embedding_manager.cleanup()
