
from __future__ import annotations

import json
import os
from pathlib import Path
from threading import RLock
from typing import Any, Iterable

import numpy as np

from .vector_metadata import VectorMetadata


class VectorStore:
    """
    Persistent local vector store based on NumPy and JSON.

    Vectors are stored in a NumPy file and document metadata
    is stored separately in JSON.
    """

    def __init__(
        self,
        storage_path: str | Path,
        dimension: int | None = None,
    ):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        if dimension is not None:
            if isinstance(dimension, bool) or not isinstance(dimension, int):
                raise TypeError("dimension must be an integer or None.")
            if dimension < 1:
                raise ValueError("dimension must be positive.")

        self.dimension = dimension
        self._vectors: dict[str, np.ndarray] = {}
        self._metadata: dict[str, VectorMetadata] = {}
        self._lock = RLock()

        self._vectors_file = self.storage_path / "vectors.npy"
        self._metadata_file = self.storage_path / "metadata.json"

        self._load()

    def _validate_vector(self, vector: Any) -> np.ndarray:
        try:
            result = np.asarray(vector, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("vector must contain numeric values.") from exc

        if result.ndim != 1:
            raise ValueError("vector must be one-dimensional.")

        if result.size == 0:
            raise ValueError("vector cannot be empty.")

        if not np.isfinite(result).all():
            raise ValueError("vector contains NaN or infinite values.")

        if np.linalg.norm(result) == 0:
            raise ValueError("zero vectors are not allowed.")

        if self.dimension is not None and result.size != self.dimension:
            raise ValueError(
                f"Expected dimension {self.dimension}, got {result.size}."
            )

        return result

    def add(
        self,
        vector: Any,
        text: str,
        metadata: dict[str, Any] | None = None,
        vector_id: str | None = None,
    ) -> str:
        """Add one vector and its document metadata."""

        with self._lock:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("text must be a non-empty string.")

            if metadata is None:
                metadata = {}

            if not isinstance(metadata, dict):
                raise TypeError("metadata must be a dictionary.")

            validated = self._validate_vector(vector)

            if self.dimension is None:
                self.dimension = int(validated.size)

            if vector_id is None:
                item = VectorMetadata(
                    text=text,
                    metadata=metadata,
                    dimension=int(validated.size),
                )
            else:
                item = VectorMetadata(
                    vector_id=vector_id,
                    text=text,
                    metadata=metadata,
                    dimension=int(validated.size),
                )

            if item.vector_id in self._vectors:
                raise ValueError(
                    f"Vector ID already exists: {item.vector_id}"
                )

            self._vectors[item.vector_id] = validated.copy()
            self._metadata[item.vector_id] = item

            return item.vector_id

    def add_many(
        self,
        vectors: Iterable[Any],
        texts: Iterable[str],
        metadatas: Iterable[dict[str, Any] | None] | None = None,
    ) -> list[str]:
        """Add multiple vectors."""

        vectors_list = list(vectors)
        texts_list = list(texts)

        if len(vectors_list) != len(texts_list):
            raise ValueError("vectors and texts must have equal lengths.")

        if metadatas is None:
            metadata_list = [None] * len(vectors_list)
        else:
            metadata_list = list(metadatas)

        if len(metadata_list) != len(vectors_list):
            raise ValueError("metadatas must match the vector count.")

        # Validate the whole batch before changing the store.
        validated_vectors = [
            self._validate_vector(vector) for vector in vectors_list
        ]

        if validated_vectors:
            batch_dimension = validated_vectors[0].size

            if any(v.size != batch_dimension for v in validated_vectors):
                raise ValueError("All vectors must have equal dimensions.")

            if self.dimension is not None and batch_dimension != self.dimension:
                raise ValueError(
                    f"Expected dimension {self.dimension}, got {batch_dimension}."
                )

        for text in texts_list:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("All texts must be non-empty strings.")

        for metadata in metadata_list:
            if metadata is not None and not isinstance(metadata, dict):
                raise TypeError("Each metadata value must be a dictionary or None.")

        with self._lock:
            if validated_vectors and self.dimension is None:
                self.dimension = int(validated_vectors[0].size)

            ids = []
            for vector, text, metadata in zip(
                validated_vectors, texts_list, metadata_list
            ):
                ids.append(
                    self.add(
                        vector=vector,
                        text=text,
                        metadata=metadata,
                    )
                )

            return ids

    def get(self, vector_id: str) -> dict[str, Any] | None:
        """Retrieve a vector and its metadata by ID."""

        with self._lock:
            if vector_id not in self._vectors:
                return None

            return {
                "id": vector_id,
                "vector": self._vectors[vector_id].copy(),
                "document": self._metadata[vector_id].to_dict(),
            }

    def delete(self, vector_id: str) -> bool:
        """Delete a vector by ID."""

        with self._lock:
            if vector_id not in self._vectors:
                return False

            del self._vectors[vector_id]
            del self._metadata[vector_id]
            return True

    def search(
        self,
        query_vector: Any,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Search stored vectors using cosine similarity."""

        from persian_dataflow.embeddings import SimilarityEngine

        with self._lock:
            if isinstance(top_k, bool) or not isinstance(top_k, int):
                raise TypeError("top_k must be an integer.")

            if top_k < 1:
                raise ValueError("top_k must be positive.")

            if not self._vectors:
                return []

            query = self._validate_vector(query_vector)

            if query.size != self.dimension:
                raise ValueError("Query dimension does not match store dimension.")

            ids = list(self._vectors.keys())
            matrix = np.stack([self._vectors[item] for item in ids])

            matches = SimilarityEngine.search(
                query_vector=query,
                document_vectors=matrix,
                top_k=top_k,
                min_score=min_score,
            )

            results = []

            for match in matches:
                vector_id = ids[match["index"]]
                results.append({
                    "id": vector_id,
                    "score": match["score"],
                    "text": self._metadata[vector_id].text,
                    "metadata": self._metadata[vector_id].metadata.copy(),
                })

            return results

    def save(self) -> None:
        """Persist vectors and metadata using atomic file replacement."""

        with self._lock:
            ids = list(self._vectors.keys())

            if ids:
                matrix = np.stack([self._vectors[item] for item in ids])
            else:
                matrix = np.empty(
                    (0, self.dimension or 0),
                    dtype=np.float32,
                )

            metadata = [
                self._metadata[item].to_dict() for item in ids
            ]

            vector_temp = self._vectors_file.with_name(
                self._vectors_file.name + ".tmp"
            )
            metadata_temp = self._metadata_file.with_name(
                self._metadata_file.name + ".tmp"
            )

            try:
                with open(vector_temp, "wb") as file:
                    np.save(file, matrix, allow_pickle=False)
                    file.flush()
                    os.fsync(file.fileno())

                with open(metadata_temp, "w", encoding="utf-8") as file:
                    json.dump(
                        {
                            "dimension": self.dimension,
                            "items": metadata,
                        },
                        file,
                        ensure_ascii=False,
                        indent=2,
                    )
                    file.flush()
                    os.fsync(file.fileno())

                os.replace(vector_temp, self._vectors_file)
                os.replace(metadata_temp, self._metadata_file)

            finally:
                for path in (vector_temp, metadata_temp):
                    if path.exists():
                        path.unlink()

    def _load(self) -> None:
        """Load previously saved vectors and metadata."""

        if not self._vectors_file.exists() and not self._metadata_file.exists():
            return

        if not self._vectors_file.exists() or not self._metadata_file.exists():
            raise ValueError("Vector store files are incomplete.")

        with open(self._metadata_file, "r", encoding="utf-8") as file:
            payload = json.load(file)

        stored_dimension = payload.get("dimension")
        if stored_dimension is not None:
            if isinstance(stored_dimension, bool) or not isinstance(
                stored_dimension, int
            ):
                raise ValueError("Invalid stored vector dimension.")
            if stored_dimension < 1:
                raise ValueError("Invalid stored vector dimension.")

        if (
            self.dimension is not None
            and stored_dimension is not None
            and self.dimension != stored_dimension
        ):
            raise ValueError("Configured dimension does not match stored dimension.")

        matrix = np.load(self._vectors_file, allow_pickle=False)

        if matrix.ndim != 2:
            raise ValueError("Stored vectors must be a 2D matrix.")

        if not np.isfinite(matrix).all():
            raise ValueError("Stored vectors contain invalid values.")

        items = payload.get("items")
        if not isinstance(items, list):
            raise ValueError("Invalid metadata items.")

        if matrix.shape[0] != len(items):
            raise ValueError("Vector and metadata counts do not match.")

        if stored_dimension is not None and matrix.shape[1] != stored_dimension:
            raise ValueError("Stored vector dimension is inconsistent.")

        if stored_dimension is None and matrix.shape[0] > 0:
            raise ValueError("Non-empty store must have a dimension.")

        loaded_vectors = {}
        loaded_metadata = {}

        for vector, item_data in zip(matrix, items):
            item = VectorMetadata.from_dict(item_data)

            if item.vector_id in loaded_vectors:
                raise ValueError("Duplicate vector IDs in stored metadata.")

            if item.dimension != matrix.shape[1]:
                raise ValueError("Metadata dimension does not match vector.")

            if not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
                raise ValueError("Stored vector is invalid.")

            loaded_vectors[item.vector_id] = vector.astype(
                np.float32, copy=True
            )
            loaded_metadata[item.vector_id] = item

        self.dimension = stored_dimension
        self._vectors = loaded_vectors
        self._metadata = loaded_metadata

    @property
    def count(self) -> int:
        return len(self._vectors)

    def clear(self) -> None:
        """Remove all stored vectors."""

        with self._lock:
            self._vectors.clear()
            self._metadata.clear()

    def __len__(self) -> int:
        return self.count
