
from typing import Optional, Union

import numpy as np


class SimilarityEngine:
    """Calculate semantic similarity and rank embedding vectors."""

    @staticmethod
    def _validate_vectors(
        vectors: Union[np.ndarray, list],
        name: str = "vectors",
    ) -> np.ndarray:
        try:
            array = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric values.") from exc

        if array.ndim != 2:
            raise ValueError(f"{name} must be a 2D array.")

        if array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError(f"{name} cannot be empty.")

        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or infinity.")

        return array

    @staticmethod
    def _validate_vector(
        vector: Union[np.ndarray, list],
        name: str = "vector",
    ) -> np.ndarray:
        try:
            array = np.asarray(vector, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric values.") from exc

        if array.ndim != 1:
            raise ValueError(f"{name} must be a 1D array.")

        if array.size == 0:
            raise ValueError(f"{name} cannot be empty.")

        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or infinity.")

        return array

    @staticmethod
    def cosine_similarity(
        vector_a: Union[np.ndarray, list],
        vector_b: Union[np.ndarray, list],
    ) -> float:
        """Calculate cosine similarity between two vectors."""
        a = SimilarityEngine._validate_vector(vector_a, "vector_a")
        b = SimilarityEngine._validate_vector(vector_b, "vector_b")

        if a.shape[0] != b.shape[0]:
            raise ValueError("Vectors must have the same dimension.")

        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            raise ValueError("Cosine similarity is undefined for zero vectors.")

        similarity = np.dot(a, b) / (norm_a * norm_b)

        return float(np.clip(similarity, -1.0, 1.0))

    @staticmethod
    def similarity_matrix(
        vectors_a: Union[np.ndarray, list],
        vectors_b: Optional[Union[np.ndarray, list]] = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """Calculate pairwise cosine similarity between two collections."""
        a = SimilarityEngine._validate_vectors(vectors_a, "vectors_a")
        b = (
            a
            if vectors_b is None
            else SimilarityEngine._validate_vectors(vectors_b, "vectors_b")
        )

        if a.shape[1] != b.shape[1]:
            raise ValueError("Embedding dimensions must match.")

        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a boolean.")

        if normalize:
            norms_a = np.linalg.norm(a, axis=1, keepdims=True)
            norms_b = np.linalg.norm(b, axis=1, keepdims=True)

            if np.any(norms_a == 0) or np.any(norms_b == 0):
                raise ValueError("Zero vectors cannot be normalized.")

            a = a / norms_a
            b = b / norms_b

        return np.clip(a @ b.T, -1.0, 1.0)

    @staticmethod
    def search(
        query_vector: Union[np.ndarray, list],
        document_vectors: Union[np.ndarray, list],
        top_k: int = 5,
        min_score: Optional[float] = None,
    ) -> list:
        """Rank documents by cosine similarity to a query vector."""
        query = SimilarityEngine._validate_vector(
            query_vector, "query_vector"
        )
        documents = SimilarityEngine._validate_vectors(
            document_vectors, "document_vectors"
        )

        if query.shape[0] != documents.shape[1]:
            raise ValueError("Query and document dimensions must match.")

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if min_score is not None:
            if not isinstance(min_score, (int, float)):
                raise TypeError("min_score must be numeric or None.")
            if not -1.0 <= min_score <= 1.0:
                raise ValueError("min_score must be between -1 and 1.")

        query_norm = np.linalg.norm(query)
        document_norms = np.linalg.norm(documents, axis=1)

        if query_norm == 0 or np.any(document_norms == 0):
            raise ValueError("Cosine similarity is undefined for zero vectors.")

        normalized_query = query / query_norm
        normalized_documents = documents / document_norms[:, np.newaxis]

        scores = normalized_documents @ normalized_query

        ranked_indices = np.argsort(-scores, kind="stable")

        results = []

        for index in ranked_indices:
            score = float(np.clip(scores[index], -1.0, 1.0))

            if min_score is not None and score < min_score:
                continue

            results.append({
                "index": int(index),
                "score": score,
            })

            if len(results) == top_k:
                break

        return results
