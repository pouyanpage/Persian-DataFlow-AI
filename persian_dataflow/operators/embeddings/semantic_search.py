
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY
from persian_dataflow.embeddings import SimilarityEngine


@OPERATOR_REGISTRY.register()
class SemanticSearch(OperatorABC):
    """
    Rank DataFrame documents by semantic similarity to a query vector.

    The input DataFrame is preserved and a similarity score column
    is appended to the selected top-k results.
    """

    def __init__(
        self,
        query_vector: Any,
        embedding_column: str = "embedding",
        score_column: str = "similarity_score",
        top_k: int = 5,
        min_score: float | None = None,
    ):
        super().__init__()

        if not isinstance(embedding_column, str) or not embedding_column.strip():
            raise ValueError("embedding_column must be a non-empty string.")

        if not isinstance(score_column, str) or not score_column.strip():
            raise ValueError("score_column must be a non-empty string.")

        if embedding_column == score_column:
            raise ValueError(
                "embedding_column and score_column must be different."
            )

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        if min_score is not None:
            if isinstance(min_score, bool) or not isinstance(
                min_score, (int, float)
            ):
                raise TypeError("min_score must be a number or None.")

            if not np.isfinite(min_score):
                raise ValueError("min_score must be finite.")

            if not -1.0 <= min_score <= 1.0:
                raise ValueError("min_score must be between -1 and 1.")

        self.query_vector = np.asarray(query_vector, dtype=np.float32)

        if self.query_vector.ndim != 1:
            raise ValueError("query_vector must be a one-dimensional vector.")

        if self.query_vector.size == 0:
            raise ValueError("query_vector cannot be empty.")

        if not np.isfinite(self.query_vector).all():
            raise ValueError("query_vector contains NaN or infinite values.")

        if np.linalg.norm(self.query_vector) == 0:
            raise ValueError("query_vector cannot be a zero vector.")

        self.embedding_column = embedding_column
        self.score_column = score_column
        self.top_k = top_k
        self.min_score = min_score

        self.last_report: dict[str, Any] | None = None

    def _prepare_vectors(self, dataframe: pd.DataFrame) -> np.ndarray:
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("SemanticSearch expects a pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Cannot search an empty DataFrame.")

        if self.embedding_column not in dataframe.columns:
            raise ValueError(
                f"Embedding column '{self.embedding_column}' does not exist."
            )

        if self.score_column in dataframe.columns:
            raise ValueError(
                f"Score column '{self.score_column}' already exists."
            )

        try:
            vectors = np.stack(
                dataframe[self.embedding_column].map(
                    lambda value: np.asarray(value, dtype=np.float32)
                ).tolist()
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Embedding column must contain valid, equal-length vectors."
            ) from exc

        if vectors.ndim != 2:
            raise ValueError("Document embeddings must form a 2D matrix.")

        if not np.isfinite(vectors).all():
            raise ValueError("Document embeddings contain NaN or infinite values.")

        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Document embeddings cannot contain zero vectors.")

        if vectors.shape[1] != self.query_vector.shape[0]:
            raise ValueError(
                "Query and document embedding dimensions do not match."
            )

        return vectors

    def run(
        self,
        storage: DataFlowStorage,
        **kwargs,
    ) -> None:
        dataframe = storage.read("dataframe")

        vectors = self._prepare_vectors(dataframe)

        matches = SimilarityEngine.search(
            query_vector=self.query_vector,
            document_vectors=vectors,
            top_k=min(self.top_k, len(dataframe)),
            min_score=self.min_score,
        )

        result = dataframe.iloc[
            [match["index"] for match in matches]
        ].copy(deep=True)

        result[self.score_column] = [
            match["score"] for match in matches
        ]

        storage.write(result)

        self.last_report = {
            "documents_searched": len(dataframe),
            "results_returned": len(result),
            "embedding_dimension": int(vectors.shape[1]),
            "top_k": self.top_k,
            "min_score": self.min_score,
            "score_column": self.score_column,
        }
