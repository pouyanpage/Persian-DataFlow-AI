
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY
from persian_dataflow.embeddings import EmbeddingConfig, EmbeddingManager


@OPERATOR_REGISTRY.register()
class TextEmbedding(OperatorABC):
    """
    Generate semantic embeddings for text values in a DataFrame.

    The input DataFrame is preserved and an embedding column is appended.
    """

    def __init__(
        self,
        text_column: str,
        embedding_column: str = "embedding",
        model_name: str = "models/yalda-embedding",
        batch_size: int = 16,
        device: str = "auto",
        normalize_embeddings: bool = True,
        max_seq_length: int | None = 512,
        trust_remote_code: bool = False,
    ):
        super().__init__()

        if not isinstance(text_column, str) or not text_column.strip():
            raise ValueError("text_column must be a non-empty string.")

        if (
            not isinstance(embedding_column, str)
            or not embedding_column.strip()
        ):
            raise ValueError("embedding_column must be a non-empty string.")

        if text_column == embedding_column:
            raise ValueError(
                "text_column and embedding_column must be different."
            )

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer.")

        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu' or 'cuda'.")

        if not isinstance(normalize_embeddings, bool):
            raise TypeError("normalize_embeddings must be a boolean.")

        if not isinstance(trust_remote_code, bool):
            raise TypeError("trust_remote_code must be a boolean.")

        self.text_column = text_column
        self.embedding_column = embedding_column
        self.model_name = model_name
        self.batch_size = batch_size

        self.embedding_config = EmbeddingConfig(
            model_name_or_path=model_name,
            device=device,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
            max_seq_length=max_seq_length,
            trust_remote_code=trust_remote_code,
        )

        self.embedding_manager = EmbeddingManager(self.embedding_config)

        self.last_report: dict[str, Any] | None = None

    def _prepare_texts(self, dataframe: pd.DataFrame) -> list[str]:
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("TextEmbedding expects a pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Cannot generate embeddings for an empty DataFrame.")

        if self.text_column not in dataframe.columns:
            raise ValueError(
                f"Text column '{self.text_column}' does not exist."
            )

        if self.embedding_column in dataframe.columns:
            raise ValueError(
                f"Embedding column '{self.embedding_column}' already exists."
            )

        values = dataframe[self.text_column]

        if values.isna().any():
            raise ValueError(
                f"Text column '{self.text_column}' contains missing values."
            )

        if not values.map(lambda value: isinstance(value, str)).all():
            raise TypeError(
                f"All values in '{self.text_column}' must be strings."
            )

        if values.map(lambda value: not value.strip()).any():
            raise ValueError(
                f"Text column '{self.text_column}' contains empty strings."
            )

        return values.tolist()

    def run(
        self,
        storage: DataFlowStorage,
        **kwargs,
    ) -> None:
        dataframe = storage.read("dataframe")

        texts = self._prepare_texts(dataframe)

        embeddings = self.embedding_manager.encode(
            texts,
            batch_size=self.batch_size,
        )

        if embeddings.shape[0] != len(dataframe):
            raise ValueError(
                "Generated embedding count does not match DataFrame rows."
            )

        result = dataframe.copy(deep=True)

        result[self.embedding_column] = [
            vector.tolist() for vector in embeddings
        ]

        storage.write(result)

        self.last_report = {
            "model_name": self.model_name,
            "rows_embedded": len(result),
            "text_column": self.text_column,
            "embedding_column": self.embedding_column,
            "embedding_dimension": int(embeddings.shape[1]),
            "batch_size": self.batch_size,
            "device": self.embedding_manager.device,
            "normalized": self.embedding_config.normalize_embeddings,
        }

    def cleanup(self):
        """Release the embedding model resources."""
        self.embedding_manager.cleanup()
