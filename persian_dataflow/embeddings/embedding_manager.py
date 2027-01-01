
from typing import List, Optional, Union

import numpy as np

from .embedding_config import EmbeddingConfig


class EmbeddingManager:
    """Manage sentence embedding models and generate text embeddings."""

    def __init__(
        self,
        config: Optional[EmbeddingConfig] = None,
    ):
        self.config = config or EmbeddingConfig()
        self._model = None
        self._device = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> Optional[str]:
        return self._device

    @property
    def model_name(self) -> str:
        return self.config.model_name_or_path

    @property
    def dimension(self) -> Optional[int]:
        if self._model is None:
            return None

        return self._model.get_embedding_dimension()

    def _resolve_device(self) -> str:
        if self.config.device != "auto":
            return self.config.device

        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for automatic device detection."
            ) from exc

        return "cuda" if torch.cuda.is_available() else "cpu"

    def load_model(self):
        """Load the embedding model lazily."""
        if self._model is not None:
            return self

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        model_path = self.config.model_path

        if model_path.exists() and model_path.is_dir():
            model_source = str(model_path.resolve())
        else:
            model_source = self.config.model_name_or_path

        device = self._resolve_device()

        kwargs = {"device": device}

        if self.config.trust_remote_code:
            kwargs["trust_remote_code"] = True

        model = SentenceTransformer(model_source, **kwargs)

        if self.config.max_seq_length is not None:
            model.max_seq_length = self.config.max_seq_length

        self._model = model
        self._device = device

        return self

    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: Optional[int] = None,
        normalize_embeddings: Optional[bool] = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Generate embeddings for one or multiple texts."""

        if isinstance(texts, str):
            texts = [texts]

        if not isinstance(texts, (list, tuple)):
            raise TypeError("texts must be a string or a list of strings.")

        if not texts:
            raise ValueError("texts cannot be empty.")

        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Every item in texts must be a string.")

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty or whitespace-only values.")

        selected_batch_size = batch_size or self.config.batch_size

        if (
            not isinstance(selected_batch_size, int)
            or isinstance(selected_batch_size, bool)
            or selected_batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")

        normalize = (
            self.config.normalize_embeddings
            if normalize_embeddings is None
            else normalize_embeddings
        )

        if not isinstance(normalize, bool):
            raise TypeError("normalize_embeddings must be a boolean.")

        self.load_model()

        embeddings = self._model.encode(
            list(texts),
            batch_size=selected_batch_size,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected a 2D embedding array, got shape {embeddings.shape}."
            )

        if embeddings.shape[0] != len(texts):
            raise ValueError(
                "Embedding count does not match the number of input texts."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("Generated embeddings contain NaN or infinity.")

        return embeddings

    def encode_one(
        self,
        text: str,
        normalize_embeddings: Optional[bool] = None,
    ) -> np.ndarray:
        """Generate an embedding for a single text."""
        embeddings = self.encode(
            text,
            normalize_embeddings=normalize_embeddings,
        )
        return embeddings[0]

    def cleanup(self):
        """Release model resources."""
        if self._model is None:
            return

        self._model = None
        self._device = None

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def __enter__(self):
        return self.load_model()

    def __exit__(self, exc_type, exc_value, traceback):
        self.cleanup()
        return False
