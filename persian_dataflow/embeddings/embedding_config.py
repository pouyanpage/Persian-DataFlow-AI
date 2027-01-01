
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for Persian DataFlow embedding models."""

    model_name_or_path: str = "models/yalda-embedding"
    device: str = "auto"
    batch_size: int = 16
    normalize_embeddings: bool = True
    max_seq_length: Optional[int] = 512
    trust_remote_code: bool = False

    def __post_init__(self):
        if not isinstance(self.model_name_or_path, str):
            raise TypeError("model_name_or_path must be a string.")

        if not self.model_name_or_path.strip():
            raise ValueError("model_name_or_path cannot be empty.")

        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")

        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool):
            raise TypeError("batch_size must be an integer.")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        if not isinstance(self.normalize_embeddings, bool):
            raise TypeError("normalize_embeddings must be a boolean.")

        if self.max_seq_length is not None:
            if not isinstance(self.max_seq_length, int) or isinstance(
                self.max_seq_length, bool
            ):
                raise TypeError("max_seq_length must be an integer or None.")

            if self.max_seq_length <= 0:
                raise ValueError("max_seq_length must be greater than zero.")

        if not isinstance(self.trust_remote_code, bool):
            raise TypeError("trust_remote_code must be a boolean.")

    @property
    def model_path(self) -> Path:
        return Path(self.model_name_or_path).expanduser()

    def to_dict(self) -> dict:
        return {
            "model_name_or_path": self.model_name_or_path,
            "device": self.device,
            "batch_size": self.batch_size,
            "normalize_embeddings": self.normalize_embeddings,
            "max_seq_length": self.max_seq_length,
            "trust_remote_code": self.trust_remote_code,
        }
