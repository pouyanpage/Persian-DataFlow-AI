
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class DatasetMetadata:
    """Metadata model for a Persian DataFlow dataset."""

    name: str
    description: str = ""
    dataset_id: str = field(default_factory=lambda: str(uuid4()))
    version: str = "1.0.0"
    data_type: str = "raw"
    storage_format: str | None = None
    storage_path: str | None = None
    row_count: int | None = None
    column_count: int | None = None
    columns: list[str] = field(default_factory=list)
    schema: dict[str, str] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    custom_metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Dataset name must be a non-empty string.")

        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise ValueError("dataset_id must be a non-empty string.")

        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("version must be a non-empty string.")

        if self.data_type not in ("raw", "processed"):
            raise ValueError("data_type must be 'raw' or 'processed'.")

        for field_name in ("row_count", "column_count"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(f"{field_name} must be a non-negative integer or None.")

        if not isinstance(self.columns, list):
            raise TypeError("columns must be a list.")

        if not all(isinstance(column, str) for column in self.columns):
            raise TypeError("All column names must be strings.")

        if not isinstance(self.schema, dict):
            raise TypeError("schema must be a dictionary.")

        if not isinstance(self.tags, list):
            raise TypeError("tags must be a list.")

        if not all(isinstance(tag, str) for tag in self.tags):
            raise TypeError("All tags must be strings.")

        if not isinstance(self.custom_metadata, dict):
            raise TypeError("custom_metadata must be a dictionary.")

        if self.column_count is not None and self.columns:
            if self.column_count != len(self.columns):
                raise ValueError(
                    "column_count must match the number of column names."
                )

    @classmethod
    def from_dataframe(
        cls,
        dataframe: Any,
        name: str,
        **metadata,
    ) -> "DatasetMetadata":
        """Create metadata from a pandas-like DataFrame."""

        if not hasattr(dataframe, "columns") or not hasattr(dataframe, "dtypes"):
            raise TypeError("dataframe must provide columns and dtypes.")

        columns = [str(column) for column in dataframe.columns]
        schema = {
            str(column): str(dtype)
            for column, dtype in dataframe.dtypes.items()
        }

        return cls(
            name=name,
            row_count=len(dataframe),
            column_count=len(columns),
            columns=columns,
            schema=schema,
            **metadata,
        )

    def update(self, **changes) -> None:
        """Update metadata fields and refresh updated_at."""

        protected = {"dataset_id", "created_at"}
        invalid = protected.intersection(changes)

        if invalid:
            raise ValueError(
                f"Cannot update protected fields: {', '.join(sorted(invalid))}."
            )

        valid_fields = set(self.__dataclass_fields__)
        unknown = set(changes) - valid_fields

        if unknown:
            raise ValueError(
                f"Unknown metadata fields: {', '.join(sorted(unknown))}."
            )

        previous = {
            key: getattr(self, key)
            for key in changes
        }

        try:
            for key, value in changes.items():
                setattr(self, key, value)

            self.updated_at = _utc_now()
            self.validate()
        except Exception:
            for key, value in previous.items():
                setattr(self, key, value)
            raise

    def to_dict(self) -> dict[str, Any]:
        """Convert metadata to a serializable dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetMetadata":
        """Create metadata from a dictionary."""

        if not isinstance(data, dict):
            raise TypeError("Metadata input must be a dictionary.")

        return cls(**data)
