
import json
import os
import tempfile
from pathlib import Path

from .dataset_metadata import DatasetMetadata


class DatasetManager:
    """Manage dataset metadata and its persistence."""

    def __init__(self, metadata_dir="./datasets/metadata"):
        self.metadata_dir = Path(metadata_dir)
        self.metadata_file = self.metadata_dir / "datasets.json"
        self._datasets = {}

        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self):
        """Load dataset metadata from the JSON index."""

        if not self.metadata_file.exists():
            return

        try:
            with self.metadata_file.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(
                f"Could not load dataset metadata: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ValueError("Dataset metadata index must be a dictionary.")

        loaded = {}

        for dataset_id, metadata_dict in data.items():
            if not isinstance(metadata_dict, dict):
                raise ValueError(
                    f"Invalid metadata for dataset '{dataset_id}'."
                )

            metadata = DatasetMetadata.from_dict(metadata_dict)

            if metadata.dataset_id != dataset_id:
                raise ValueError(
                    f"Dataset ID mismatch for '{dataset_id}'."
                )

            loaded[dataset_id] = metadata

        self._datasets = loaded

    def _save(self):
        """Atomically persist all dataset metadata."""

        data = {
            dataset_id: metadata.to_dict()
            for dataset_id, metadata in self._datasets.items()
        }

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".tmp",
                prefix="datasets_",
                dir=self.metadata_dir,
                delete=False,
            ) as file:
                temp_path = Path(file.name)
                json.dump(
                    data,
                    file,
                    ensure_ascii=False,
                    indent=4,
                )

            os.replace(temp_path, self.metadata_file)

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    def register(self, metadata):
        """Register a new dataset."""

        if not isinstance(metadata, DatasetMetadata):
            raise TypeError("metadata must be a DatasetMetadata instance.")

        metadata.validate()

        if metadata.dataset_id in self._datasets:
            raise ValueError(
                f"Dataset '{metadata.dataset_id}' is already registered."
            )

        self._datasets[metadata.dataset_id] = metadata

        try:
            self._save()
        except Exception:
            del self._datasets[metadata.dataset_id]
            raise

        return metadata.dataset_id

    def get(self, dataset_id):
        """Retrieve a dataset by its ID."""

        metadata = self._datasets.get(dataset_id)

        if metadata is None:
            raise KeyError(f"Dataset '{dataset_id}' was not found.")

        return DatasetMetadata.from_dict(metadata.to_dict())

    def list(self, data_type=None):
        """List registered datasets."""

        if data_type is not None and data_type not in ("raw", "processed"):
            raise ValueError(
                "data_type must be 'raw', 'processed', or None."
            )

        datasets = [
            DatasetMetadata.from_dict(metadata.to_dict())
            for metadata in self._datasets.values()
            if data_type is None or metadata.data_type == data_type
        ]

        return datasets

    def update(self, dataset_id, **changes):
        """Update an existing dataset's metadata."""

        if dataset_id not in self._datasets:
            raise KeyError(f"Dataset '{dataset_id}' was not found.")

        metadata = self._datasets[dataset_id]
        previous = DatasetMetadata.from_dict(metadata.to_dict())

        metadata.update(**changes)

        try:
            self._save()
        except Exception:
            self._datasets[dataset_id] = previous
            raise

        return DatasetMetadata.from_dict(metadata.to_dict())

    def delete(self, dataset_id):
        """Remove a dataset from the metadata registry."""

        if dataset_id not in self._datasets:
            return False

        metadata = self._datasets.pop(dataset_id)

        try:
            self._save()
        except Exception:
            self._datasets[dataset_id] = metadata
            raise

        return True

    def __len__(self):
        return len(self._datasets)
