
import copy
import os
from typing import Any, Optional

import pandas as pd

from dataflow.utils.storage import DataFlowStorage, FileStorage

from .dataset_metadata import DatasetMetadata
from .dataset_manager import DatasetManager
from .version_manager import VersionManager


class DatasetStorage(DataFlowStorage):
    """
    Adapter between Persian DataFlow dataset management and
    the upstream DataFlow FileStorage.

    DatasetStorage delegates actual file operations to FileStorage
    and coordinates metadata persistence and dataset versioning.
    """

    def __init__(
        self,
        storage: FileStorage,
        metadata: DatasetMetadata,
        dataset_manager: DatasetManager,
        version_manager: Optional[VersionManager] = None,
    ):
        super().__init__()

        if not isinstance(storage, FileStorage):
            raise TypeError("storage must be an instance of FileStorage.")

        if not isinstance(metadata, DatasetMetadata):
            raise TypeError("metadata must be an instance of DatasetMetadata.")

        if not isinstance(dataset_manager, DatasetManager):
            raise TypeError(
                "dataset_manager must be an instance of DatasetManager."
            )

        if version_manager is not None and not isinstance(
            version_manager, VersionManager
        ):
            raise TypeError(
                "version_manager must be an instance of VersionManager."
            )

        # Verify that the dataset is already registered.
        registered_metadata = dataset_manager.get(metadata.dataset_id)

        self._storage = storage
        self.dataset_manager = dataset_manager
        self.version_manager = version_manager

        # Shared state keeps metadata synchronized across stepped copies.
        self._state = {"metadata": registered_metadata}

    @property
    def metadata(self) -> DatasetMetadata:
        return self._state["metadata"]

    @property
    def operator_step(self) -> int:
        return self._storage.operator_step

    def step(self):
        """
        Advance the underlying FileStorage by one step
        and return a new DatasetStorage adapter.
        """
        new_storage = self._storage.step()

        new_adapter = copy.copy(self)
        new_adapter._storage = new_storage

        return new_adapter

    def reset(self):
        """Reset the underlying storage step counter."""
        self._storage.reset()
        return self

    def get_keys_from_dataframe(self) -> list[str]:
        """Return the input dataframe column names."""
        return self._storage.get_keys_from_dataframe()

    def read(self, output_type: str = "dataframe") -> Any:
        """Read data through the upstream FileStorage."""
        return self._storage.read(output_type)

    def _get_dataframe_info(self, data: Any) -> dict:
        """Extract metadata information from written data."""

        if isinstance(data, pd.DataFrame):
            dataframe = data

        elif isinstance(data, list):
            dataframe = pd.DataFrame(data)

        else:
            raise TypeError(
                "DatasetStorage supports pandas DataFrame "
                "or list of dictionaries."
            )

        return {
            "row_count": len(dataframe),
            "column_count": len(dataframe.columns),
            "columns": list(dataframe.columns),
            "schema": {
                str(column): str(dtype)
                for column, dtype in dataframe.dtypes.items()
            },
        }

    def write(self, data: Any) -> Any:
        """
        Write data through FileStorage and update dataset metadata.
        """

        metadata_changes = self._get_dataframe_info(data)

        # Delegate actual persistence to upstream DataFlow.
        result = self._storage.write(data)

        # Persist metadata changes only after a successful data write.
        self.dataset_manager.update(
            self.metadata.dataset_id,
            **metadata_changes,
        )

        self._state["metadata"] = self.dataset_manager.get(
            self.metadata.dataset_id
        )

        return result

    def create_version(self, description: str = ""):
        """
        Create an explicit dataset version including its data snapshot.

        This method must be called after a successful write.
        """

        if self.version_manager is None:
            raise RuntimeError(
                "VersionManager was not configured for this DatasetStorage."
            )

        # FileStorage writes to operator_step + 1.
        snapshot_path = self._storage._get_cache_file_path(
            self._storage.operator_step + 1
        )

        if not os.path.isfile(snapshot_path):
            raise FileNotFoundError(
                f"Dataset output was not found: {snapshot_path}"
            )

        return self.version_manager.create_version(
            metadata=self.metadata,
            description=description,
            data_path=snapshot_path,
        )
