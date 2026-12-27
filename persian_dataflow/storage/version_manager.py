import json
import os
import re
import shutil
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from .dataset_metadata import DatasetMetadata


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


class VersionManager:
    """Manage persistent dataset metadata and independent data snapshots."""

    def __init__(self, versions_dir="./datasets/versions"):
        self.versions_dir = Path(versions_dir).resolve()
        self.snapshots_dir = self.versions_dir / "snapshots"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

    def _validate_dataset_id(self, dataset_id):
        if (
            not isinstance(dataset_id, str)
            or not dataset_id.strip()
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", dataset_id)
            or dataset_id in (".", "..")
        ):
            raise ValueError("Invalid dataset_id.")
        return dataset_id

    def _get_version_file(self, dataset_id):
        return self.versions_dir / (
            self._validate_dataset_id(dataset_id) + ".json"
        )

    def _resolve_snapshot_path(self, snapshot_path):
        if not isinstance(snapshot_path, str) or not snapshot_path:
            raise ValueError("Invalid snapshot path.")

        path = Path(snapshot_path)
        if path.is_absolute():
            raise ValueError("Snapshot path must be relative.")

        resolved = (self.versions_dir / path).resolve()

        if not resolved.is_relative_to(self.snapshots_dir.resolve()):
            raise ValueError("Snapshot path is outside the snapshots directory.")

        return resolved

    def _load_versions(self, dataset_id):
        path = self._get_version_file(dataset_id)

        if not path.exists():
            return []

        try:
            with path.open("r", encoding="utf-8") as file:
                versions = json.load(file)
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(
                f"Could not load versions for '{dataset_id}': {exc}"
            ) from exc

        if not isinstance(versions, list):
            raise ValueError("Version history must be a list.")

        seen_numbers = set()

        for item in versions:
            if not isinstance(item, dict):
                raise ValueError("Invalid version record.")

            if item.get("dataset_id") != dataset_id:
                raise ValueError("Dataset ID mismatch in version history.")

            number = item.get("version_number")
            if (
                isinstance(number, bool)
                or not isinstance(number, int)
                or number < 1
                or number in seen_numbers
            ):
                raise ValueError("Invalid or duplicate version number.")

            seen_numbers.add(number)

            if not isinstance(item.get("metadata"), dict):
                raise ValueError("Invalid metadata in version history.")

            metadata = DatasetMetadata.from_dict(item["metadata"])
            if metadata.dataset_id != dataset_id:
                raise ValueError("Dataset ID mismatch in version metadata.")

            snapshot_path = item.get("snapshot_path")
            if snapshot_path is not None:
                self._resolve_snapshot_path(snapshot_path)

        return versions

    def _save_versions(self, dataset_id, versions):
        path = self._get_version_file(dataset_id)
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".tmp",
                prefix="versions_",
                dir=self.versions_dir,
                delete=False,
            ) as file:
                temp_path = Path(file.name)
                json.dump(versions, file, ensure_ascii=False, indent=4)

            os.replace(temp_path, path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    def _create_snapshot(self, source_path, dataset_id, version_number):
        source = Path(source_path).expanduser().resolve()

        if not source.exists():
            raise FileNotFoundError(f"Dataset file not found: {source}")

        if not source.is_file():
            raise ValueError("data_path must point to a file.")

        version_dir = (
            self.snapshots_dir / dataset_id / f"version_{version_number}"
        )
        version_dir.mkdir(parents=True, exist_ok=True)

        destination = version_dir / source.name
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix="snapshot_",
                suffix=source.suffix,
                dir=version_dir,
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)

            shutil.copy2(source, temp_path)
            os.replace(temp_path, destination)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

        return destination.relative_to(self.versions_dir).as_posix()

    def create_version(self, metadata, description="", data_path=None):
        """Create a metadata snapshot and optionally an independent data copy."""

        if not isinstance(metadata, DatasetMetadata):
            raise TypeError("metadata must be a DatasetMetadata instance.")

        if not isinstance(description, str):
            raise TypeError("description must be a string.")

        metadata.validate()
        dataset_id = self._validate_dataset_id(metadata.dataset_id)
        versions = self._load_versions(dataset_id)

        version_number = max(
            (item["version_number"] for item in versions),
            default=0,
        ) + 1

        snapshot_path = None
        if data_path is not None:
            snapshot_path = self._create_snapshot(
                data_path, dataset_id, version_number
            )

        record = {
            "dataset_id": dataset_id,
            "version_number": version_number,
            "created_at": _utc_now(),
            "description": description,
            "metadata": metadata.to_dict(),
            "source_path": (
                str(Path(data_path).expanduser().resolve())
                if data_path is not None else None
            ),
            "snapshot_path": snapshot_path,
        }

        versions.append(record)

        try:
            self._save_versions(dataset_id, versions)
        except Exception:
            if snapshot_path is not None:
                snapshot = self._resolve_snapshot_path(snapshot_path)
                if snapshot.exists():
                    snapshot.unlink()
            raise

        return deepcopy(record)

    def get_version(self, dataset_id, version_number):
        if (
            isinstance(version_number, bool)
            or not isinstance(version_number, int)
            or version_number < 1
        ):
            raise ValueError("version_number must be a positive integer.")

        for item in self._load_versions(dataset_id):
            if item["version_number"] == version_number:
                return deepcopy(item)

        raise KeyError(
            f"Version {version_number} for dataset '{dataset_id}' was not found."
        )

    def list_versions(self, dataset_id):
        return deepcopy(self._load_versions(dataset_id))

    def restore_version(self, dataset_id, version_number):
        record = self.get_version(dataset_id, version_number)
        return DatasetMetadata.from_dict(record["metadata"])

    def restore_version_data(
        self, dataset_id, version_number, destination_path
    ):
        """Restore a saved data snapshot to a destination file."""

        record = self.get_version(dataset_id, version_number)
        snapshot_path = record.get("snapshot_path")

        if snapshot_path is None:
            raise ValueError(
                "This version does not contain a data snapshot."
            )

        source = self._resolve_snapshot_path(snapshot_path)

        if not source.exists() or not source.is_file():
            raise FileNotFoundError(f"Snapshot file not found: {source}")

        destination = Path(destination_path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix="restore_",
                suffix=destination.suffix,
                dir=destination.parent,
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)

            shutil.copy2(source, temp_path)
            os.replace(temp_path, destination)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

        return str(destination)

    def delete_version(self, dataset_id, version_number):
        if (
            isinstance(version_number, bool)
            or not isinstance(version_number, int)
            or version_number < 1
        ):
            raise ValueError("version_number must be a positive integer.")

        versions = self._load_versions(dataset_id)
        deleted = next(
            (
                item for item in versions
                if item["version_number"] == version_number
            ),
            None,
        )

        if deleted is None:
            return False

        remaining = [
            item for item in versions
            if item["version_number"] != version_number
        ]

        self._save_versions(dataset_id, remaining)

        snapshot_path = deleted.get("snapshot_path")
        if snapshot_path is not None:
            snapshot = self._resolve_snapshot_path(snapshot_path)

            if snapshot.exists():
                snapshot.unlink()

            version_dir = snapshot.parent
            if version_dir.exists() and not any(version_dir.iterdir()):
                version_dir.rmdir()

            dataset_dir = version_dir.parent
            if dataset_dir.exists() and not any(dataset_dir.iterdir()):
                dataset_dir.rmdir()

        return True

    def __len__(self):
        return sum(
            len(self._load_versions(path.stem))
            for path in self.versions_dir.glob("*.json")
        )
