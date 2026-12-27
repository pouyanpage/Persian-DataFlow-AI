
from pathlib import Path

import pytest

from persian_dataflow.storage.dataset_metadata import DatasetMetadata
from persian_dataflow.storage.version_manager import VersionManager


def create_manager(tmp_path):
    manager = VersionManager(
        versions_dir=tmp_path / "versions"
    )
    metadata = DatasetMetadata(
        name="customers",
        description="Customer dataset",
    )
    return manager, metadata


def test_create_version_creates_independent_snapshot(tmp_path):
    manager, metadata = create_manager(tmp_path)

    source = tmp_path / "customers.csv"
    source.write_text("id,name\n1,Ali\n", encoding="utf-8")

    record = manager.create_version(
        metadata,
        description="First snapshot",
        data_path=source,
    )

    assert record["snapshot_path"] is not None

    snapshot = manager.versions_dir / record["snapshot_path"]

    assert snapshot.exists()
    assert snapshot.read_text(encoding="utf-8") == "id,name\n1,Ali\n"


def test_snapshot_is_independent_from_source(tmp_path):
    manager, metadata = create_manager(tmp_path)

    source = tmp_path / "customers.csv"
    source.write_text("id,name\n1,Ali\n", encoding="utf-8")

    record = manager.create_version(
        metadata,
        data_path=source,
    )

    source.write_text("id,name\n2,Reza\n", encoding="utf-8")

    snapshot = manager.versions_dir / record["snapshot_path"]

    assert snapshot.read_text(encoding="utf-8") == "id,name\n1,Ali\n"
    assert source.read_text(encoding="utf-8") == "id,name\n2,Reza\n"


def test_restore_version_data(tmp_path):
    manager, metadata = create_manager(tmp_path)

    source = tmp_path / "customers.csv"
    source.write_text("id,name\n1,Ali\n", encoding="utf-8")

    manager.create_version(
        metadata,
        data_path=source,
    )

    source.write_text("id,name\n2,Reza\n", encoding="utf-8")

    destination = tmp_path / "restored" / "customers.csv"

    restored_path = manager.restore_version_data(
        metadata.dataset_id,
        1,
        destination,
    )

    assert Path(restored_path).exists()
    assert Path(restored_path).read_text(encoding="utf-8") == (
        "id,name\n1,Ali\n"
    )


def test_restore_version_without_snapshot_raises_error(tmp_path):
    manager, metadata = create_manager(tmp_path)

    manager.create_version(metadata)

    destination = tmp_path / "restored.csv"

    with pytest.raises(ValueError, match="does not contain a data snapshot"):
        manager.restore_version_data(
            metadata.dataset_id,
            1,
            destination,
        )


def test_delete_version_removes_snapshot(tmp_path):
    manager, metadata = create_manager(tmp_path)

    source = tmp_path / "customers.csv"
    source.write_text("id,name\n1,Ali\n", encoding="utf-8")

    record = manager.create_version(
        metadata,
        data_path=source,
    )

    snapshot = manager.versions_dir / record["snapshot_path"]

    assert snapshot.exists()

    assert manager.delete_version(metadata.dataset_id, 1) is True

    assert not snapshot.exists()
    assert manager.list_versions(metadata.dataset_id) == []


def test_missing_source_file_raises_error(tmp_path):
    manager, metadata = create_manager(tmp_path)

    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        manager.create_version(
            metadata,
            data_path=missing_file,
        )


def test_snapshot_path_is_relative(tmp_path):
    manager, metadata = create_manager(tmp_path)

    source = tmp_path / "customers.csv"
    source.write_text("id,name\n1,Ali\n", encoding="utf-8")

    record = manager.create_version(
        metadata,
        data_path=source,
    )

    assert not Path(record["snapshot_path"]).is_absolute()
