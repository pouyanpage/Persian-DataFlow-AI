
import pytest

from persian_dataflow.storage import DatasetMetadata
from persian_dataflow.storage.version_manager import VersionManager


def create_metadata(name="Persian Dataset"):
    return DatasetMetadata(
        name=name,
        description="Test dataset",
        tags=["persian", "test"],
    )


def test_create_first_version(tmp_path):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    version = manager.create_version(metadata, "Initial version")

    assert version["version_number"] == 1
    assert version["dataset_id"] == metadata.dataset_id
    assert version["description"] == "Initial version"
    assert version["metadata"]["name"] == "Persian Dataset"


def test_create_multiple_versions(tmp_path):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    first = manager.create_version(metadata)

    metadata.update(name="Updated Dataset")
    second = manager.create_version(metadata)

    assert first["version_number"] == 1
    assert second["version_number"] == 2


def test_get_specific_version(tmp_path):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    manager.create_version(metadata)

    metadata.update(name="New Dataset")
    manager.create_version(metadata)

    version = manager.get_version(metadata.dataset_id, 1)

    assert version["metadata"]["name"] == "Persian Dataset"


def test_list_versions(tmp_path):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    manager.create_version(metadata)
    manager.create_version(metadata)
    manager.create_version(metadata)

    versions = manager.list_versions(metadata.dataset_id)

    assert len(versions) == 3
    assert [v["version_number"] for v in versions] == [1, 2, 3]


def test_restore_version(tmp_path):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    manager.create_version(metadata)

    metadata.update(name="Updated Dataset")
    manager.create_version(metadata)

    restored = manager.restore_version(metadata.dataset_id, 1)

    assert isinstance(restored, DatasetMetadata)
    assert restored.name == "Persian Dataset"


def test_delete_version(tmp_path):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    manager.create_version(metadata)
    manager.create_version(metadata)

    result = manager.delete_version(metadata.dataset_id, 1)

    assert result is True
    assert len(manager.list_versions(metadata.dataset_id)) == 1


def test_delete_nonexistent_version(tmp_path):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    assert manager.delete_version(metadata.dataset_id, 1) is False


def test_get_nonexistent_version(tmp_path):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    with pytest.raises(KeyError):
        manager.get_version(metadata.dataset_id, 1)


@pytest.mark.parametrize("version_number", [0, -1, 1.5, True])
def test_invalid_version_number(tmp_path, version_number):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    with pytest.raises(ValueError):
        manager.get_version(metadata.dataset_id, version_number)


def test_invalid_metadata_type(tmp_path):
    manager = VersionManager(tmp_path)

    with pytest.raises(TypeError):
        manager.create_version({"name": "Invalid"})


def test_invalid_description_type(tmp_path):
    manager = VersionManager(tmp_path)

    with pytest.raises(TypeError):
        manager.create_version(create_metadata(), description=123)


def test_persistence_after_reload(tmp_path):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    manager.create_version(metadata)

    new_manager = VersionManager(tmp_path)
    versions = new_manager.list_versions(metadata.dataset_id)

    assert len(versions) == 1
    assert versions[0]["metadata"]["name"] == "Persian Dataset"


def test_version_snapshot_is_independent(tmp_path):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    version = manager.create_version(metadata)
    version["metadata"]["name"] = "Modified externally"

    restored = manager.restore_version(metadata.dataset_id, 1)

    assert restored.name == "Persian Dataset"


def test_new_version_after_deletion(tmp_path):
    manager = VersionManager(tmp_path)
    metadata = create_metadata()

    manager.create_version(metadata)
    manager.create_version(metadata)
    manager.delete_version(metadata.dataset_id, 2)

    new_version = manager.create_version(metadata)

    assert new_version["version_number"] == 2


def test_manager_length(tmp_path):
    manager = VersionManager(tmp_path)

    first = create_metadata("First")
    second = create_metadata("Second")

    manager.create_version(first)
    manager.create_version(first)
    manager.create_version(second)

    assert len(manager) == 3
