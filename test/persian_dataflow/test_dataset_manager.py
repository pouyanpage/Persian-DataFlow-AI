
import json

import pytest

from persian_dataflow.storage.dataset_metadata import DatasetMetadata
from persian_dataflow.storage.dataset_manager import DatasetManager


def test_register_dataset(tmp_path):
    manager = DatasetManager(tmp_path)

    metadata = DatasetMetadata(name="Persian News")
    dataset_id = manager.register(metadata)

    assert dataset_id == metadata.dataset_id
    assert len(manager) == 1


def test_get_dataset(tmp_path):
    manager = DatasetManager(tmp_path)

    metadata = DatasetMetadata(
        name="Persian Text",
        data_type="processed",
    )
    manager.register(metadata)

    result = manager.get(metadata.dataset_id)

    assert result.name == "Persian Text"
    assert result.data_type == "processed"


def test_register_duplicate_dataset_id(tmp_path):
    manager = DatasetManager(tmp_path)

    metadata = DatasetMetadata(name="Dataset")
    manager.register(metadata)

    with pytest.raises(ValueError):
        manager.register(metadata)


def test_register_invalid_metadata(tmp_path):
    manager = DatasetManager(tmp_path)

    with pytest.raises(TypeError):
        manager.register({"name": "Invalid"})


def test_list_all_datasets(tmp_path):
    manager = DatasetManager(tmp_path)

    manager.register(DatasetMetadata(name="Raw 1"))
    manager.register(
        DatasetMetadata(name="Processed 1", data_type="processed")
    )

    assert len(manager.list()) == 2


def test_list_by_data_type(tmp_path):
    manager = DatasetManager(tmp_path)

    manager.register(DatasetMetadata(name="Raw 1"))
    manager.register(DatasetMetadata(name="Raw 2"))
    manager.register(
        DatasetMetadata(name="Processed 1", data_type="processed")
    )

    raw_datasets = manager.list(data_type="raw")
    processed_datasets = manager.list(data_type="processed")

    assert len(raw_datasets) == 2
    assert len(processed_datasets) == 1
    assert processed_datasets[0].name == "Processed 1"


def test_list_invalid_data_type(tmp_path):
    manager = DatasetManager(tmp_path)

    with pytest.raises(ValueError):
        manager.list(data_type="unknown")


def test_get_nonexistent_dataset(tmp_path):
    manager = DatasetManager(tmp_path)

    with pytest.raises(KeyError):
        manager.get("unknown-id")


def test_update_dataset(tmp_path):
    manager = DatasetManager(tmp_path)

    metadata = DatasetMetadata(name="Old Name")
    manager.register(metadata)

    updated = manager.update(
        metadata.dataset_id,
        name="New Name",
        description="Updated dataset",
    )

    assert updated.name == "New Name"
    assert updated.description == "Updated dataset"


def test_update_nonexistent_dataset(tmp_path):
    manager = DatasetManager(tmp_path)

    with pytest.raises(KeyError):
        manager.update("unknown-id", name="New Name")


def test_failed_update_is_rolled_back(tmp_path):
    manager = DatasetManager(tmp_path)

    metadata = DatasetMetadata(name="Original")
    manager.register(metadata)

    with pytest.raises(ValueError):
        manager.update(
            metadata.dataset_id,
            name="Changed",
            data_type="invalid",
        )

    result = manager.get(metadata.dataset_id)

    assert result.name == "Original"
    assert result.data_type == "raw"


def test_delete_dataset(tmp_path):
    manager = DatasetManager(tmp_path)

    metadata = DatasetMetadata(name="To Delete")
    manager.register(metadata)

    assert manager.delete(metadata.dataset_id) is True
    assert len(manager) == 0


def test_delete_nonexistent_dataset(tmp_path):
    manager = DatasetManager(tmp_path)

    assert manager.delete("unknown-id") is False


def test_persistence_after_reload(tmp_path):
    manager = DatasetManager(tmp_path)

    metadata = DatasetMetadata(
        name="Persistent Dataset",
        data_type="processed",
        tags=["persian", "nlp"],
    )

    manager.register(metadata)

    new_manager = DatasetManager(tmp_path)
    restored = new_manager.get(metadata.dataset_id)

    assert restored.name == "Persistent Dataset"
    assert restored.data_type == "processed"
    assert restored.tags == ["persian", "nlp"]


def test_metadata_file_is_valid_json(tmp_path):
    manager = DatasetManager(tmp_path)
    manager.register(DatasetMetadata(name="JSON Dataset"))

    with manager.metadata_file.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert isinstance(data, dict)
    assert len(data) == 1


def test_get_returns_independent_copy(tmp_path):
    manager = DatasetManager(tmp_path)

    metadata = DatasetMetadata(name="Original")
    manager.register(metadata)

    retrieved = manager.get(metadata.dataset_id)
    retrieved.name = "Changed"

    assert manager.get(metadata.dataset_id).name == "Original"
