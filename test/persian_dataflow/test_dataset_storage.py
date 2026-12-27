
import pandas as pd
import pytest

from dataflow.utils.storage import DataFlowStorage, FileStorage

from persian_dataflow.storage import (
    DatasetMetadata,
    DatasetManager,
    VersionManager,
    DatasetStorage,
)


def create_dataset_storage(tmp_path, with_version_manager=False):
    """Create a DatasetStorage instance with temporary directories."""

    input_path = tmp_path / "input.csv"
    cache_path = tmp_path / "cache"
    metadata_path = tmp_path / "metadata"
    versions_path = tmp_path / "versions"

    dataframe = pd.DataFrame({
        "text": ["سلام", "خوبی؟"],
        "label": ["positive", "neutral"],
    })

    dataframe.to_csv(input_path, index=False)

    metadata = DatasetMetadata.from_dataframe(
        dataframe,
        name="test_dataset",
        storage_format="csv",
        storage_path=str(input_path),
    )

    manager = DatasetManager(metadata_dir=str(metadata_path))
    manager.register(metadata)

    version_manager = None

    if with_version_manager:
        version_manager = VersionManager(
            versions_dir=str(versions_path)
        )

    file_storage = FileStorage(
        first_entry_file_name=str(input_path),
        cache_path=str(cache_path),
        cache_type="csv",
    )

    storage = DatasetStorage(
        storage=file_storage,
        metadata=metadata,
        dataset_manager=manager,
        version_manager=version_manager,
    )

    return storage, dataframe, manager


def test_dataset_storage_inherits_dataflow_storage(tmp_path):
    storage, _, _ = create_dataset_storage(tmp_path)

    assert isinstance(storage, DataFlowStorage)
    assert issubclass(DatasetStorage, DataFlowStorage)


def test_dataset_storage_reads_input_data(tmp_path):
    storage, expected_dataframe, _ = create_dataset_storage(tmp_path)

    current_storage = storage.step()
    result = current_storage.read("dataframe")

    pd.testing.assert_frame_equal(
        result,
        expected_dataframe,
    )


def test_dataset_storage_writes_and_reads_next_step(tmp_path):
    storage, _, manager = create_dataset_storage(tmp_path)

    current_storage = storage.step()

    output_dataframe = pd.DataFrame({
        "text": ["متن پردازش‌شده"],
        "label": ["processed"],
    })

    current_storage.write(output_dataframe)

    next_storage = current_storage.step()
    result = next_storage.read("dataframe")

    pd.testing.assert_frame_equal(
        result,
        output_dataframe,
    )

    updated_metadata = manager.get(storage.metadata.dataset_id)

    assert updated_metadata.row_count == 1
    assert updated_metadata.column_count == 2
    assert updated_metadata.columns == ["text", "label"]


def test_dataset_storage_step_and_reset(tmp_path):
    storage, _, _ = create_dataset_storage(tmp_path)

    current_storage = storage.step()

    assert current_storage.operator_step == 0

    result = current_storage.reset()

    assert result is current_storage
    assert current_storage.operator_step == -1


def test_dataset_storage_creates_version_snapshot(tmp_path):
    storage, _, _ = create_dataset_storage(
        tmp_path,
        with_version_manager=True,
    )

    current_storage = storage.step()

    output_dataframe = pd.DataFrame({
        "text": ["نسخه اول"],
        "label": ["positive"],
    })

    current_storage.write(output_dataframe)

    version = current_storage.create_version(
        description="First dataset version"
    )

    versions = current_storage.version_manager.list_versions(
        current_storage.metadata.dataset_id
    )

    assert version is not None
    assert len(versions) == 1
    assert versions[0]["description"] == "First dataset version"


def test_create_version_without_version_manager_raises_error(tmp_path):
    storage, _, _ = create_dataset_storage(tmp_path)

    current_storage = storage.step()

    with pytest.raises(RuntimeError):
        current_storage.create_version()


def test_dataset_storage_rejects_unregistered_dataset(tmp_path):
    input_path = tmp_path / "input.csv"

    dataframe = pd.DataFrame({
        "text": ["سلام"],
    })

    dataframe.to_csv(input_path, index=False)

    metadata = DatasetMetadata.from_dataframe(
        dataframe,
        name="unregistered_dataset",
    )

    manager = DatasetManager(
        metadata_dir=str(tmp_path / "metadata")
    )

    file_storage = FileStorage(
        first_entry_file_name=str(input_path),
        cache_path=str(tmp_path / "cache"),
        cache_type="csv",
    )

    with pytest.raises(KeyError):
        DatasetStorage(
            storage=file_storage,
            metadata=metadata,
            dataset_manager=manager,
        )
