
import pandas as pd
import pytest

from persian_dataflow.storage.dataset_metadata import DatasetMetadata


def test_create_metadata_with_defaults():
    metadata = DatasetMetadata(name="Persian News")

    assert metadata.name == "Persian News"
    assert metadata.data_type == "raw"
    assert metadata.version == "1.0.0"
    assert metadata.dataset_id
    assert metadata.created_at == metadata.updated_at


def test_create_metadata_from_dataframe():
    dataframe = pd.DataFrame({
        "text": ["سلام", "خوبی؟"],
        "score": [1, 2],
    })

    metadata = DatasetMetadata.from_dataframe(
        dataframe,
        name="Persian Text",
        data_type="processed",
    )

    assert metadata.row_count == 2
    assert metadata.column_count == 2
    assert metadata.columns == ["text", "score"]
    assert metadata.schema == {
        "text": "object",
        "score": "int64",
    }
    assert metadata.data_type == "processed"


def test_metadata_to_dict_and_from_dict():
    original = DatasetMetadata(
        name="Test Dataset",
        tags=["persian", "nlp"],
        custom_metadata={"source": "test"},
    )

    restored = DatasetMetadata.from_dict(original.to_dict())

    assert restored.to_dict() == original.to_dict()


def test_invalid_dataset_name():
    with pytest.raises(ValueError):
        DatasetMetadata(name=" ")


def test_invalid_data_type():
    with pytest.raises(ValueError):
        DatasetMetadata(name="Test", data_type="unknown")


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_row_count(value):
    with pytest.raises(ValueError):
        DatasetMetadata(name="Test", row_count=value)


def test_column_count_mismatch():
    with pytest.raises(ValueError):
        DatasetMetadata(
            name="Test",
            columns=["name", "age"],
            column_count=3,
        )


def test_update_metadata():
    metadata = DatasetMetadata(name="Old Name")
    old_updated_at = metadata.updated_at

    metadata.update(
        name="New Name",
        description="Updated description",
    )

    assert metadata.name == "New Name"
    assert metadata.description == "Updated description"
    assert metadata.updated_at >= old_updated_at


def test_cannot_update_protected_fields():
    metadata = DatasetMetadata(name="Test")

    with pytest.raises(ValueError):
        metadata.update(dataset_id="new-id")


def test_failed_update_is_rolled_back():
    metadata = DatasetMetadata(name="Original")

    with pytest.raises(ValueError):
        metadata.update(
            name="Changed",
            data_type="invalid",
        )

    assert metadata.name == "Original"
    assert metadata.data_type == "raw"
