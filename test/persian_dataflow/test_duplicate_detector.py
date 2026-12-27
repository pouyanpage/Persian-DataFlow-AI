
import os
import tempfile

import pandas as pd
import pytest

from dataflow.utils.storage import LazyFileStorage
from persian_dataflow.operators.quality import DuplicateDetector


def create_storage(data):
    root = tempfile.mkdtemp()
    source = os.path.join(root, "input.jsonl")

    pd.DataFrame(data).to_json(
        source,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    storage = LazyFileStorage(
        first_entry_file_name=source,
        cache_path=os.path.join(root, "cache"),
        file_name_prefix="cache",
        cache_type="jsonl",
        save_on_exit=False,
    )

    storage.step()
    return storage


@pytest.mark.cpu
def test_detects_duplicates_across_all_columns():
    storage = create_storage({
        "name": ["Ali", "Sara", "Ali", "Reza"],
        "age": [20, 25, 20, 30],
    })

    detector = DuplicateDetector()
    detector.run(storage)

    result = storage.step().read()

    assert result["is_duplicate"].tolist() == [
        False, False, True, False
    ]
    assert detector.last_report["total_rows"] == 4
    assert detector.last_report["duplicate_rows"] == 1
    assert detector.last_report["unique_rows"] == 3
    assert detector.last_report["duplicate_percentage"] == 25.0


@pytest.mark.cpu
def test_detects_duplicates_using_selected_columns():
    storage = create_storage({
        "name": ["Ali", "Ali", "Sara"],
        "age": [20, 25, 30],
    })

    detector = DuplicateDetector(columns=["name"])
    detector.run(storage)

    result = storage.step().read()

    assert result["is_duplicate"].tolist() == [
        False, True, False
    ]
    assert detector.last_report["checked_columns"] == ["name"]


@pytest.mark.cpu
def test_keep_last():
    storage = create_storage({
        "name": ["Ali", "Sara", "Ali"],
    })

    detector = DuplicateDetector(keep="last")
    detector.run(storage)

    result = storage.step().read()

    assert result["is_duplicate"].tolist() == [
        True, False, False
    ]


@pytest.mark.cpu
def test_keep_false_marks_all_duplicates():
    storage = create_storage({
        "name": ["Ali", "Sara", "Ali", "Sara", "Reza"],
    })

    detector = DuplicateDetector(keep=False)
    detector.run(storage)

    result = storage.step().read()

    assert result["is_duplicate"].tolist() == [
        True, True, True, True, False
    ]


@pytest.mark.cpu
def test_remove_duplicates():
    storage = create_storage({
        "name": ["Ali", "Sara", "Ali", "Reza"],
        "age": [20, 25, 20, 30],
    })

    detector = DuplicateDetector(remove_duplicates=True)
    detector.run(storage)

    result = storage.step().read()

    assert result["name"].tolist() == ["Ali", "Sara", "Reza"]
    assert result["is_duplicate"].tolist() == [False, False, False]
    assert detector.last_report["duplicate_rows"] == 1
    assert detector.last_report["removed_rows"] == 1


@pytest.mark.cpu
def test_original_columns_are_preserved():
    storage = create_storage({
        "name": ["Ali", "Ali"],
        "age": [20, 20],
    })

    detector = DuplicateDetector()
    detector.run(storage)

    result = storage.step().read()

    assert result["name"].tolist() == ["Ali", "Ali"]
    assert result["age"].tolist() == [20, 20]
    assert "is_duplicate" in result.columns


@pytest.mark.cpu
def test_missing_column_raises_key_error():
    storage = create_storage({"name": ["Ali"]})

    detector = DuplicateDetector(columns=["unknown"])

    with pytest.raises(KeyError):
        detector.run(storage)


@pytest.mark.cpu
def test_existing_flag_column_raises_value_error():
    storage = create_storage({
        "name": ["Ali"],
        "is_duplicate": [False],
    })

    detector = DuplicateDetector()

    with pytest.raises(ValueError):
        detector.run(storage)


@pytest.mark.cpu
def test_invalid_keep_raises_value_error():
    with pytest.raises(ValueError):
        DuplicateDetector(keep="invalid")


@pytest.mark.cpu
def test_invalid_remove_duplicates_type_raises_type_error():
    with pytest.raises(TypeError):
        DuplicateDetector(remove_duplicates="yes")


@pytest.mark.cpu
def test_invalid_columns_type_raises_type_error():
    with pytest.raises(TypeError):
        DuplicateDetector(columns=123)


@pytest.mark.cpu
def test_empty_columns_raises_value_error():
    with pytest.raises(ValueError):
        DuplicateDetector(columns=[])


@pytest.mark.cpu
def test_invalid_flag_column_raises_value_error():
    with pytest.raises(ValueError):
        DuplicateDetector(flag_column="   ")


@pytest.mark.cpu
def test_no_duplicates_report():
    storage = create_storage({
        "name": ["Ali", "Sara", "Reza"],
    })

    detector = DuplicateDetector()
    detector.run(storage)

    result = storage.step().read()

    assert result["is_duplicate"].tolist() == [False, False, False]
    assert detector.last_report["duplicate_rows"] == 0
    assert detector.last_report["duplicate_percentage"] == 0.0
