
import os
import tempfile

import pandas as pd
import pytest

from dataflow.utils.storage import LazyFileStorage
from persian_dataflow import DataValidator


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
def test_required_rule():
    storage = create_storage({
        "name": ["Ali", None, "  "],
    })

    validator = DataValidator(
        rules={"name": {"required": True}}
    )

    validator.run(storage)
    result = storage.step().read()

    assert result["is_valid"].tolist() == [True, False, False]
    assert result["validation_error_count"].tolist() == [0, 1, 1]


@pytest.mark.cpu
def test_dtype_rule():
    storage = create_storage({
        "age": [20, "invalid", 30],
    })

    validator = DataValidator(
        rules={"age": {"dtype": "int"}}
    )

    validator.run(storage)
    result = storage.step().read()

    assert result["is_valid"].tolist() == [True, False, True]


@pytest.mark.cpu
def test_allowed_values_rule():
    storage = create_storage({
        "status": ["active", "inactive", "unknown"],
    })

    validator = DataValidator(
        rules={
            "status": {
                "allowed_values": ["active", "inactive"]
            }
        }
    )

    validator.run(storage)
    result = storage.step().read()

    assert result["is_valid"].tolist() == [True, True, False]


@pytest.mark.cpu
def test_numeric_min_max_rules():
    storage = create_storage({
        "age": [10, 25, 150],
    })

    validator = DataValidator(
        rules={
            "age": {
                "min": 18,
                "max": 120,
            }
        }
    )

    validator.run(storage)
    result = storage.step().read()

    assert result["is_valid"].tolist() == [False, True, False]


@pytest.mark.cpu
def test_string_length_rules():
    storage = create_storage({
        "name": ["A", "Ali", "A very long name"],
    })

    validator = DataValidator(
        rules={
            "name": {
                "min_length": 2,
                "max_length": 10,
            }
        }
    )

    validator.run(storage)
    result = storage.step().read()

    assert result["is_valid"].tolist() == [False, True, False]


@pytest.mark.cpu
def test_regex_rule():
    storage = create_storage({
        "code": ["ABC123", "abc123", "123"],
    })

    validator = DataValidator(
        rules={
            "code": {
                "regex": r"[A-Z]{3}\d{3}",
            }
        }
    )

    validator.run(storage)
    result = storage.step().read()

    assert result["is_valid"].tolist() == [True, False, False]


@pytest.mark.cpu
def test_multiple_rules_and_error_report():
    storage = create_storage({
        "age": [20, 150, None],
        "name": ["Ali", "", "Sara"],
    })

    validator = DataValidator(
        rules={
            "age": {
                "required": True,
                "dtype": "int",
                "min": 0,
                "max": 120,
            },
            "name": {
                "required": True,
                "min_length": 2,
            },
        }
    )

    validator.run(storage)
    result = storage.step().read()

    assert result["is_valid"].tolist() == [True, False, False]
    assert result["validation_error_count"].tolist() == [0, 2, 1]

    report = validator.last_report

    assert report["total_rows"] == 3
    assert report["valid_rows"] == 1
    assert report["invalid_rows"] == 2
    assert report["valid_percentage"] == pytest.approx(100 / 3)


@pytest.mark.cpu
def test_error_details_include_column_and_rule():
    storage = create_storage({
        "age": [150],
    })

    validator = DataValidator(
        rules={
            "age": {
                "max": 120,
            }
        }
    )

    validator.run(storage)
    result = storage.step().read()

    assert result["validation_errors"].iloc[0] == ["age:max"]


@pytest.mark.cpu
def test_original_columns_are_preserved():
    storage = create_storage({
        "name": ["Ali", ""],
        "age": [20, 30],
    })

    validator = DataValidator(
        rules={
            "name": {"required": True}
        }
    )

    validator.run(storage)
    result = storage.step().read()

    assert result["name"].iloc[0] == "Ali"
    assert result["name"].iloc[1] == ""
    assert result["age"].tolist() == [20, 30]


@pytest.mark.cpu
def test_missing_column_raises_key_error():
    storage = create_storage({
        "name": ["Ali"],
    })

    validator = DataValidator(
        rules={
            "age": {"required": True}
        }
    )

    with pytest.raises(KeyError):
        validator.run(storage)


@pytest.mark.cpu
def test_output_column_conflict_raises_value_error():
    storage = create_storage({
        "name": ["Ali"],
        "is_valid": [True],
    })

    validator = DataValidator(
        rules={
            "name": {"required": True}
        }
    )

    with pytest.raises(ValueError):
        validator.run(storage)


@pytest.mark.cpu
def test_invalid_rule_raises_value_error():
    with pytest.raises(ValueError):
        DataValidator(
            rules={
                "age": {
                    "unknown_rule": True
                }
            }
        )


@pytest.mark.cpu
def test_invalid_regex_raises_value_error():
    with pytest.raises(ValueError):
        DataValidator(
            rules={
                "code": {
                    "regex": "[",
                }
            }
        )
