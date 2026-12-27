
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from dataflow.utils.storage import LazyFileStorage
from persian_dataflow.operators.quality import MissingValueDetector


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
def test_detects_all_supported_missing_values():
    storage = create_storage({
        "text": ["سلام", None, np.nan, "", "   "]
    })

    detector = MissingValueDetector()
    detector.run(storage)

    result = storage.step().read()

    assert result["has_missing_values"].tolist() == [
        False, True, True, True, True
    ]

    report = detector.last_report

    assert report["total_rows"] == 5
    assert report["columns"]["text"]["missing_count"] == 4
    assert report["columns"]["text"]["missing_percentage"] == 80.0
    assert report["rows_with_missing_values"] == 4


@pytest.mark.cpu
def test_detects_nat_values():
    storage = create_storage({
        "date": [
            pd.Timestamp("2025-01-01"),
            pd.NaT,
        ]
    })

    detector = MissingValueDetector()
    detector.run(storage)

    result = storage.step().read()

    assert result["has_missing_values"].tolist() == [False, True]


@pytest.mark.cpu
def test_original_columns_are_preserved():
    storage = create_storage({
        "text": ["سلام", None],
        "number": [10, 20],
    })

    detector = MissingValueDetector()
    detector.run(storage)

    result = storage.step().read()

    assert result["text"].iloc[0] == "سلام"
    assert pd.isna(result["text"].iloc[1])
    assert result["number"].tolist() == [10, 20]


@pytest.mark.cpu
def test_selected_columns_only():
    storage = create_storage({
        "text": ["سلام", None],
        "description": ["", "متن"],
    })

    detector = MissingValueDetector(columns=["text"])
    detector.run(storage)

    result = storage.step().read()

    assert result["has_missing_values"].tolist() == [False, True]
    assert set(detector.last_report["columns"]) == {"text"}


@pytest.mark.cpu
def test_missing_column_raises_key_error():
    storage = create_storage({"text": ["سلام"]})

    detector = MissingValueDetector(columns=["unknown"])

    with pytest.raises(KeyError):
        detector.run(storage)


@pytest.mark.cpu
def test_existing_flag_column_raises_value_error():
    storage = create_storage({
        "text": ["سلام"],
        "has_missing_values": [False],
    })

    detector = MissingValueDetector()

    with pytest.raises(ValueError):
        detector.run(storage)


@pytest.mark.cpu
def test_invalid_columns_type_raises_type_error():
    with pytest.raises(TypeError):
        MissingValueDetector(columns="text")


@pytest.mark.cpu
def test_invalid_flag_column_raises_value_error():
    with pytest.raises(ValueError):
        MissingValueDetector(flag_column="   ")


@pytest.mark.cpu
def test_empty_dataframe_report():
    storage = create_storage({"text": [None]})

    detector = MissingValueDetector()
    detector.run(storage)

    assert detector.last_report["total_rows"] == 1
    assert detector.last_report["columns"]["text"]["missing_count"] == 1
    assert detector.last_report["columns"]["text"]["missing_percentage"] == 100.0
    assert detector.last_report["rows_with_missing_values"] == 1
