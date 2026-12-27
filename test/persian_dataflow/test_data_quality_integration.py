
import os
import tempfile

import pandas as pd
import pytest

from dataflow.utils.storage import LazyFileStorage

from persian_dataflow import (
    MissingValueDetector,
    DataValidator,
    DuplicateDetector,
    AnomalyDetector,
    DataQualityReport,
)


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
def test_complete_data_quality_pipeline():
    storage = create_storage({
        "name": [
            "Ali",
            "Sara",
            "Ali",
            "Reza",
            "Mina",
            "Omid",
            "Nima",
            "Hadi",
        ],
        "age": [
            20,
            25,
            20,
            30,
            None,
            35,
            40,
            1000,
        ],
    })

    # 1. Detect missing values
    missing_detector = MissingValueDetector(
        columns=["name", "age"],
        flag_column="has_missing_values",
    )
    missing_detector.run(storage)

    storage.step()

    # 2. Validate data
    validator = DataValidator(
        rules={
            "name": {
                "required": True,
                "dtype": "str",
            },
            "age": {
                "required": True,
                "dtype": "numeric",
                "min": 0,
                "max": 120,
            },
        }
    )
    validator.run(storage)

    storage.step()

    # 3. Detect duplicates using original columns
    duplicate_detector = DuplicateDetector(
        columns=["name", "age"],
        flag_column="is_duplicate",
    )
    duplicate_detector.run(storage)

    storage.step()

    # 4. Detect numerical anomalies
    anomaly_detector = AnomalyDetector(
        columns=["age"],
        factor=1.5,
        flag_column="has_anomaly",
    )
    anomaly_detector.run(storage)

    # Collect all reports
    report_generator = DataQualityReport(
        missing_report=missing_detector.last_report,
        validation_report=validator.last_report,
        duplicate_report=duplicate_detector.last_report,
        anomaly_report=anomaly_detector.last_report,
    )

    final_report = report_generator.generate(
        total_columns=2,
    )

    # Check dataset information
    assert final_report["dataset"]["total_rows"] == 8
    assert final_report["dataset"]["total_columns"] == 2

    # Check missing values
    assert (
        final_report["missing_values"]["total_missing_values"]
        == 1
    )
    assert (
        final_report["missing_values"]["rows_with_missing_values"]
        == 1
    )

    # Check validation
    assert final_report["validation"]["valid_rows"] == 6
    assert final_report["validation"]["invalid_rows"] == 2

    # Check duplicates
    assert final_report["duplicates"]["duplicate_rows"] == 1
    assert final_report["duplicates"]["unique_rows"] == 7

    # Check anomalies
    assert final_report["anomalies"]["anomaly_rows"] == 1
    assert final_report["anomalies"]["normal_rows"] == 7

    # Check that all reports are available
    assert all(
        final_report["available_reports"].values()
    )

    # Check final storage output
    result = storage.step().read()

    expected_columns = {
        "name",
        "age",
        "has_missing_values",
        "is_valid",
        "validation_errors",
        "validation_error_count",
        "is_duplicate",
        "has_anomaly",
    }

    assert expected_columns.issubset(set(result.columns))
