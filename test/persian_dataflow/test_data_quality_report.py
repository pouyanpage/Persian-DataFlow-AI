
import pytest

from copy import deepcopy

from persian_dataflow.operators.quality.data_quality_report import (
    DataQualityReport,
)


@pytest.fixture
def sample_reports():
    return {
        "missing": {
            "total_rows": 100,
            "rows_with_missing_values": 10,
            "columns": {
                "age": {
                    "total_count": 100,
                    "missing_count": 7,
                    "missing_percentage": 7.0,
                },
                "name": {
                    "total_count": 100,
                    "missing_count": 5,
                    "missing_percentage": 5.0,
                },
            },
        },
        "validation": {
            "total_rows": 100,
            "valid_rows": 85,
            "invalid_rows": 15,
            "valid_percentage": 85.0,
            "errors_by_rule": {
                "required": 10,
                "max": 5,
            },
        },
        "duplicates": {
            "total_rows": 100,
            "duplicate_rows": 8,
            "unique_rows": 92,
            "duplicate_percentage": 8.0,
            "removed_rows": 0,
            "checked_columns": ["name", "age"],
        },
        "anomalies": {
            "total_rows": 100,
            "anomaly_rows": 4,
            "normal_rows": 96,
            "anomaly_percentage": 4.0,
            "checked_columns": ["age"],
            "columns": {
                "age": {
                    "total_count": 100,
                    "valid_count": 100,
                    "anomaly_count": 4,
                    "anomaly_percentage": 4.0,
                    "lower_bound": 10.0,
                    "upper_bound": 90.0,
                },
            },
        },
    }


def test_generate_complete_report(sample_reports):
    report = DataQualityReport(
        missing_report=sample_reports["missing"],
        validation_report=sample_reports["validation"],
        duplicate_report=sample_reports["duplicates"],
        anomaly_report=sample_reports["anomalies"],
    )

    result = report.generate(total_columns=5)

    assert result["dataset"]["total_rows"] == 100
    assert result["dataset"]["total_columns"] == 5

    assert result["missing_values"]["total_missing_values"] == 12
    assert result["missing_values"]["rows_with_missing_values"] == 10

    assert result["validation"]["valid_rows"] == 85
    assert result["validation"]["invalid_rows"] == 15

    assert result["duplicates"]["duplicate_rows"] == 8
    assert result["duplicates"]["unique_rows"] == 92

    assert result["anomalies"]["anomaly_rows"] == 4
    assert result["anomalies"]["normal_rows"] == 96


def test_available_reports(sample_reports):
    report = DataQualityReport(
        missing_report=sample_reports["missing"],
        validation_report=sample_reports["validation"],
    )

    result = report.generate()

    assert result["available_reports"] == {
        "missing_values": True,
        "validation": True,
        "duplicates": False,
        "anomalies": False,
    }


def test_empty_report():
    report = DataQualityReport()

    result = report.generate()

    assert result["dataset"]["total_rows"] is None
    assert result["missing_values"]["total_missing_values"] == 0

    assert result["available_reports"] == {
        "missing_values": False,
        "validation": False,
        "duplicates": False,
        "anomalies": False,
    }


def test_inconsistent_total_rows(sample_reports):
    sample_reports["anomalies"]["total_rows"] = 90

    report = DataQualityReport(
        missing_report=sample_reports["missing"],
        anomaly_report=sample_reports["anomalies"],
    )

    with pytest.raises(ValueError):
        report.generate()


def test_invalid_report_type():
    with pytest.raises(TypeError):
        DataQualityReport(missing_report="invalid")


@pytest.mark.parametrize("value", [-1, 1.5, "5", True])
def test_invalid_total_columns(value):
    report = DataQualityReport()

    with pytest.raises(ValueError):
        report.generate(total_columns=value)


def test_valid_zero_columns():
    report = DataQualityReport()

    result = report.generate(total_columns=0)

    assert result["dataset"]["total_columns"] == 0


def test_last_report_is_updated(sample_reports):
    report = DataQualityReport(
        missing_report=sample_reports["missing"]
    )

    result = report.generate(total_columns=2)

    assert report.last_report == result


def test_input_reports_are_not_modified(sample_reports):
    original = deepcopy(sample_reports)

    report = DataQualityReport(
        missing_report=sample_reports["missing"],
        validation_report=sample_reports["validation"],
        duplicate_report=sample_reports["duplicates"],
        anomaly_report=sample_reports["anomalies"],
    )

    report.generate()

    assert sample_reports == original


def test_returned_report_is_independent(sample_reports):
    report = DataQualityReport(
        missing_report=sample_reports["missing"]
    )

    result = report.generate()

    result["missing_values"]["columns"]["age"]["missing_count"] = 999

    assert (
        report.last_report["missing_values"]["columns"]["age"][
            "missing_count"
        ]
        == 7
    )
