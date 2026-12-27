
import pandas as pd
import pytest

from dataflow.utils.storage import DataFlowStorage

from persian_dataflow import AnomalyDetector


class MemoryStorage(DataFlowStorage):
    """In-memory storage for testing operators."""

    def __init__(self, dataframe):
        self.dataframe = dataframe.copy()

    def get_keys_from_dataframe(self):
        return list(self.dataframe.columns)

    def read(self, output_type):
        if output_type != "dataframe":
            raise ValueError(
                f"Unsupported output type: {output_type}"
            )

        return self.dataframe.copy()

    def write(self, data):
        self.dataframe = data.copy()


def run_operator(dataframe, operator):
    storage = MemoryStorage(dataframe)

    operator.run(storage)

    return storage.dataframe, operator.last_report


def test_detects_numeric_outlier():
    dataframe = pd.DataFrame({
        "age": [20, 21, 22, 23, 100]
    })

    result, report = run_operator(
        dataframe,
        AnomalyDetector()
    )

    assert result["has_anomaly"].tolist() == [
        False, False, False, False, True
    ]

    assert report["anomaly_rows"] == 1
    assert report["normal_rows"] == 4


def test_detects_outlier_in_selected_columns():
    dataframe = pd.DataFrame({
        "age": [20, 21, 22, 23, 100],
        "score": [10, 11, 12, 13, 14],
    })

    result, report = run_operator(
        dataframe,
        AnomalyDetector(columns=["age"])
    )

    assert result["has_anomaly"].tolist() == [
        False, False, False, False, True
    ]

    assert report["checked_columns"] == ["age"]


def test_ignores_missing_values():
    dataframe = pd.DataFrame({
        "age": [20, 21, None, 22, 23]
    })

    result, report = run_operator(
        dataframe,
        AnomalyDetector()
    )

    assert result["has_anomaly"].tolist() == [
        False, False, False, False, False
    ]

    assert report["columns"]["age"]["valid_count"] == 4


def test_custom_iqr_factor():
    dataframe = pd.DataFrame({
        "value": [1, 2, 3, 4, 100]
    })

    result, report = run_operator(
        dataframe,
        AnomalyDetector(factor=1.0)
    )

    assert result["has_anomaly"].iloc[-1]
    assert report["factor"] == 1.0


def test_invalid_factor_type():
    with pytest.raises(TypeError):
        AnomalyDetector(factor="1.5")


def test_invalid_factor_value():
    with pytest.raises(ValueError):
        AnomalyDetector(factor=0)


def test_invalid_columns_type():
    with pytest.raises(TypeError):
        AnomalyDetector(columns=123)


def test_empty_columns():
    with pytest.raises(ValueError):
        AnomalyDetector(columns=[])


def test_duplicate_columns():
    with pytest.raises(ValueError):
        AnomalyDetector(columns=["age", "age"])


def test_non_numeric_column():
    dataframe = pd.DataFrame({
        "name": ["Ali", "Sara", "Reza"]
    })

    with pytest.raises(ValueError):
        run_operator(
            dataframe,
            AnomalyDetector()
        )


def test_selected_non_numeric_column():
    dataframe = pd.DataFrame({
        "name": ["Ali", "Sara", "Reza"]
    })

    with pytest.raises(TypeError):
        run_operator(
            dataframe,
            AnomalyDetector(columns=["name"])
        )


def test_missing_selected_column():
    dataframe = pd.DataFrame({
        "age": [20, 21, 22]
    })

    with pytest.raises(KeyError):
        run_operator(
            dataframe,
            AnomalyDetector(columns=["salary"])
        )


def test_output_column_conflict():
    dataframe = pd.DataFrame({
        "age": [20, 21, 22],
        "has_anomaly": [False, False, False],
    })

    with pytest.raises(ValueError):
        run_operator(
            dataframe,
            AnomalyDetector()
        )


def test_invalid_flag_column():
    with pytest.raises(ValueError):
        AnomalyDetector(flag_column=" ")


def test_all_missing_values():
    dataframe = pd.DataFrame({
        "age": [None, None, None]
    })

    result, report = run_operator(
        dataframe,
        AnomalyDetector()
    )

    assert result["has_anomaly"].tolist() == [
        False, False, False
    ]

    assert report["columns"]["age"]["valid_count"] == 0
    assert report["columns"]["age"]["anomaly_count"] == 0


def test_report_percentages():
    dataframe = pd.DataFrame({
        "age": [20, 21, 22, 23, 100]
    })

    _, report = run_operator(
        dataframe,
        AnomalyDetector()
    )

    assert report["anomaly_percentage"] == 20.0

    assert (
        report["columns"]["age"]["anomaly_percentage"]
        == 20.0
    )
