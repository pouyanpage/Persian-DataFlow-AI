
import json

import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from persian_dataflow.operators.ml import (
    ModelTrainer,
    ModelPredictor,
    ModelEvaluator,
)



class FakeStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe.copy()
        self.written = None

    def read(self, output_type):
        assert output_type == "dataframe"
        return self.dataframe.copy()

    def write(self, data):
        self.dataframe = data.copy()
        self.written = data.copy()


@pytest.fixture
def prepared_data(tmp_path):
    dataframe = pd.DataFrame({
        "feature_1": list(range(1, 21)),
        "feature_2": list(range(2, 22)),
        "target": [0] * 10 + [1] * 10,
    })

    models_dir = str(tmp_path / "models")

    trainer = ModelTrainer(
        model_name="classifier",
        feature_columns=["feature_1", "feature_2"],
        target_column="target",
        models_dir=models_dir,
        n_estimators=10,
        random_state=42,
    )

    storage = FakeStorage(dataframe)
    trainer.run(storage=storage)

    predictor = ModelPredictor(
        model_name="classifier",
        models_dir=models_dir,
        trusted=True,
    )

    predictor.run(storage=storage)

    return {
        "models_dir": models_dir,
        "dataframe": storage.written,
        "tmp_path": tmp_path,
    }


@pytest.fixture
def evaluator(prepared_data):
    return ModelEvaluator(
        model_name="classifier",
        models_dir=prepared_data["models_dir"],
    )


def test_evaluate_success(evaluator, prepared_data):
    storage = FakeStorage(prepared_data["dataframe"])

    evaluator.run(storage=storage)

    report = evaluator.last_report

    assert report is not None
    assert report["model_name"] == "classifier"
    assert report["version_number"] == 1
    assert report["evaluation_rows"] == 4

    assert 0 <= report["metrics"]["accuracy"] <= 1
    assert 0 <= report["metrics"]["precision"] <= 1
    assert 0 <= report["metrics"]["recall"] <= 1
    assert 0 <= report["metrics"]["f1_score"] <= 1


def test_only_test_rows_are_evaluated(evaluator, prepared_data):
    dataframe = prepared_data["dataframe"]
    storage = FakeStorage(dataframe)

    evaluator.run(storage=storage)

    assert evaluator.last_report["evaluation_rows"] == (
        dataframe["ml_split"] == "test"
    ).sum()


def test_confusion_matrix(evaluator, prepared_data):
    storage = FakeStorage(prepared_data["dataframe"])

    evaluator.run(storage=storage)

    matrix = evaluator.last_report["confusion_matrix"]["matrix"]

    assert len(matrix) == 2
    assert all(len(row) == 2 for row in matrix)
    assert sum(sum(row) for row in matrix) == 4


def test_save_json_report(prepared_data):
    report_path = prepared_data["tmp_path"] / "reports" / "evaluation.json"

    evaluator = ModelEvaluator(
        model_name="classifier",
        models_dir=prepared_data["models_dir"],
        report_path=str(report_path),
    )

    storage = FakeStorage(prepared_data["dataframe"])
    evaluator.run(storage=storage)

    assert report_path.is_file()

    saved = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    assert saved["model_name"] == "classifier"
    assert saved["evaluation_rows"] == 4
    assert "accuracy" in saved["metrics"]


def test_missing_prediction_column(evaluator, prepared_data):
    dataframe = prepared_data["dataframe"].drop(
        columns=["prediction"]
    )

    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="Missing required columns"):
        evaluator.run(storage=storage)


def test_missing_split_column(evaluator, prepared_data):
    dataframe = prepared_data["dataframe"].drop(
        columns=["ml_split"]
    )

    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="Missing required columns"):
        evaluator.run(storage=storage)


def test_no_test_rows(evaluator, prepared_data):
    dataframe = prepared_data["dataframe"].copy()
    dataframe["ml_split"] = "train"

    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="No test rows"):
        evaluator.run(storage=storage)


def test_missing_target_values(evaluator, prepared_data):
    dataframe = prepared_data["dataframe"].copy()
    test_index = dataframe.index[
        dataframe["ml_split"] == "test"
    ][0]

    dataframe.loc[test_index, "target"] = None

    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="target column contains missing values"):
        evaluator.run(storage=storage)


def test_missing_prediction_values(evaluator, prepared_data):
    dataframe = prepared_data["dataframe"].copy()
    test_index = dataframe.index[
        dataframe["ml_split"] == "test"
    ][0]

    dataframe.loc[test_index, "prediction"] = None

    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="prediction column"):
        evaluator.run(storage=storage)


def test_input_dataframe_is_not_modified(evaluator, prepared_data):
    dataframe = prepared_data["dataframe"]
    original = dataframe.copy(deep=True)

    storage = FakeStorage(dataframe)
    evaluator.run(storage=storage)

    pd.testing.assert_frame_equal(
        storage.dataframe,
        original,
    )

    pd.testing.assert_frame_equal(
        storage.written,
        original,
    )


def test_invalid_average(prepared_data):
    with pytest.raises(ValueError, match="average"):
        ModelEvaluator(
            model_name="classifier",
            models_dir=prepared_data["models_dir"],
            average="invalid",
        )


def test_report_without_file(prepared_data):
    evaluator = ModelEvaluator(
        model_name="classifier",
        models_dir=prepared_data["models_dir"],
    )

    storage = FakeStorage(prepared_data["dataframe"])
    evaluator.run(storage=storage)

    assert evaluator.last_report is not None
