
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from persian_dataflow.operators.ml import (
    ModelTrainer,
    ModelPredictor,
)


class FakeStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe.copy()
        self.written = None

    def read(self, output_type):
        assert output_type == "dataframe"
        return self.dataframe.copy()

    def write(self, data):
        self.written = data.copy()


@pytest.fixture
def dataframe():
    return pd.DataFrame({
        "feature_1": list(range(1, 21)),
        "feature_2": list(range(2, 22)),
        "target": [0] * 10 + [1] * 10,
    })


@pytest.fixture
def trained_manager(tmp_path, dataframe):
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

    return models_dir


@pytest.fixture
def predictor(trained_manager):
    return ModelPredictor(
        model_name="classifier",
        models_dir=trained_manager,
        trusted=True,
    )


def test_predict_success(predictor, dataframe):
    storage = FakeStorage(dataframe)

    predictor.run(storage=storage)

    assert storage.written is not None
    assert "prediction" in storage.written.columns
    assert len(storage.written["prediction"]) == len(dataframe)

    assert predictor.last_report["rows_predicted"] == len(dataframe)


def test_predict_with_probabilities(trained_manager, dataframe):
    predictor = ModelPredictor(
        model_name="classifier",
        models_dir=trained_manager,
        trusted=True,
        probability_column="probabilities",
    )

    storage = FakeStorage(dataframe)
    predictor.run(storage=storage)

    assert "probabilities" in storage.written.columns

    for probabilities in storage.written["probabilities"]:
        assert isinstance(probabilities, dict)
        assert abs(sum(probabilities.values()) - 1.0) < 1e-8


def test_predict_specific_version(trained_manager, dataframe):
    predictor = ModelPredictor(
        model_name="classifier",
        models_dir=trained_manager,
        version_number=1,
        trusted=True,
    )

    storage = FakeStorage(dataframe)
    predictor.run(storage=storage)

    assert predictor.last_report["version_number"] == 1


def test_missing_feature_column(predictor, dataframe):
    storage = FakeStorage(
        dataframe.drop(columns=["feature_1"])
    )

    with pytest.raises(ValueError, match="Missing feature columns"):
        predictor.run(storage=storage)


def test_non_numeric_feature(predictor, dataframe):
    dataframe["feature_1"] = dataframe["feature_1"].astype(str)
    storage = FakeStorage(dataframe)

    with pytest.raises(TypeError, match="must be numeric"):
        predictor.run(storage=storage)


def test_missing_feature_values(predictor, dataframe):
    dataframe.loc[0, "feature_1"] = np.nan
    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="missing values"):
        predictor.run(storage=storage)


def test_existing_prediction_column(predictor, dataframe):
    dataframe["prediction"] = 0
    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="already exists"):
        predictor.run(storage=storage)


def test_empty_dataframe(predictor):
    storage = FakeStorage(pd.DataFrame())

    with pytest.raises(ValueError, match="empty DataFrame"):
        predictor.run(storage=storage)


def test_trusted_flag_required(trained_manager):
    with pytest.raises(PermissionError, match="trusted=True"):
        ModelPredictor(
            model_name="classifier",
            models_dir=trained_manager,
        )


def test_missing_model(trained_manager, dataframe):
    predictor = ModelPredictor(
        model_name="missing_model",
        models_dir=trained_manager,
        trusted=True,
    )

    storage = FakeStorage(dataframe)

    with pytest.raises(FileNotFoundError):
        predictor.run(storage=storage)


def test_input_dataframe_is_not_modified(predictor, dataframe):
    original = dataframe.copy(deep=True)
    storage = FakeStorage(dataframe)

    predictor.run(storage=storage)

    pd.testing.assert_frame_equal(
        storage.dataframe,
        original,
    )


def test_probability_column_collision(trained_manager, dataframe):
    predictor = ModelPredictor(
        model_name="classifier",
        models_dir=trained_manager,
        trusted=True,
        probability_column="target",
    )

    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="already exists"):
        predictor.run(storage=storage)
