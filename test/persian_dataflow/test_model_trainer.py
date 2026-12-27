
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from persian_dataflow.operators.ml import ModelTrainer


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
        "feature_1": [
            1, 2, 3, 4, 5,
            6, 7, 8, 9, 10,
            11, 12, 13, 14, 15,
            16, 17, 18, 19, 20,
        ],
        "feature_2": [
            2, 3, 4, 5, 6,
            7, 8, 9, 10, 11,
            12, 13, 14, 15, 16,
            17, 18, 19, 20, 21,
        ],
        "target": [
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            1, 1, 1, 1, 1,
            1, 1, 1, 1, 1,
        ],
    })


@pytest.fixture
def trainer(tmp_path):
    return ModelTrainer(
        model_name="test_classifier",
        feature_columns=["feature_1", "feature_2"],
        target_column="target",
        models_dir=str(tmp_path / "models"),
        test_size=0.2,
        random_state=42,
        n_estimators=10,
    )


def test_model_trainer_success(trainer, dataframe):
    storage = FakeStorage(dataframe)

    trainer.run(storage=storage)

    assert storage.written is not None
    assert "ml_split" in storage.written.columns

    assert set(storage.written["ml_split"]) == {
        "train",
        "test",
    }

    assert trainer.last_report is not None
    assert trainer.last_report["model_name"] == "test_classifier"
    assert trainer.last_report["version_number"] == 1
    assert trainer.last_report["train_rows"] == 16
    assert trainer.last_report["test_rows"] == 4


def test_model_was_saved(trainer, dataframe):
    storage = FakeStorage(dataframe)

    trainer.run(storage=storage)

    loaded = trainer.model_manager.load_model(
        "test_classifier",
        trusted=True,
    )

    predictions = loaded.predict(
        dataframe[["feature_1", "feature_2"]]
    )

    assert len(predictions) == len(dataframe)


def test_missing_column(trainer, dataframe):
    storage = FakeStorage(
        dataframe.drop(columns=["feature_1"])
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        trainer.run(storage=storage)


def test_non_numeric_feature(trainer, dataframe):
    dataframe["feature_1"] = dataframe["feature_1"].astype(str)
    storage = FakeStorage(dataframe)

    with pytest.raises(TypeError, match="must be numeric"):
        trainer.run(storage=storage)


def test_missing_values(trainer, dataframe):
    dataframe.loc[0, "feature_1"] = np.nan
    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="missing values"):
        trainer.run(storage=storage)


def test_missing_target_values(trainer, dataframe):
    dataframe.loc[0, "target"] = np.nan
    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="Target column"):
        trainer.run(storage=storage)


def test_existing_split_column(trainer, dataframe):
    dataframe["ml_split"] = "unknown"
    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="already exists"):
        trainer.run(storage=storage)


def test_single_class_target(trainer, dataframe):
    dataframe["target"] = 0
    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="at least two target classes"):
        trainer.run(storage=storage)


def test_insufficient_class_samples(trainer, dataframe):
    dataframe["target"] = [0] * 19 + [1]
    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="at least two samples"):
        trainer.run(storage=storage)


def test_empty_dataframe(trainer):
    storage = FakeStorage(pd.DataFrame())

    with pytest.raises(ValueError, match="empty DataFrame"):
        trainer.run(storage=storage)


def test_input_dataframe_is_not_modified(trainer, dataframe):
    original = dataframe.copy(deep=True)
    storage = FakeStorage(dataframe)

    trainer.run(storage=storage)

    pd.testing.assert_frame_equal(
        storage.dataframe,
        original,
    )
