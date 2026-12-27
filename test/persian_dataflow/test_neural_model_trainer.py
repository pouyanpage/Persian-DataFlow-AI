
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from persian_dataflow.operators.deep_learning import NeuralModelTrainer
from persian_dataflow.core import OPERATOR_REGISTRY
from persian_dataflow.deep_learning import CheckpointManager


class FakeStorage:

    def __init__(self, dataframe):
        self.dataframe = dataframe.copy(deep=True)
        self.written = None

    def read(self, output_type):
        assert output_type == "dataframe"
        return self.dataframe.copy(deep=True)

    def write(self, data):
        self.written = data.copy(deep=True)
        self.dataframe = data.copy(deep=True)


def create_dataframe(rows=40):

    rng = np.random.default_rng(42)

    labels = np.array([0, 1] * (rows // 2))

    features = np.column_stack([
        labels * 3 + rng.normal(0, 0.3, rows),
        labels * 2 + rng.normal(0, 0.3, rows),
    ])

    return pd.DataFrame({
        "feature_1": features[:, 0],
        "feature_2": features[:, 1],
        "target": labels,
    })


def create_model():

    return nn.Sequential(
        nn.Linear(2, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )


def create_trainer(tmp_path, **kwargs):

    config = {
        "model_name": "test_classifier",
        "model": create_model(),
        "feature_columns": ["feature_1", "feature_2"],
        "target_column": "target",
        "checkpoints_dir": str(tmp_path / "checkpoints"),
        "epochs": 3,
        "batch_size": 8,
        "learning_rate": 0.01,
        "random_state": 42,
        "device": "cpu",
    }

    config.update(kwargs)

    return NeuralModelTrainer(**config)


def test_successful_training_and_checkpoint(tmp_path):

    dataframe = create_dataframe()
    storage = FakeStorage(dataframe)

    trainer = create_trainer(tmp_path)

    trainer.run(storage)

    assert storage.written is not None
    assert "ml_split" in storage.written.columns

    assert set(storage.written["ml_split"]) == {
        "train",
        "test",
    }

    assert trainer.last_report is not None
    assert trainer.last_report["epochs"] == 3
    assert trainer.last_report["train_rows"] > 0
    assert trainer.last_report["test_rows"] > 0
    assert len(trainer.last_report["history"]) == 3

    manager = CheckpointManager(
        tmp_path / "checkpoints"
    )

    checkpoint = manager.load_checkpoint(
        "test_classifier"
    )

    assert checkpoint["epoch"] == 3
    assert checkpoint["model_state_dict"]
    assert checkpoint["optimizer_state_dict"] is not None

    assert checkpoint["training_state"]["classes"] == [0, 1]


def test_training_does_not_modify_original_dataframe(tmp_path):

    dataframe = create_dataframe()
    original = dataframe.copy(deep=True)

    storage = FakeStorage(dataframe)

    trainer = create_trainer(tmp_path)
    trainer.run(storage)

    pd.testing.assert_frame_equal(dataframe, original)


def test_missing_feature_column(tmp_path):

    dataframe = create_dataframe().drop(
        columns=["feature_1"]
    )

    trainer = create_trainer(tmp_path)
    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="Missing required columns"):
        trainer.run(storage)


def test_non_numeric_feature(tmp_path):

    dataframe = create_dataframe()
    dataframe["feature_1"] = "invalid"

    trainer = create_trainer(tmp_path)
    storage = FakeStorage(dataframe)

    with pytest.raises(TypeError, match="numeric"):
        trainer.run(storage)


def test_missing_values(tmp_path):

    dataframe = create_dataframe()
    dataframe.loc[0, "feature_1"] = np.nan

    trainer = create_trainer(tmp_path)
    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="missing values"):
        trainer.run(storage)


def test_single_class_target(tmp_path):

    dataframe = create_dataframe()
    dataframe["target"] = 0

    trainer = create_trainer(tmp_path)
    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="at least two classes"):
        trainer.run(storage)


def test_invalid_model_output_shape(tmp_path):

    dataframe = create_dataframe()

    model = nn.Sequential(
        nn.Linear(2, 1)
    )

    trainer = create_trainer(
        tmp_path,
        model=model,
    )

    storage = FakeStorage(dataframe)

    with pytest.raises(ValueError, match="Model output"):
        trainer.run(storage)


def test_cuda_unavailable(tmp_path):

    if torch.cuda.is_available():
        pytest.skip("CUDA is available.")

    trainer = create_trainer(
        tmp_path,
        device="cuda",
    )

    storage = FakeStorage(create_dataframe())

    with pytest.raises(RuntimeError, match="CUDA"):
        trainer.run(storage)


def test_operator_registry():

    assert "NeuralModelTrainer" in OPERATOR_REGISTRY
    assert (
        OPERATOR_REGISTRY.get("NeuralModelTrainer")
        is NeuralModelTrainer
    )


def test_invalid_configuration(tmp_path):

    with pytest.raises(ValueError, match="test_size"):
        create_trainer(
            tmp_path,
            test_size=1.0,
        )
