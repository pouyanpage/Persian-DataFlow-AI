
import numpy as np
import pandas as pd
import pytest
import torch

from torch import nn

from persian_dataflow.deep_learning import CheckpointManager
from persian_dataflow.operators.deep_learning import NeuralModelPredictor


class SimpleClassifier(nn.Module):

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)

    def forward(self, x):
        return self.linear(x)


class MemoryStorage:

    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.output = None

    def read(self, output_type):
        assert output_type == "dataframe"
        return self.dataframe

    def write(self, data):
        self.output = data


@pytest.fixture
def checkpoint_setup(tmp_path):

    model = SimpleClassifier()

    with torch.no_grad():
        model.linear.weight.copy_(
            torch.tensor([
                [1.0, 0.0],
                [0.0, 1.0],
            ])
        )
        model.linear.bias.zero_()

    manager = CheckpointManager(tmp_path / "checkpoints")

    manager.save_checkpoint(
        model_name="test_model",
        model=model,
        epoch=2,
        metadata={
            "algorithm": "PyTorch",
            "feature_columns": ["feature_a", "feature_b"],
            "target_column": "label",
        },
        training_state={
            "classes": ["negative", "positive"],
            "feature_columns": ["feature_a", "feature_b"],
            "target_column": "label",
            "history": [],
        },
    )

    return tmp_path / "checkpoints"


@pytest.fixture
def input_dataframe():

    return pd.DataFrame({
        "feature_a": [5.0, 0.0, 3.0, 0.0],
        "feature_b": [0.0, 5.0, 0.0, 3.0],
        "extra": [10, 20, 30, 40],
    })


def make_predictor(checkpoints_dir, **kwargs):

    return NeuralModelPredictor(
        model_name="test_model",
        model=SimpleClassifier(),
        checkpoints_dir=str(checkpoints_dir),
        **kwargs,
    )


def test_successful_prediction(
    checkpoint_setup,
    input_dataframe,
):

    storage = MemoryStorage(input_dataframe)

    predictor = make_predictor(checkpoint_setup)

    predictor.run(storage)

    assert storage.output is not None
    assert "prediction" in storage.output.columns

    assert storage.output["prediction"].tolist() == [
        "negative",
        "positive",
        "negative",
        "positive",
    ]

    assert len(storage.output) == 4


def test_prediction_with_probabilities(
    checkpoint_setup,
    input_dataframe,
):

    storage = MemoryStorage(input_dataframe)

    predictor = make_predictor(
        checkpoint_setup,
        probability_column="probabilities",
    )

    predictor.run(storage)

    probabilities = storage.output["probabilities"].tolist()

    assert len(probabilities) == 4

    for row in probabilities:
        assert set(row) == {"negative", "positive"}
        assert sum(row.values()) == pytest.approx(1.0)
        assert all(0.0 <= value <= 1.0 for value in row.values())


def test_prediction_uses_batches(
    checkpoint_setup,
    input_dataframe,
):

    storage = MemoryStorage(input_dataframe)

    predictor = make_predictor(
        checkpoint_setup,
        batch_size=2,
    )

    predictor.run(storage)

    assert len(storage.output) == 4
    assert predictor.last_report["batch_size"] == 2


def test_original_dataframe_is_not_modified(
    checkpoint_setup,
    input_dataframe,
):

    original = input_dataframe.copy(deep=True)

    storage = MemoryStorage(input_dataframe)

    predictor = make_predictor(checkpoint_setup)

    predictor.run(storage)

    pd.testing.assert_frame_equal(
        input_dataframe,
        original,
    )


def test_missing_feature_column(
    checkpoint_setup,
):

    dataframe = pd.DataFrame({
        "feature_a": [1.0, 2.0],
    })

    storage = MemoryStorage(dataframe)

    predictor = make_predictor(checkpoint_setup)

    with pytest.raises(ValueError, match="Missing feature columns"):
        predictor.run(storage)


def test_non_numeric_feature(
    checkpoint_setup,
):

    dataframe = pd.DataFrame({
        "feature_a": ["a", "b"],
        "feature_b": [1.0, 2.0],
    })

    storage = MemoryStorage(dataframe)

    predictor = make_predictor(checkpoint_setup)

    with pytest.raises(TypeError, match="must be numeric"):
        predictor.run(storage)


def test_missing_feature_value(
    checkpoint_setup,
):

    dataframe = pd.DataFrame({
        "feature_a": [1.0, np.nan],
        "feature_b": [2.0, 3.0],
    })

    storage = MemoryStorage(dataframe)

    predictor = make_predictor(checkpoint_setup)

    with pytest.raises(ValueError, match="missing values"):
        predictor.run(storage)


def test_infinite_feature_value(
    checkpoint_setup,
):

    dataframe = pd.DataFrame({
        "feature_a": [1.0, np.inf],
        "feature_b": [2.0, 3.0],
    })

    storage = MemoryStorage(dataframe)

    predictor = make_predictor(checkpoint_setup)

    with pytest.raises(ValueError, match="infinite"):
        predictor.run(storage)


def test_prediction_column_collision(
    checkpoint_setup,
):

    dataframe = pd.DataFrame({
        "feature_a": [1.0],
        "feature_b": [2.0],
        "prediction": [0],
    })

    storage = MemoryStorage(dataframe)

    predictor = make_predictor(checkpoint_setup)

    with pytest.raises(ValueError, match="already exists"):
        predictor.run(storage)


def test_probability_column_collision(
    checkpoint_setup,
):

    dataframe = pd.DataFrame({
        "feature_a": [1.0],
        "feature_b": [2.0],
        "probabilities": [{}],
    })

    storage = MemoryStorage(dataframe)

    predictor = make_predictor(
        checkpoint_setup,
        probability_column="probabilities",
    )

    with pytest.raises(ValueError, match="already exists"):
        predictor.run(storage)


def test_invalid_batch_size(checkpoint_setup):

    with pytest.raises(ValueError, match="batch_size must be positive"):
        make_predictor(
            checkpoint_setup,
            batch_size=0,
        )


def test_invalid_device(checkpoint_setup):

    with pytest.raises(ValueError, match="device"):
        make_predictor(
            checkpoint_setup,
            device="tpu",
        )


def test_cuda_unavailable(
    checkpoint_setup,
    input_dataframe,
    monkeypatch,
):

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    storage = MemoryStorage(input_dataframe)

    predictor = make_predictor(
        checkpoint_setup,
        device="cuda",
    )

    with pytest.raises(RuntimeError, match="CUDA"):
        predictor.run(storage)


def test_last_report(
    checkpoint_setup,
    input_dataframe,
):

    storage = MemoryStorage(input_dataframe)

    predictor = make_predictor(checkpoint_setup, device="cpu")

    predictor.run(storage)

    assert predictor.last_report["model_name"] == "test_model"
    assert predictor.last_report["version_number"] == 1
    assert predictor.last_report["rows_predicted"] == 4
    assert predictor.last_report["feature_columns"] == [
        "feature_a",
        "feature_b",
    ]
    assert predictor.last_report["classes"] == [
        "negative",
        "positive",
    ]
    assert predictor.last_report["device"] == "cpu"


def test_empty_dataframe(
    checkpoint_setup,
):

    dataframe = pd.DataFrame(
        columns=["feature_a", "feature_b"]
    )

    storage = MemoryStorage(dataframe)

    predictor = make_predictor(checkpoint_setup)

    with pytest.raises(ValueError, match="empty"):
        predictor.run(storage)


def test_incompatible_model_architecture(
    checkpoint_setup,
    input_dataframe,
):

    class IncompatibleClassifier(nn.Module):

        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3, 2)

        def forward(self, x):
            return self.linear(x)

    storage = MemoryStorage(input_dataframe)

    predictor = NeuralModelPredictor(
        model_name="test_model",
        model=IncompatibleClassifier(),
        checkpoints_dir=str(checkpoint_setup),
    )

    with pytest.raises(ValueError, match="incompatible"):
        predictor.run(storage)


def test_explicit_checkpoint_version(
    checkpoint_setup,
    input_dataframe,
):

    manager = CheckpointManager(checkpoint_setup)

    model = SimpleClassifier()

    manager.save_checkpoint(
        model_name="test_model",
        model=model,
        epoch=4,
        metadata={
            "feature_columns": ["feature_a", "feature_b"],
        },
        training_state={
            "classes": ["no", "yes"],
            "feature_columns": ["feature_a", "feature_b"],
            "target_column": "label",
        },
    )

    storage = MemoryStorage(input_dataframe)

    predictor = make_predictor(
        checkpoint_setup,
        version_number=1,
    )

    predictor.run(storage)

    assert predictor.last_report["version_number"] == 1
