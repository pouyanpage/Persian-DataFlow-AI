import pytest
import torch
import torch.nn as nn

from persian_dataflow.deep_learning import CheckpointManager


@pytest.fixture
def model():
    return nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )


def test_save_and_load_checkpoint(tmp_path, model):

    optimizer = torch.optim.Adam(model.parameters())

    manager = CheckpointManager(
        tmp_path / "checkpoints"
    )

    metadata = manager.save_checkpoint(
        model_name="classifier",
        model=model,
        optimizer=optimizer,
        epoch=5,
        metadata={"algorithm": "MLP"},
        training_state={"loss": 0.25},
    )

    assert metadata["version_number"] == 1
    assert metadata["epoch"] == 5

    checkpoint = manager.load_checkpoint("classifier")

    assert checkpoint["epoch"] == 5
    assert checkpoint["training_state"]["loss"] == 0.25
    assert checkpoint["optimizer_state_dict"] is not None

    new_model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )

    new_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    for original, restored in zip(
        model.parameters(),
        new_model.parameters(),
    ):
        assert torch.equal(original, restored)


def test_checkpoint_versioning(tmp_path, model):

    manager = CheckpointManager(tmp_path / "checkpoints")

    first = manager.save_checkpoint(
        "classifier",
        model,
        epoch=1,
    )

    second = manager.save_checkpoint(
        "classifier",
        model,
        epoch=2,
    )

    assert first["version_number"] == 1
    assert second["version_number"] == 2

    assert manager.list_versions("classifier") == [1, 2]

    assert manager.get_metadata(
        "classifier"
    )["epoch"] == 2


def test_load_specific_version(tmp_path, model):

    manager = CheckpointManager(tmp_path / "checkpoints")

    manager.save_checkpoint("classifier", model, epoch=1)
    manager.save_checkpoint("classifier", model, epoch=2)

    checkpoint = manager.load_checkpoint(
        "classifier",
        version_number=1,
    )

    assert checkpoint["epoch"] == 1


def test_model_name_validation(tmp_path):

    manager = CheckpointManager(tmp_path / "checkpoints")

    with pytest.raises(ValueError):
        manager.list_versions("../outside")


def test_epoch_validation(tmp_path, model):

    manager = CheckpointManager(tmp_path / "checkpoints")

    with pytest.raises(ValueError):
        manager.save_checkpoint(
            "classifier",
            model,
            epoch=-1,
        )


def test_invalid_metadata(tmp_path, model):

    manager = CheckpointManager(tmp_path / "checkpoints")

    with pytest.raises(TypeError):
        manager.save_checkpoint(
            "classifier",
            model,
            metadata={"invalid": object()},
        )


def test_list_models(tmp_path, model):

    manager = CheckpointManager(tmp_path / "checkpoints")

    manager.save_checkpoint("model_a", model)
    manager.save_checkpoint("model_b", model)

    assert manager.list_models() == ["model_a", "model_b"]
    assert len(manager) == 2