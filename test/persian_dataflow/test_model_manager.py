
import json

import numpy as np
import pytest

pytest.importorskip("joblib")
sklearn = pytest.importorskip("sklearn")

from sklearn.ensemble import RandomForestClassifier

from persian_dataflow.ml.model_manager import ModelManager


@pytest.fixture
def manager(tmp_path):
    return ModelManager(tmp_path / "models")


@pytest.fixture
def trained_model():
    X = np.array([
        [1, 2],
        [2, 3],
        [8, 9],
        [9, 10],
    ])
    y = np.array([0, 0, 1, 1])

    model = RandomForestClassifier(
        n_estimators=10,
        random_state=42,
    )
    model.fit(X, y)

    return model


def test_save_model(manager, trained_model):
    record = manager.save_model(
        trained_model,
        "random_forest",
    )

    assert record["model_name"] == "random_forest"
    assert record["version_number"] == 1

    version_dir = (
        manager.models_dir
        / "random_forest"
        / "version_1"
    )

    assert (version_dir / "model.joblib").is_file()
    assert (version_dir / "metadata.json").is_file()


def test_load_model(manager, trained_model):
    manager.save_model(
        trained_model,
        "random_forest",
    )

    loaded = manager.load_model(
        "random_forest",
        trusted=True,
    )

    X = np.array([
        [1, 2],
        [2, 3],
        [8, 9],
        [9, 10],
    ])

    assert np.array_equal(
        trained_model.predict(X),
        loaded.predict(X),
    )


def test_loading_requires_trust(manager, trained_model):
    manager.save_model(
        trained_model,
        "random_forest",
    )

    with pytest.raises(PermissionError):
        manager.load_model("random_forest")


def test_version_increment(manager, trained_model):
    manager.save_model(
        trained_model,
        "random_forest",
    )

    manager.save_model(
        trained_model,
        "random_forest",
    )

    assert manager.list_versions("random_forest") == [1, 2]


def test_latest_version_is_loaded(manager, trained_model):
    first = RandomForestClassifier(
        n_estimators=5,
        random_state=1,
    )
    second = RandomForestClassifier(
        n_estimators=20,
        random_state=2,
    )

    X = np.array([[1], [2], [8], [9]])
    y = np.array([0, 0, 1, 1])

    first.fit(X, y)
    second.fit(X, y)

    manager.save_model(first, "classifier")
    manager.save_model(second, "classifier")

    loaded = manager.load_model(
        "classifier",
        trusted=True,
    )

    assert loaded.n_estimators == 20


def test_load_specific_version(manager):
    first = RandomForestClassifier(
        n_estimators=5,
        random_state=1,
    )
    second = RandomForestClassifier(
        n_estimators=20,
        random_state=2,
    )

    X = np.array([[1], [2], [8], [9]])
    y = np.array([0, 0, 1, 1])

    first.fit(X, y)
    second.fit(X, y)

    manager.save_model(first, "classifier")
    manager.save_model(second, "classifier")

    loaded = manager.load_model(
        "classifier",
        version_number=1,
        trusted=True,
    )

    assert loaded.n_estimators == 5


def test_save_metadata(manager, trained_model):
    manager.save_model(
        trained_model,
        "classifier",
        description="Test model",
        metadata={"dataset": "demo"},
    )

    record = manager.get_metadata("classifier")

    assert record["description"] == "Test model"
    assert record["metadata"]["dataset"] == "demo"


def test_metadata_is_independent(manager, trained_model):
    manager.save_model(
        trained_model,
        "classifier",
        metadata={"dataset": "demo"},
    )

    record = manager.get_metadata("classifier")
    record["metadata"]["dataset"] = "changed"

    saved = manager.get_metadata("classifier")

    assert saved["metadata"]["dataset"] == "demo"


def test_list_models(manager, trained_model):
    manager.save_model(trained_model, "model_a")
    manager.save_model(trained_model, "model_b")

    result = manager.list_models()

    assert len(result) == 2
    assert result[0]["model_name"] == "model_a"
    assert result[1]["model_name"] == "model_b"


def test_len(manager, trained_model):
    manager.save_model(trained_model, "model_a")
    manager.save_model(trained_model, "model_a")
    manager.save_model(trained_model, "model_b")

    assert len(manager) == 3


def test_invalid_model_name(manager):
    with pytest.raises(ValueError):
        manager.save_model(
            object(),
            "../outside",
        )


def test_invalid_version_number(manager):
    with pytest.raises(ValueError):
        manager._get_version_dir(
            "classifier",
            -1,
        )


def test_invalid_version_type(manager):
    with pytest.raises(ValueError):
        manager._get_version_dir(
            "classifier",
            True,
        )


def test_load_missing_model(manager):
    with pytest.raises(FileNotFoundError):
        manager.load_model(
            "missing",
            trusted=True,
        )


def test_invalid_description(manager, trained_model):
    with pytest.raises(TypeError):
        manager.save_model(
            trained_model,
            "classifier",
            description=123,
        )


def test_invalid_metadata_type(manager, trained_model):
    with pytest.raises(TypeError):
        manager.save_model(
            trained_model,
            "classifier",
            metadata=["invalid"],
        )


def test_non_json_metadata(manager, trained_model):
    with pytest.raises(TypeError):
        manager.save_model(
            trained_model,
            "classifier",
            metadata={"invalid": object()},
        )

    assert manager.list_versions("classifier") == []


def test_corrupted_metadata(manager, trained_model):
    manager.save_model(trained_model, "classifier")

    metadata_path = (
        manager.models_dir
        / "classifier"
        / "version_1"
        / "metadata.json"
    )

    metadata_path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        manager.get_metadata("classifier")


def test_metadata_version_mismatch(manager, trained_model):
    manager.save_model(trained_model, "classifier")

    metadata_path = (
        manager.models_dir
        / "classifier"
        / "version_1"
        / "metadata.json"
    )

    record = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    record["version_number"] = 99

    metadata_path.write_text(
        json.dumps(record),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        manager.get_metadata("classifier")
