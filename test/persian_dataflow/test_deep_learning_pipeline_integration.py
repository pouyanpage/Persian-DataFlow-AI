
import json

import pandas as pd
import pytest
import torch

from torch import nn

from dataflow.utils.storage import FileStorage

import persian_dataflow.operators

from persian_dataflow.pipelines.persian_pipeline import PersianPipeline

from persian_dataflow.storage import (
    DatasetMetadata,
    DatasetManager,
    DatasetStorage,
    VersionManager,
)

from persian_dataflow.deep_learning import CheckpointManager


class IntegrationClassifier(nn.Module):
    """
    Small neural network for binary classification.
    """

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )

    def forward(self, x):
        return self.network(x)


@pytest.mark.cpu
def test_complete_deep_learning_pipeline_with_dataset_storage(tmp_path):

    # --------------------------------------------------
    # 1. Prepare input dataset
    # --------------------------------------------------

    input_path = tmp_path / "input.jsonl"
    output_dir = tmp_path / "outputs"
    metadata_dir = tmp_path / "metadata"
    versions_dir = tmp_path / "versions"
    checkpoints_dir = tmp_path / "checkpoints"

    output_dir.mkdir()

    input_dataframe = pd.DataFrame({
        "feature_1": [
            float(i) for i in range(40)
        ],
        "feature_2": [
            float(i % 5) for i in range(40)
        ],
        "target": [
            0 if i < 20 else 1
            for i in range(40)
        ],
    })

    input_dataframe.to_json(
        input_path,
        orient="records",
        lines=True,
    )

    # --------------------------------------------------
    # 2. Register dataset
    # --------------------------------------------------

    metadata = DatasetMetadata.from_dataframe(
        input_dataframe,
        name="deep_learning_pipeline_dataset",
        storage_format="jsonl",
        storage_path=str(input_path),
    )

    manager = DatasetManager(
        metadata_dir=str(metadata_dir)
    )

    manager.register(metadata)

    version_manager = VersionManager(
        versions_dir=str(versions_dir)
    )

    # --------------------------------------------------
    # 3. Create DatasetStorage
    # --------------------------------------------------

    file_storage = FileStorage(
        first_entry_file_name=str(input_path),
        cache_path=str(output_dir),
        file_name_prefix="dl_pipeline",
        cache_type="jsonl",
    )

    storage = DatasetStorage(
        storage=file_storage,
        metadata=metadata,
        dataset_manager=manager,
        version_manager=version_manager,
    )

    # --------------------------------------------------
    # 4. Define model architecture
    # --------------------------------------------------

    training_model = IntegrationClassifier()

    prediction_model = IntegrationClassifier()

    # --------------------------------------------------
    # 5. Build Deep Learning pipeline
    # --------------------------------------------------

    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "NeuralModelTrainer",
                "args": {
                    "model_name": "integration_neural_classifier",
                    "model": training_model,
                    "feature_columns": [
                        "feature_1",
                        "feature_2",
                    ],
                    "target_column": "target",
                    "checkpoints_dir": str(checkpoints_dir),
                    "test_size": 0.25,
                    "random_state": 42,
                    "epochs": 5,
                    "batch_size": 8,
                    "learning_rate": 0.01,
                    "device": "cpu",
                },
            },
            {
                "name": "NeuralModelPredictor",
                "args": {
                    "model_name": "integration_neural_classifier",
                    "model": prediction_model,
                    "checkpoints_dir": str(checkpoints_dir),
                    "device": "cpu",
                    "prediction_column": "prediction",
                    "probability_column": "probabilities",
                    "batch_size": 8,
                },
            },
        ],
    )

    # --------------------------------------------------
    # 6. Execute pipeline
    # --------------------------------------------------

    pipeline.compile()
    pipeline.forward()

    # --------------------------------------------------
    # 7. Verify final dataset
    # --------------------------------------------------

    output_path = output_dir / "dl_pipeline_step2.jsonl"

    assert output_path.exists()

    result = pd.read_json(
        output_path,
        lines=True,
    )

    assert len(result) == len(input_dataframe)

    assert {
        "feature_1",
        "feature_2",
        "target",
        "ml_split",
        "prediction",
        "probabilities",
    }.issubset(result.columns)

    assert set(result["ml_split"].unique()) == {
        "train",
        "test",
    }

    assert result["prediction"].notna().all()

    assert result["probabilities"].notna().all()

    assert set(result["prediction"].unique()).issubset({
        0,
        1,
    })

    assert len(result[result["ml_split"] == "train"]) == 30

    assert len(result[result["ml_split"] == "test"]) == 10

    # --------------------------------------------------
    # 8. Verify probability outputs
    # --------------------------------------------------

    for probabilities in result["probabilities"]:

        assert isinstance(probabilities, dict)

        assert set(probabilities) == {"0", "1"}

        assert sum(probabilities.values()) == pytest.approx(
            1.0,
            abs=1e-5,
        )

        assert all(
            0.0 <= value <= 1.0
            for value in probabilities.values()
        )

    # --------------------------------------------------
    # 9. Verify checkpoint persistence
    # --------------------------------------------------

    checkpoint_manager = CheckpointManager(
        checkpoints_dir=str(checkpoints_dir)
    )

    versions = checkpoint_manager.list_versions(
        "integration_neural_classifier"
    )

    assert versions == [1]

    checkpoint = checkpoint_manager.load_checkpoint(
        model_name="integration_neural_classifier",
        version_number=1,
        map_location="cpu",
    )

    assert checkpoint["epoch"] == 5

    assert checkpoint["metadata"]["model_name"] == (
        "integration_neural_classifier"
    )

    assert checkpoint["training_state"]["classes"] == [0, 1]

    assert checkpoint["training_state"]["feature_columns"] == [
        "feature_1",
        "feature_2",
    ]

    # --------------------------------------------------
    # 10. Verify dataset metadata synchronization
    # --------------------------------------------------

    updated_metadata = manager.get(metadata.dataset_id)

    assert updated_metadata.row_count == 40

    assert updated_metadata.column_count == 6

    assert updated_metadata.columns == list(result.columns)

    # --------------------------------------------------
    # 11. Verify pipeline execution report
    # --------------------------------------------------

    execution_report = pipeline.get_execution_report()

    assert len(execution_report) == 2

    assert [
        item["operator"]
        for item in execution_report
    ] == [
        "operator_0_NeuralModelTrainer",
        "operator_1_NeuralModelPredictor",
    ]

    assert all(
        item["status"] == "success"
        for item in execution_report
    )

    assert all(
        item["duration_seconds"] is not None
        for item in execution_report
    )

    # --------------------------------------------------
    # 12. Verify dataset version snapshot
    # --------------------------------------------------

    version = storage.create_version(
        description="Complete Deep Learning pipeline integration test"
    )

    assert version["version_number"] == 1

    assert version["snapshot_path"] is not None

    assert (
        versions_dir / version["snapshot_path"]
    ).exists()
