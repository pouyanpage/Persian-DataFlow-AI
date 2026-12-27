
import json

import pandas as pd
import pytest

from dataflow.utils.storage import FileStorage

import persian_dataflow.operators
from persian_dataflow.pipelines.persian_pipeline import PersianPipeline

from persian_dataflow.storage import (
    DatasetMetadata,
    DatasetManager,
    DatasetStorage,
    VersionManager,
)


@pytest.mark.cpu
def test_complete_ml_pipeline_with_dataset_storage(tmp_path):
    # --------------------------------------------------
    # 1. Prepare input dataset
    # --------------------------------------------------

    input_path = tmp_path / "input.jsonl"
    output_dir = tmp_path / "outputs"
    metadata_dir = tmp_path / "metadata"
    versions_dir = tmp_path / "versions"
    models_dir = tmp_path / "models"
    report_path = tmp_path / "evaluation" / "report.json"

    output_dir.mkdir()

    input_dataframe = pd.DataFrame({
        "feature_1": [
            1, 2, 3, 4, 5,
            6, 7, 8, 9, 10,
            11, 12, 13, 14, 15,
            16, 17, 18, 19, 20,
        ],
        "feature_2": [
            2, 1, 4, 3, 6,
            5, 8, 7, 10, 9,
            12, 11, 14, 13, 16,
            15, 18, 17, 20, 19,
        ],
        "target": [
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            1, 1, 1, 1, 1,
            1, 1, 1, 1, 1,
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
        name="ml_pipeline_dataset",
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
        file_name_prefix="ml_pipeline",
        cache_type="jsonl",
    )

    storage = DatasetStorage(
        storage=file_storage,
        metadata=metadata,
        dataset_manager=manager,
        version_manager=version_manager,
    )

    # --------------------------------------------------
    # 4. Build complete ML pipeline
    # --------------------------------------------------

    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "ModelTrainer",
                "args": {
                    "model_name": "integration_classifier",
                    "feature_columns": [
                        "feature_1",
                        "feature_2",
                    ],
                    "target_column": "target",
                    "models_dir": str(models_dir),
                    "test_size": 0.25,
                    "random_state": 42,
                    "n_estimators": 30,
                },
            },
            {
                "name": "ModelPredictor",
                "args": {
                    "model_name": "integration_classifier",
                    "models_dir": str(models_dir),
                    "trusted": True,
                    "prediction_column": "prediction",
                    "probability_column": "probabilities",
                },
            },
            {
                "name": "ModelEvaluator",
                "args": {
                    "model_name": "integration_classifier",
                    "models_dir": str(models_dir),
                    "report_path": str(report_path),
                    "average": "weighted",
                },
            },
        ],
    )

    # --------------------------------------------------
    # 5. Execute pipeline
    # --------------------------------------------------

    pipeline.compile()
    pipeline.forward()

    # --------------------------------------------------
    # 6. Verify final dataset
    # --------------------------------------------------

    output_path = output_dir / "ml_pipeline_step3.jsonl"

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

    assert len(result[result["ml_split"] == "train"]) == 15
    assert len(result[result["ml_split"] == "test"]) == 5

    # --------------------------------------------------
    # 7. Verify model persistence
    # --------------------------------------------------

    model_version_dir = (
    models_dir
    / "integration_classifier"
    / "version_1"
    )

    assert model_version_dir.exists()
    assert (model_version_dir / "model.joblib").exists()
    assert (model_version_dir / "metadata.json").exists()

    # --------------------------------------------------
    # 8. Verify evaluation report
    # --------------------------------------------------

    assert report_path.exists()

    with report_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        evaluation_report = json.load(file)

    assert evaluation_report["model_name"] == (
        "integration_classifier"
    )

    assert evaluation_report["version_number"] == 1

    assert evaluation_report["evaluation_rows"] == 5

    assert evaluation_report["target_column"] == "target"

    assert evaluation_report["prediction_column"] == "prediction"

    assert set(evaluation_report["metrics"]) == {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
    }

    assert 0 <= evaluation_report["metrics"]["accuracy"] <= 1

    assert len(
        evaluation_report["confusion_matrix"]["matrix"]
    ) == 2

    # --------------------------------------------------
    # 9. Verify dataset metadata synchronization
    # --------------------------------------------------

    updated_metadata = manager.get(metadata.dataset_id)

    assert updated_metadata.row_count == 20

    assert updated_metadata.column_count == 6

    assert updated_metadata.columns == list(result.columns)

    # --------------------------------------------------
    # 10. Verify pipeline execution report
    # --------------------------------------------------

    execution_report = pipeline.get_execution_report()

    assert len(execution_report) == 3

    assert [
    item["operator"]
    for item in execution_report
] == [
    "operator_0_ModelTrainer",
    "operator_1_ModelPredictor",
    "operator_2_ModelEvaluator",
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
    # 11. Verify dataset version snapshot
    # --------------------------------------------------

    version = storage.create_version(
        description="Complete ML pipeline integration test"
    )

    assert version["version_number"] == 1

    assert version["snapshot_path"] is not None

    assert (
        versions_dir / version["snapshot_path"]
    ).exists()
