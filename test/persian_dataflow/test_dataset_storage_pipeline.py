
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
def test_dataset_storage_with_persian_pipeline(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_dir = tmp_path / "outputs"
    metadata_dir = tmp_path / "metadata"
    versions_dir = tmp_path / "versions"

    output_dir.mkdir()

    input_dataframe = pd.DataFrame({
        "text": ["\u064a \u0643 123\x00"]
    })

    input_dataframe.to_json(
        input_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    # Create and register dataset metadata.
    metadata = DatasetMetadata.from_dataframe(
        input_dataframe,
        name="persian_pipeline_dataset",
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

    # Create upstream FileStorage.
    file_storage = FileStorage(
        first_entry_file_name=str(input_path),
        cache_path=str(output_dir),
        file_name_prefix="dataset_pipeline",
        cache_type="jsonl",
    )

    # Wrap FileStorage with DatasetStorage.
    storage = DatasetStorage(
        storage=file_storage,
        metadata=metadata,
        dataset_manager=manager,
        version_manager=version_manager,
    )

    # Build the actual PersianPipeline.
    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "PersianTextNormalizer",
                "args": {"digit_mode": "persian"},
                "runtime_args": {
                    "input_key": "text",
                    "output_key": "normalized_text",
                },
            },
            {
                "name": "PersianTextCleaner",
                "args": {},
                "runtime_args": {
                    "input_key": "normalized_text",
                    "output_key": "cleaned_text",
                },
            },
        ],
    )

    pipeline.compile()
    pipeline.forward()

    # Verify final output.
    output_path = output_dir / "dataset_pipeline_step2.jsonl"

    assert output_path.exists()

    result = pd.read_json(
        output_path,
        lines=True,
    )

    assert result["text"].iloc[0] == "\u064a \u0643 123\x00"

    assert result["normalized_text"].iloc[0] == (
        "\u06cc \u06a9 \u06f1\u06f2\u06f3\x00"
    )

    assert result["cleaned_text"].iloc[0] == (
        "\u06cc \u06a9 \u06f1\u06f2\u06f3"
    )

    # Verify metadata synchronization.
    updated_metadata = manager.get(metadata.dataset_id)

    assert updated_metadata.row_count == 1
    assert updated_metadata.column_count == 3

    assert updated_metadata.columns == [
        "text",
        "normalized_text",
        "cleaned_text",
    ]

    # Verify execution report.
    report = pipeline.get_execution_report()

    assert len(report) == 2
    assert all(item["status"] == "success" for item in report)

    # Verify explicit version creation.
    # The final operator storage is at step 1,
    # so its next output is step 2.
    version = version_manager.create_version(
    metadata=updated_metadata,
    description="Persian pipeline integration test",
    data_path=str(output_path),
)

    assert version["version_number"] == 1
    assert version["snapshot_path"] is not None

    snapshot_path = (
    versions_dir / version["snapshot_path"]
    )

    assert snapshot_path.exists()

    assert version is not None

    versions = version_manager.list_versions(metadata.dataset_id)

    assert len(versions) == 1
