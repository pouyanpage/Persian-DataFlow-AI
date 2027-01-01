
import pandas as pd
import pytest

from dataflow.core.llm_serving import LLMServingABC
from dataflow.utils.storage import FileStorage

import persian_dataflow.operators

from persian_dataflow.llm import LLMManager
from persian_dataflow.pipelines.persian_pipeline import PersianPipeline
from persian_dataflow.storage import (
    DatasetMetadata,
    DatasetManager,
    DatasetStorage,
    VersionManager,
)


class FakeLLMServing(LLMServingABC):
    """Deterministic LLM service for integration testing."""

    def __init__(self):
        self.calls = []
        self.cleaned_up = False

    def generate_from_input(
        self,
        user_inputs: list[str],
        system_prompt: str,
    ) -> list[str]:
        self.calls.append({
            "user_inputs": user_inputs.copy(),
            "system_prompt": system_prompt,
        })

        return [
            f"پاسخ آزمایشی: {text}"
            for text in user_inputs
        ]

    def start_serving(self):
        pass

    def cleanup(self):
        self.cleaned_up = True


@pytest.mark.cpu
def test_complete_llm_pipeline_with_dataset_storage(tmp_path):

    # --------------------------------------------------
    # 1. Prepare input dataset
    # --------------------------------------------------

    input_path = tmp_path / "input.jsonl"
    output_dir = tmp_path / "outputs"
    metadata_dir = tmp_path / "metadata"
    versions_dir = tmp_path / "versions"

    output_dir.mkdir()

    input_dataframe = pd.DataFrame({
        "text": [
            "سلام، حالت چطور است؟",
            "هوش مصنوعی چیست؟",
            "درباره زبان پایتون توضیح بده.",
            "یادگیری ماشین چه کاربردی دارد؟",
            "داده‌کاوی چیست؟",
        ]
    })

    input_dataframe.to_json(
        input_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    # --------------------------------------------------
    # 2. Register dataset
    # --------------------------------------------------

    metadata = DatasetMetadata.from_dataframe(
        input_dataframe,
        name="llm_pipeline_dataset",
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
        file_name_prefix="llm_pipeline",
        cache_type="jsonl",
    )

    storage = DatasetStorage(
        storage=file_storage,
        metadata=metadata,
        dataset_manager=manager,
        version_manager=version_manager,
    )

    # --------------------------------------------------
    # 4. Create fake LLM service
    # --------------------------------------------------

    fake_serving = FakeLLMServing()

    llm_manager = LLMManager(
        serving=fake_serving
    )

    # --------------------------------------------------
    # 5. Build LLM pipeline
    # --------------------------------------------------

    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "LLMTextGenerator",
                "args": {
                    "llm_manager": llm_manager,
                    "text_column": "text",
                    "output_column": "generated_text",
                    "system_prompt": (
                        "You are a helpful assistant. "
                        "Answer in Persian."
                    ),
                    "prompt_template": (
                        "به این سؤال پاسخ بده: {text}"
                    ),
                    "batch_size": 2,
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
    # 7. Verify generated dataset
    # --------------------------------------------------

    output_path = output_dir / "llm_pipeline_step1.jsonl"

    assert output_path.exists()

    result = pd.read_json(
        output_path,
        lines=True,
    )

    assert len(result) == len(input_dataframe)

    assert list(result.columns) == [
        "text",
        "generated_text",
    ]

    assert result["generated_text"].notna().all()

    assert result["generated_text"].str.startswith(
        "پاسخ آزمایشی: "
    ).all()

    # --------------------------------------------------
    # 8. Verify batch generation
    # --------------------------------------------------

    assert len(fake_serving.calls) == 3

    assert [
        len(call["user_inputs"])
        for call in fake_serving.calls
    ] == [2, 2, 1]

    assert all(
        call["system_prompt"] == (
            "You are a helpful assistant. "
            "Answer in Persian."
        )
        for call in fake_serving.calls
    )

    # --------------------------------------------------
    # 9. Verify dataset metadata synchronization
    # --------------------------------------------------

    updated_metadata = manager.get(
        metadata.dataset_id
    )

    assert updated_metadata.row_count == 5

    assert updated_metadata.column_count == 2

    assert updated_metadata.columns == [
        "text",
        "generated_text",
    ]

    # --------------------------------------------------
    # 10. Verify pipeline execution report
    # --------------------------------------------------

    execution_report = pipeline.get_execution_report()

    assert len(execution_report) == 1

    assert execution_report[0]["operator"] == (
        "operator_0_LLMTextGenerator"
    )

    assert execution_report[0]["status"] == "success"

    assert execution_report[0]["duration_seconds"] is not None

    # --------------------------------------------------
    # 11. Verify dataset version snapshot
    # --------------------------------------------------

    version = storage.create_version(
        description="Complete LLM pipeline integration test"
    )

    assert version["version_number"] == 1

    assert version["snapshot_path"] is not None

    assert (
        versions_dir / version["snapshot_path"]
    ).exists()

    versions = version_manager.list_versions(
        metadata.dataset_id
    )

    assert len(versions) == 1

    # --------------------------------------------------
    # 12. Verify LLM manager lifecycle
    # --------------------------------------------------

    assert llm_manager.is_closed is False

    llm_manager.cleanup()

    assert llm_manager.is_closed is True

    assert fake_serving.cleaned_up is True
