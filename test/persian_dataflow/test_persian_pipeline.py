
import pandas as pd
import pytest

from dataflow.utils.storage import FileStorage
from persian_dataflow import PersianPipeline


@pytest.mark.cpu
def test_two_stage_persian_pipeline(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_dir = tmp_path / "outputs"

    output_dir.mkdir()

    pd.DataFrame({
        "text": ["\u064a \u0643 123\x00"]
    }).to_json(
        input_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    storage = FileStorage(
        first_entry_file_name=str(input_path),
        cache_path=str(output_dir),
        file_name_prefix="pipeline_test",
        cache_type="jsonl",
    )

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

    output_path = output_dir / "pipeline_test_step2.jsonl"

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
