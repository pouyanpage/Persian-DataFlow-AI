
import pandas as pd

from dataflow.utils.storage import FileStorage
from persian_dataflow import PersianPipeline


def test_normalizer_and_tokenizer_pipeline(tmp_path):
    input_file = tmp_path / "input.jsonl"
    output_dir = tmp_path / "cache"
    output_dir.mkdir()

    dataframe = pd.DataFrame({
        "text": ["ي ك 123 برنامه‌نویسی فارسی"]
    })

    dataframe.to_json(
        input_file,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    storage = FileStorage(
        first_entry_file_name=str(input_file),
        cache_path=str(output_dir),
        file_name_prefix="tokenizer_pipeline",
        cache_type="jsonl",
    )

    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "PersianTextNormalizer",
                "args": {
                    "digit_mode": "persian",
                },
                "runtime_args": {
                    "input_key": "text",
                    "output_key": "normalized_text",
                },
            },
            {
                "name": "PersianTokenizer",
                "args": {
                    "output_format": "list",
                },
                "runtime_args": {
                    "input_key": "normalized_text",
                    "output_key": "tokens",
                },
            },
        ],
    )

    pipeline.compile()
    pipeline.forward()

    output_file = output_dir / "tokenizer_pipeline_step2.jsonl"

    assert output_file.exists()

    result = pd.read_json(output_file, lines=True)

    assert result["normalized_text"].iloc[0] == (
        "ی ک ۱۲۳ برنامه‌نویسی فارسی"
    )

    assert result["tokens"].iloc[0] == [
        "ی",
        "ک",
        "۱۲۳",
        "برنامه‌نویسی",
        "فارسی",
    ]

    report = pipeline.get_execution_report()

    assert len(report) == 2
    assert all(item["status"] == "success" for item in report)
