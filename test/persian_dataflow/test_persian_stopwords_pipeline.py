
import pandas as pd

from dataflow.utils.storage import FileStorage
from persian_dataflow import PersianPipeline


def test_normalizer_tokenizer_stopwords_pipeline(tmp_path):
    input_file = tmp_path / "input.jsonl"
    output_dir = tmp_path / "cache"
    output_dir.mkdir()

    dataframe = pd.DataFrame({
        "text": [
            "من به برنامه‌نویسی فارسی علاقه دارم و آن را در سال 123 یاد می‌گیرم."
        ]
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
        file_name_prefix="persian_nlp",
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
                "name": "PersianTokenizer",
                "args": {"output_format": "list"},
                "runtime_args": {
                    "input_key": "normalized_text",
                    "output_key": "tokens",
                },
            },
            {
                "name": "PersianStopWordsRemover",
                "args": {"output_format": "same"},
                "runtime_args": {
                    "input_key": "tokens",
                    "output_key": "filtered_tokens",
                },
            },
        ],
    )

    pipeline.compile()
    pipeline.forward()

    output_file = output_dir / "persian_nlp_step3.jsonl"

    assert output_file.exists()

    result = pd.read_json(output_file, lines=True)

    assert result["normalized_text"].iloc[0] == (
        "من به برنامه‌نویسی فارسی علاقه دارم و آن را در سال ۱۲۳ یاد می‌گیرم."
    )

    assert result["tokens"].iloc[0] == [
        "من", "به", "برنامه‌نویسی", "فارسی", "علاقه",
        "دارم", "و", "آن", "را", "در", "سال",
        "۱۲۳", "یاد", "می‌گیرم", "."
    ]

    assert result["filtered_tokens"].iloc[0] == [
        "برنامه‌نویسی", "فارسی", "علاقه", "دارم",
        "سال", "۱۲۳", "یاد", "می‌گیرم", "."
    ]

    report = pipeline.get_execution_report()

    assert len(report) == 3
    assert all(item["status"] == "success" for item in report)
