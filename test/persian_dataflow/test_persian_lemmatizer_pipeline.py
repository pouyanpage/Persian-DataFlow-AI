
import pandas as pd

from dataflow.utils.storage import FileStorage
from persian_dataflow import PersianPipeline


def test_persian_lemmatizer_pipeline(tmp_path):
    input_file = tmp_path / "input.jsonl"

    dataframe = pd.DataFrame({
        "text": [
            "کتاب‌ها و دانشجویان به خانه‌ها رفتند."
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
        cache_path=str(tmp_path),
        file_name_prefix="lemmatizer_pipeline",
        cache_type="jsonl",
    )

    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "PersianLemmatizer",
                "args": {
                    "output_format": "same",
                },
                "runtime_args": {
                    "input_key": "text",
                    "output_key": "lemmatized_text",
                },
            }
        ],
    )

    pipeline.compile()
    pipeline.forward()

    output_file = (
        tmp_path / "lemmatizer_pipeline_step1.jsonl"
    )

    assert output_file.exists()

    result = pd.read_json(
        output_file,
        lines=True,
    )

    assert result.loc[0, "lemmatized_text"] == (
        "کتاب و دانشجو به خانه‌ها رفت#رو ."
    )
