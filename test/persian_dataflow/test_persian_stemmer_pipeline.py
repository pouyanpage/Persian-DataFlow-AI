
import json

from dataflow.utils.storage import FileStorage

from persian_dataflow import PersianPipeline


def test_persian_stemmer_pipeline(tmp_path):
    input_file = tmp_path / "input.jsonl"

    input_data = {
        "text": "کتاب‌ها و دانشجویان به خانه‌ها رفتند."
    }

    with open(input_file, "w", encoding="utf-8") as file:
        file.write(json.dumps(input_data, ensure_ascii=False) + "\n")

    storage = FileStorage(
        first_entry_file_name=str(input_file),
        cache_path=str(tmp_path / "cache"),
        cache_type="jsonl",
    )

    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "PersianStemmer",
                "args": {},
                "runtime_args": {
                    "input_key": "text",
                    "output_key": "stemmed_text",
                },
            }
        ],
    )

    pipeline.compile()
    pipeline.forward()

    output_file = (
    tmp_path / "cache" / "dataflow_cache_step_step1.jsonl"
    )

    with open(output_file, "r", encoding="utf-8") as file:
        result = json.loads(file.readline())

    assert result["stemmed_text"] == (
        "کتاب و دانشجو به خانه رفتند ."
    )
