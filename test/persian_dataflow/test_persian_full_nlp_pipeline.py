
import pandas as pd

from dataflow.utils.storage import FileStorage
from persian_dataflow import PersianPipeline


def test_full_persian_nlp_pipeline(tmp_path):
    input_file = tmp_path / "input.jsonl"
    cache_dir = tmp_path / "cache"

    input_text = "مي‌روم و كتاب‌ها را در سال 123 مي‌خوانم."

    pd.DataFrame(
        {"raw_text": [input_text]}
    ).to_json(
        input_file,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    storage = FileStorage(
        first_entry_file_name=str(input_file),
        cache_path=str(cache_dir),
        cache_type="jsonl",
    )

    operators = [
        {
            "name": "PersianTextNormalizer",
            "args": {"digit_mode": "persian"},
            "runtime_args": {
                "input_key": "raw_text",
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
        {
            "name": "PersianTokenizer",
            "args": {"output_format": "list"},
            "runtime_args": {
                "input_key": "cleaned_text",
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
        {
            "name": "PersianStemmer",
            "args": {"output_format": "same"},
            "runtime_args": {
                "input_key": "filtered_tokens",
                "output_key": "stemmed_tokens",
            },
        },
        {
            "name": "PersianLemmatizer",
            "args": {"output_format": "same"},
            "runtime_args": {
                "input_key": "stemmed_tokens",
                "output_key": "lemmatized_tokens",
            },
        },
    ]

    pipeline = PersianPipeline(
        storage=storage,
        operators=operators,
    )

    pipeline.compile()
    pipeline.forward()

    output_file = cache_dir / "dataflow_cache_step_step6.jsonl"

    assert output_file.exists()

    result = pd.read_json(output_file, lines=True)

    expected_columns = [
        "raw_text",
        "normalized_text",
        "cleaned_text",
        "tokens",
        "filtered_tokens",
        "stemmed_tokens",
        "lemmatized_tokens",
    ]

    for column in expected_columns:
        assert column in result.columns

    assert result.loc[0, "raw_text"] == input_text

    assert result.loc[0, "normalized_text"] == (
        "می‌روم و کتاب‌ها را در سال ۱۲۳ می‌خوانم."
    )

    assert isinstance(result.loc[0, "tokens"], list)
    assert isinstance(result.loc[0, "filtered_tokens"], list)
    assert isinstance(result.loc[0, "stemmed_tokens"], list)
    assert isinstance(result.loc[0, "lemmatized_tokens"], list)

    assert "و" not in result.loc[0, "filtered_tokens"]
    assert "را" not in result.loc[0, "filtered_tokens"]
    assert "در" not in result.loc[0, "filtered_tokens"]

    assert len(result.loc[0, "lemmatized_tokens"]) > 0
