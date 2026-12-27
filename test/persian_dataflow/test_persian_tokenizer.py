import pandas as pd
import pytest

from dataflow.utils.storage import LazyFileStorage
from persian_dataflow.operators.nlp.tokenization import PersianTokenizer


def test_tokenizer_with_storage(tmp_path):
    input_file = tmp_path / "input.jsonl"

    dataframe = pd.DataFrame({
        "text": ["من زبان فارسی را دوست دارم."]
    })

    dataframe.to_json(
        input_file,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    storage = LazyFileStorage(
        first_entry_file_name=str(input_file),
        cache_path=str(tmp_path / "cache"),
        cache_type="jsonl",
    )

    tokenizer = PersianTokenizer()

    # Step 0: read input and write output to step 1
    step_storage = storage.step()

    tokenizer.run(
        storage=step_storage,
        input_key="text",
        output_key="tokens",
    )

    # Step 1: read the output produced by the tokenizer
    result = step_storage.step().read("dataframe")

    assert result["tokens"].iloc[0] == [
        "من",
        "زبان",
        "فارسی",
        "را",
        "دوست",
        "دارم",
        ".",
    ]

    # Persist buffered output explicitly
    step_storage.flush_all()
