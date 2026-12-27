
import os
import tempfile

import pandas as pd
import pytest

from dataflow.operators.general_text.refine.persian_text_normalizer import (
    PersianTextNormalizer,
)
from dataflow.utils.storage import LazyFileStorage


def create_storage(texts):
    root = tempfile.mkdtemp()
    source = os.path.join(root, "input.jsonl")

    pd.DataFrame({"text": texts}).to_json(
        source,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    storage = LazyFileStorage(
        first_entry_file_name=source,
        cache_path=os.path.join(root, "cache"),
        file_name_prefix="cache",
        cache_type="jsonl",
        save_on_exit=False,
    )

    storage.step()
    return storage


@pytest.mark.cpu
def test_persian_letters_and_digits():
    storage = create_storage(["ي ك 123 ٤٥٦"])

    PersianTextNormalizer().run(storage, input_key="text")

    result = storage.step().read()

    assert result["text"].iloc[0] == "ی ک ۱۲۳ ۴۵۶"


@pytest.mark.cpu
def test_whitespace_and_zwnj():
    storage = create_storage(
        ["  متن   فارسی  \n\n\n کلمه‌  دوم  "]
    )

    PersianTextNormalizer().run(storage, input_key="text")

    result = storage.step().read()

    assert result["text"].iloc[0] == "متن فارسی\n\nکلمه‌دوم"


@pytest.mark.cpu
def test_separate_output_column():
    storage = create_storage(["ي ك 123"])

    PersianTextNormalizer().run(
        storage,
        input_key="text",
        output_key="normalized_text",
    )

    result = storage.step().read()

    assert result["text"].iloc[0] == "ي ك 123"
    assert result["normalized_text"].iloc[0] == "ی ک ۱۲۳"


@pytest.mark.cpu
def test_missing_values_are_preserved():
    storage = create_storage(["متن", None, float("nan")])

    PersianTextNormalizer().run(storage, input_key="text")

    result = storage.step().read()

    assert result["text"].iloc[0] == "متن"
    assert pd.isna(result["text"].iloc[1])
    assert pd.isna(result["text"].iloc[2])


@pytest.mark.cpu
def test_english_digit_mode():
    storage = create_storage(["۱۲۳ ٤٥٦"])

    PersianTextNormalizer(digit_mode="english").run(
        storage,
        input_key="text",
    )

    result = storage.step().read()

    assert result["text"].iloc[0] == "123 456"
