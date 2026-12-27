
import os
import tempfile

import pandas as pd
import pytest

from persian_dataflow.operators.nlp import PersianTextNormalizer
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
    storage = create_storage([
        "\u064a \u0643 123 \u0664\u0665\u0666"
    ])

    PersianTextNormalizer().run(storage, input_key="text")
    result = storage.step().read()

    assert result["text"].iloc[0] == (
        "\u06cc \u06a9 \u06f1\u06f2\u06f3 "
        "\u06f4\u06f5\u06f6"
    )


@pytest.mark.cpu
def test_whitespace_and_zwnj():
    storage = create_storage([
        "  \u0645\u062a\u0646   \u0641\u0627\u0631\u0633\u06cc  "
        "\n\n\n \u06a9\u0644\u0645\u0647\u200c  \u062f\u0648\u0645  "
    ])

    PersianTextNormalizer().run(storage, input_key="text")
    result = storage.step().read()

    assert result["text"].iloc[0] == (
        "\u0645\u062a\u0646 \u0641\u0627\u0631\u0633\u06cc\n\n"
        "\u06a9\u0644\u0645\u0647\u200c\u062f\u0648\u0645"
    )


@pytest.mark.cpu
def test_separate_output_column():
    original = "\u064a \u0643 123"
    storage = create_storage([original])

    PersianTextNormalizer().run(
        storage,
        input_key="text",
        output_key="normalized_text",
    )

    result = storage.step().read()

    assert result["text"].iloc[0] == original
    assert result["normalized_text"].iloc[0] == (
        "\u06cc \u06a9 \u06f1\u06f2\u06f3"
    )


@pytest.mark.cpu
def test_missing_values_are_preserved():
    storage = create_storage([
        "\u0645\u062a\u0646",
        None,
        float("nan"),
    ])

    PersianTextNormalizer().run(storage, input_key="text")
    result = storage.step().read()

    assert result["text"].iloc[0] == "\u0645\u062a\u0646"
    assert pd.isna(result["text"].iloc[1])
    assert pd.isna(result["text"].iloc[2])


@pytest.mark.cpu
def test_english_digit_mode():
    storage = create_storage([
        "\u06f1\u06f2\u06f3 \u0664\u0665\u0666"
    ])

    PersianTextNormalizer(digit_mode="english").run(
        storage,
        input_key="text",
    )

    result = storage.step().read()

    assert result["text"].iloc[0] == "123 456"
