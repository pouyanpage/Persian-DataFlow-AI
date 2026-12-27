
import os
import tempfile

import pandas as pd
import pytest

from persian_dataflow.operators.nlp import PersianTextCleaner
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
def test_control_characters_are_removed():
    storage = create_storage(["سلام\x00دنیا"])

    PersianTextCleaner().run(storage, input_key="text")
    result = storage.step().read()

    assert result["text"].iloc[0] == "سلامدنیا"


@pytest.mark.cpu
def test_newlines_and_tabs_are_preserved():
    original = "خط اول\nخط دوم\tستون دوم"
    storage = create_storage([original])

    PersianTextCleaner().run(storage, input_key="text")
    result = storage.step().read()

    assert result["text"].iloc[0] == original


@pytest.mark.cpu
def test_zwnj_is_preserved():
    original = "می\u200cروم"
    storage = create_storage([original])

    PersianTextCleaner().run(storage, input_key="text")
    result = storage.step().read()

    assert result["text"].iloc[0] == original


@pytest.mark.cpu
def test_separate_output_column():
    original = "سلام\x00دنیا"
    storage = create_storage([original])

    PersianTextCleaner().run(
        storage,
        input_key="text",
        output_key="cleaned_text",
    )

    result = storage.step().read()

    assert result["text"].iloc[0] == original
    assert result["cleaned_text"].iloc[0] == "سلامدنیا"


@pytest.mark.cpu
def test_missing_values_are_preserved():
    storage = create_storage([
        "متن",
        None,
        float("nan"),
    ])

    PersianTextCleaner().run(storage, input_key="text")
    result = storage.step().read()

    assert result["text"].iloc[0] == "متن"
    assert pd.isna(result["text"].iloc[1])
    assert pd.isna(result["text"].iloc[2])
