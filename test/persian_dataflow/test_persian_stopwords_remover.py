
import pandas as pd
import pytest

from dataflow.utils.storage import LazyFileStorage
from persian_dataflow.operators.nlp.stopwords import PersianStopWordsRemover


def test_remove_stopwords_from_text():
    remover = PersianStopWordsRemover()

    result = remover.remove_stopwords(
        "من به مدرسه رفتم و کتاب خواندم"
    )

    assert result == "مدرسه رفتم کتاب خواندم"


def test_remove_stopwords_from_token_list():
    remover = PersianStopWordsRemover()

    result = remover.remove_stopwords(
        ["من", "به", "مدرسه", "رفتم", "و", "کتاب"]
    )

    assert result == ["مدرسه", "رفتم", "کتاب"]


def test_preserve_selected_words():
    remover = PersianStopWordsRemover(
        preserve_words=["من", "به"]
    )

    result = remover.remove_stopwords("من به مدرسه رفتم و")

    assert result == "من به مدرسه رفتم"


def test_custom_stopwords():
    remover = PersianStopWordsRemover(
        stopwords=["مدرسه", "کتاب"]
    )

    result = remover.remove_stopwords("من به مدرسه رفتم و کتاب خواندم")

    assert result == "من به رفتم و خواندم"


def test_output_format_list():
    remover = PersianStopWordsRemover(output_format="list")

    result = remover.remove_stopwords("من به مدرسه رفتم")

    assert result == ["مدرسه", "رفتم"]


def test_output_format_text_for_list_input():
    remover = PersianStopWordsRemover(output_format="text")

    result = remover.remove_stopwords(["من", "به", "مدرسه", "رفتم"])

    assert result == "مدرسه رفتم"


def test_same_format_preserves_input_type():
    remover = PersianStopWordsRemover(output_format="same")

    text_result = remover.remove_stopwords("من به مدرسه رفتم")
    list_result = remover.remove_stopwords(["من", "به", "مدرسه"])

    assert isinstance(text_result, str)
    assert isinstance(list_result, list)


def test_non_string_and_non_list_values_are_preserved():
    remover = PersianStopWordsRemover()

    assert remover.remove_stopwords(None) is None
    assert remover.remove_stopwords(123) == 123


def test_invalid_output_format():
    with pytest.raises(ValueError):
        PersianStopWordsRemover(output_format="invalid")


def test_missing_input_column(tmp_path):
    input_file = tmp_path / "input.jsonl"

    pd.DataFrame({"message": ["متن آزمایشی"]}).to_json(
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

    remover = PersianStopWordsRemover()

    with pytest.raises(KeyError):
        remover.run(
            storage=storage.step(),
            input_key="text",
        )


def test_stopwords_remover_with_storage(tmp_path):
    input_file = tmp_path / "input.jsonl"

    pd.DataFrame({
        "text": ["من به مدرسه رفتم و کتاب خواندم"]
    }).to_json(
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

    remover = PersianStopWordsRemover()

    step_storage = storage.step()

    remover.run(
        storage=step_storage,
        input_key="text",
        output_key="filtered_text",
    )

    result = step_storage.step().read("dataframe")

    assert result["filtered_text"].iloc[0] == "مدرسه رفتم کتاب خواندم"

    step_storage.flush_all()
