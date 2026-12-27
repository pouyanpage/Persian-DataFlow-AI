
import pandas as pd
import pytest

from persian_dataflow import PersianLemmatizer


class FakeStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.written_data = None

    def read(self, output_type):
        assert output_type == "dataframe"
        return self.dataframe

    def write(self, data):
        self.written_data = data


def test_lemmatize_persian_plural_words():
    lemmatizer = PersianLemmatizer()

    assert lemmatizer.lemmatize_token("کتاب‌ها") == "کتاب"
    assert lemmatizer.lemmatize_token("دانشجویان") == "دانشجو"


def test_lemmatize_verb():
    lemmatizer = PersianLemmatizer()

    assert lemmatizer.lemmatize_token("می‌روم") == "رفت#رو"
    assert lemmatizer.lemmatize_token("رفتند") == "رفت#رو"


def test_lemmatize_unchanged_word():
    lemmatizer = PersianLemmatizer()

    assert lemmatizer.lemmatize_token("خانه‌ها") == "خانه‌ها"


def test_lemmatize_text():
    lemmatizer = PersianLemmatizer()

    result = lemmatizer.lemmatize_text(
        "کتاب‌ها و دانشجویان"
    )

    assert result == ["کتاب", "و", "دانشجو"]


def test_lemmatize_list():
    lemmatizer = PersianLemmatizer()

    result = lemmatizer.lemmatize_value(
        ["کتاب‌ها", "دانشجویان"]
    )

    assert result == ["کتاب", "دانشجو"]


def test_same_format_preserves_text():
    lemmatizer = PersianLemmatizer(output_format="same")

    result = lemmatizer.lemmatize_value("کتاب‌ها")

    assert isinstance(result, str)
    assert result == "کتاب"


def test_same_format_preserves_list():
    lemmatizer = PersianLemmatizer(output_format="same")

    result = lemmatizer.lemmatize_value(["کتاب‌ها"])

    assert isinstance(result, list)
    assert result == ["کتاب"]


def test_text_output():
    lemmatizer = PersianLemmatizer(output_format="text")

    result = lemmatizer.lemmatize_value(
        "کتاب‌ها دانشجویان"
    )

    assert result == "کتاب دانشجو"


def test_list_output():
    lemmatizer = PersianLemmatizer(output_format="list")

    result = lemmatizer.lemmatize_value(
        "کتاب‌ها دانشجویان"
    )

    assert result == ["کتاب", "دانشجو"]


def test_non_string_values_are_preserved():
    lemmatizer = PersianLemmatizer()

    assert lemmatizer.lemmatize_value(None) is None
    assert lemmatizer.lemmatize_value(123) == 123


def test_invalid_output_format():
    with pytest.raises(ValueError):
        PersianLemmatizer(output_format="invalid")


def test_missing_input_column():
    storage = FakeStorage(
        pd.DataFrame({"other": ["کتاب‌ها"]})
    )

    lemmatizer = PersianLemmatizer()

    with pytest.raises(KeyError):
        lemmatizer.run(
            storage=storage,
            input_key="text",
        )


def test_lemmatizer_storage_operation():
    dataframe = pd.DataFrame({
        "text": ["کتاب‌ها", "دانشجویان", "می‌روم"]
    })

    storage = FakeStorage(dataframe)
    lemmatizer = PersianLemmatizer()

    result = lemmatizer.run(
        storage=storage,
        input_key="text",
        output_key="lemmatized_text",
    )

    assert result == ["lemmatized_text"]

    assert storage.written_data["lemmatized_text"].tolist() == [
        "کتاب",
        "دانشجو",
        "رفت#رو",
    ]

    assert "lemmatized_text" not in dataframe.columns
