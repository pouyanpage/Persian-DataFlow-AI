def test_same_format_preserves_text():
    stemmer = PersianStemmer(output_format="same")

    result = stemmer.stem_value("کتاب‌ها")

    assert isinstance(result, str)
    assert result == "کتاب"
import pandas as pd
import pytest

from persian_dataflow import PersianStemmer


class FakeStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.written_data = None

    def read(self, output_type):
        assert output_type == "dataframe"
        return self.dataframe

    def write(self, data):
        self.written_data = data


def test_stemmer_removes_persian_plural_suffix():
    stemmer = PersianStemmer()

    assert stemmer.stem_token("کتاب‌ها") == "کتاب"
    assert stemmer.stem_token("دانشجویان") == "دانشجو"
    assert stemmer.stem_token("خانه‌ها") == "خانه"


def test_stemmer_preserves_unchanged_word():
    stemmer = PersianStemmer()

    assert stemmer.stem_token("رفته") == "رفته"


def test_stem_text():
    stemmer = PersianStemmer()

    result = stemmer.stem_text("کتاب‌ها و خانه‌ها")

    assert result == ["کتاب", "و", "خانه"]


def test_stem_list():
    stemmer = PersianStemmer()

    result = stemmer.stem_value(
        ["کتاب‌ها", "دانشجویان"]
    )

    assert result == ["کتاب", "دانشجو"]


def test_same_format_preserves_text():
    stemmer = PersianStemmer(output_format="same")

    result = stemmer.stem_value("کتاب‌ها")

    assert isinstance(result, str)
    assert result == "کتاب"


def test_text_output():
    stemmer = PersianStemmer(output_format="text")

    result = stemmer.stem_value("کتاب‌ها خانه‌ها")

    assert result == "کتاب خانه"


def test_list_output():
    stemmer = PersianStemmer(output_format="list")

    result = stemmer.stem_value("کتاب‌ها خانه‌ها")

    assert result == ["کتاب", "خانه"]


def test_non_string_values_are_preserved():
    stemmer = PersianStemmer()

    assert stemmer.stem_value(None) is None
    assert stemmer.stem_value(123) == 123


def test_invalid_output_format():
    with pytest.raises(ValueError):
        PersianStemmer(output_format="invalid")


def test_missing_input_column():
    storage = FakeStorage(
        pd.DataFrame({"other": ["کتاب‌ها"]})
    )

    stemmer = PersianStemmer()

    with pytest.raises(KeyError):
        stemmer.run(
            storage=storage,
            input_key="text",
        )


def test_stemmer_storage_operation():
    dataframe = pd.DataFrame({
        "text": ["کتاب‌ها", "دانشجویان", "خانه‌ها"]
    })

    storage = FakeStorage(dataframe)
    stemmer = PersianStemmer()

    result = stemmer.run(
        storage=storage,
        input_key="text",
        output_key="stemmed_text",
    )

    assert result == ["stemmed_text"]
    assert "stemmed_text" in storage.written_data.columns

    assert storage.written_data["stemmed_text"].tolist() == [
        "کتاب",
        "دانشجو",
        "خانه",
    ]

    assert "stemmed_text" not in dataframe.columns
