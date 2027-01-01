
import pytest

from persian_dataflow.llm.response_handler import ResponseHandler


def test_handler_initialization():
    handler = ResponseHandler()

    assert handler.strip_whitespace is True
    assert handler.allow_empty is False


def test_handler_custom_initialization():
    handler = ResponseHandler(
        strip_whitespace=False,
        allow_empty=True,
    )

    assert handler.strip_whitespace is False
    assert handler.allow_empty is True


def test_initialization_rejects_invalid_strip_option():
    with pytest.raises(TypeError, match="strip_whitespace"):
        ResponseHandler(strip_whitespace="yes")


def test_initialization_rejects_invalid_empty_option():
    with pytest.raises(TypeError, match="allow_empty"):
        ResponseHandler(allow_empty=1)


def test_clean_response():
    handler = ResponseHandler()

    assert handler.clean("  پاسخ فارسی  ") == "پاسخ فارسی"


def test_clean_response_without_stripping():
    handler = ResponseHandler(strip_whitespace=False)

    assert handler.clean("  پاسخ فارسی  ") == "  پاسخ فارسی  "


def test_clean_rejects_non_string():
    handler = ResponseHandler()

    with pytest.raises(TypeError, match="must be a string"):
        handler.clean(123)


def test_clean_rejects_empty_response():
    handler = ResponseHandler()

    with pytest.raises(ValueError, match="cannot be empty"):
        handler.clean("   ")


def test_clean_allows_empty_response_when_configured():
    handler = ResponseHandler(allow_empty=True)

    assert handler.clean("   ") == ""


def test_clean_many():
    handler = ResponseHandler()

    responses = [
        "  پاسخ اول  ",
        "پاسخ دوم",
        "  پاسخ سوم ",
    ]

    assert handler.clean_many(responses) == [
        "پاسخ اول",
        "پاسخ دوم",
        "پاسخ سوم",
    ]


def test_clean_many_rejects_non_list():
    handler = ResponseHandler()

    with pytest.raises(TypeError, match="list of strings"):
        handler.clean_many("پاسخ")


def test_clean_many_rejects_invalid_item():
    handler = ResponseHandler()

    with pytest.raises(TypeError, match="must be a string"):
        handler.clean_many(["پاسخ اول", 123])


def test_to_records():
    handler = ResponseHandler()

    result = handler.to_records(
        ["پاسخ اول", "پاسخ دوم"],
        column_name="generated_text",
    )

    assert result == [
        {"generated_text": "پاسخ اول"},
        {"generated_text": "پاسخ دوم"},
    ]


def test_to_records_rejects_invalid_column_name():
    handler = ResponseHandler()

    with pytest.raises(ValueError, match="column_name"):
        handler.to_records(["پاسخ"], column_name=" ")


def test_to_dict():
    handler = ResponseHandler()

    result = handler.to_dict(
        "  پاسخ مدل  ",
        metadata={"model": "test-model"},
    )

    assert result == {
        "response": "پاسخ مدل",
        "metadata": {"model": "test-model"},
    }


def test_to_dict_without_metadata():
    handler = ResponseHandler()

    assert handler.to_dict("پاسخ") == {
        "response": "پاسخ",
        "metadata": {},
    }


def test_to_dict_rejects_invalid_metadata():
    handler = ResponseHandler()

    with pytest.raises(TypeError, match="metadata"):
        handler.to_dict("پاسخ", metadata=["invalid"])


def test_to_dict_copies_metadata():
    handler = ResponseHandler()
    metadata = {"model": "test"}

    result = handler.to_dict("پاسخ", metadata)

    result["metadata"]["model"] = "changed"

    assert metadata["model"] == "test"


def test_process_single_response():
    handler = ResponseHandler()

    assert handler.process("  پاسخ  ") == "پاسخ"


def test_process_multiple_responses():
    handler = ResponseHandler()

    assert handler.process([" اول ", " دوم "]) == [
        "اول",
        "دوم",
    ]


def test_process_rejects_invalid_type():
    handler = ResponseHandler()

    with pytest.raises(TypeError, match="string or a list"):
        handler.process(123)
