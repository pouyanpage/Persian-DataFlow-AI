
import pytest

from dataflow.core.llm_serving import LLMServingABC

from persian_dataflow.llm.llm_manager import LLMManager


class FakeLLMServing(LLMServingABC):
    """Fake serving implementation for isolated tests."""

    def __init__(self, responses=None):
        self.responses = responses or []
        self.received_inputs = None
        self.received_prompt = None
        self.cleanup_called = False

    def generate_from_input(self, user_inputs, system_prompt):
        self.received_inputs = user_inputs
        self.received_prompt = system_prompt
        return self.responses

    def start_serving(self):
        pass

    def cleanup(self):
        self.cleanup_called = True


def test_manager_initialization():
    serving = FakeLLMServing()
    manager = LLMManager(serving)

    assert manager.serving is serving
    assert manager.is_closed is False


def test_manager_rejects_invalid_serving():
    with pytest.raises(TypeError, match="LLMServingABC"):
        LLMManager(object())


def test_generate_returns_responses():
    serving = FakeLLMServing(
        responses=["پاسخ اول", "پاسخ دوم"]
    )
    manager = LLMManager(serving)

    responses = manager.generate(
        user_inputs=["سؤال اول", "سؤال دوم"],
        system_prompt="به فارسی پاسخ بده.",
    )

    assert responses == ["پاسخ اول", "پاسخ دوم"]
    assert serving.received_inputs == ["سؤال اول", "سؤال دوم"]
    assert serving.received_prompt == "به فارسی پاسخ بده."


def test_generate_empty_inputs():
    serving = FakeLLMServing()
    manager = LLMManager(serving)

    assert manager.generate(
        user_inputs=[],
        system_prompt="پاسخ بده.",
    ) == []

    assert serving.received_inputs is None


def test_generate_rejects_non_list_inputs():
    manager = LLMManager(FakeLLMServing())

    with pytest.raises(TypeError, match="list of strings"):
        manager.generate(
            user_inputs="یک سؤال",
            system_prompt="پاسخ بده.",
        )


@pytest.mark.parametrize(
    "inputs",
    [
        ["سؤال", ""],
        ["سؤال", "   "],
        ["سؤال", None],
    ],
)
def test_generate_rejects_invalid_input_items(inputs):
    manager = LLMManager(FakeLLMServing())

    with pytest.raises(ValueError, match="non-empty strings"):
        manager.generate(
            user_inputs=inputs,
            system_prompt="پاسخ بده.",
        )


def test_generate_rejects_empty_system_prompt():
    manager = LLMManager(FakeLLMServing())

    with pytest.raises(ValueError, match="system_prompt"):
        manager.generate(
            user_inputs=["سؤال"],
            system_prompt=" ",
        )


def test_generate_rejects_invalid_response_count():
    manager = LLMManager(
        FakeLLMServing(responses=["فقط یک پاسخ"])
    )

    with pytest.raises(ValueError, match="unexpected number"):
        manager.generate(
            user_inputs=["سؤال اول", "سؤال دوم"],
            system_prompt="پاسخ بده.",
        )


def test_generate_rejects_non_string_response():
    manager = LLMManager(
        FakeLLMServing(responses=[123])
    )

    with pytest.raises(TypeError, match="must be a string"):
        manager.generate(
            user_inputs=["سؤال"],
            system_prompt="پاسخ بده.",
        )


def test_generate_raises_on_serving_error_response():
    manager = LLMManager(
        FakeLLMServing(responses=["Error: connection failed"])
    )

    with pytest.raises(RuntimeError, match="connection failed"):
        manager.generate(
            user_inputs=["سؤال"],
            system_prompt="پاسخ بده.",
        )


def test_cleanup():
    serving = FakeLLMServing()
    manager = LLMManager(serving)

    manager.cleanup()

    assert serving.cleanup_called is True
    assert manager.is_closed is True


def test_cleanup_is_idempotent():
    serving = FakeLLMServing()
    manager = LLMManager(serving)

    manager.cleanup()
    manager.cleanup()

    assert serving.cleanup_called is True


def test_generate_after_cleanup():
    manager = LLMManager(FakeLLMServing())
    manager.cleanup()

    with pytest.raises(RuntimeError, match="closed"):
        manager.generate(
            user_inputs=["سؤال"],
            system_prompt="پاسخ بده.",
        )
