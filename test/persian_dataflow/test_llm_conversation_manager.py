
import pytest

from dataflow.core.llm_serving import LLMServingABC

from persian_dataflow.llm import LLMManager
from persian_dataflow.llm.conversation_manager import (
    LLMConversationManager,
)


class FakeLLMServing(LLMServingABC):
    def __init__(self):
        self.calls = []

    def generate_from_input(self, user_inputs, system_prompt):
        self.calls.append({
            "user_inputs": user_inputs.copy(),
            "system_prompt": system_prompt,
        })
        return [f"پاسخ: {text}" for text in user_inputs]

    def start_serving(self):
        pass

    def cleanup(self):
        pass


@pytest.fixture
def conversation_manager():
    return LLMConversationManager(max_history_messages=4)


@pytest.fixture
def llm_manager():
    return LLMManager(FakeLLMServing())


def test_create_session(conversation_manager):
    session_id = conversation_manager.create_session()

    assert isinstance(session_id, str)
    assert session_id in conversation_manager
    assert conversation_manager.get_history(session_id) == []


def test_create_multiple_sessions(conversation_manager):
    first = conversation_manager.create_session()
    second = conversation_manager.create_session()

    assert first != second
    assert len(conversation_manager) == 2


def test_add_message(conversation_manager):
    session_id = conversation_manager.create_session()

    conversation_manager.add_message(session_id, "user", "سلام")

    assert conversation_manager.get_history(session_id) == [
        {"role": "user", "content": "سلام"}
    ]


def test_add_assistant_message(conversation_manager):
    session_id = conversation_manager.create_session()

    conversation_manager.add_message(
        session_id, "assistant", "سلام، چطور می‌توانم کمک کنم؟"
    )

    assert conversation_manager.get_history(session_id)[0]["role"] == "assistant"


def test_invalid_role(conversation_manager):
    session_id = conversation_manager.create_session()

    with pytest.raises(ValueError):
        conversation_manager.add_message(session_id, "system", "test")


def test_empty_message(conversation_manager):
    session_id = conversation_manager.create_session()

    with pytest.raises(ValueError):
        conversation_manager.add_message(session_id, "user", " ")


def test_unknown_session(conversation_manager):
    with pytest.raises(KeyError):
        conversation_manager.get_history("unknown")


def test_history_limit(conversation_manager):
    session_id = conversation_manager.create_session()

    for index in range(6):
        conversation_manager.add_message(
            session_id, "user", f"message {index}"
        )

    history = conversation_manager.get_history(session_id)

    assert len(history) == 4
    assert history[0]["content"] == "message 2"
    assert history[-1]["content"] == "message 5"


def test_get_history_returns_copy(conversation_manager):
    session_id = conversation_manager.create_session()
    conversation_manager.add_message(session_id, "user", "سلام")

    history = conversation_manager.get_history(session_id)
    history[0]["content"] = "changed"

    assert conversation_manager.get_history(session_id)[0]["content"] == "سلام"


def test_build_prompt(conversation_manager):
    session_id = conversation_manager.create_session()
    conversation_manager.add_message(session_id, "user", "سلام")
    conversation_manager.add_message(session_id, "assistant", "سلام!")

    prompt = conversation_manager.build_prompt(session_id, "حالت چطور است؟")

    assert "User: سلام" in prompt
    assert "Assistant: سلام!" in prompt
    assert "User: حالت چطور است؟" in prompt
    assert prompt.endswith("Assistant:")


def test_chat(llm_manager, conversation_manager):
    session_id = conversation_manager.create_session()

    response = conversation_manager.chat(
        llm_manager=llm_manager,
        session_id=session_id,
        user_message="سلام",
        system_prompt="Answer in Persian.",
    )

    assert response.startswith("پاسخ: ")
    assert len(conversation_manager.get_history(session_id)) == 2


def test_chat_preserves_context(llm_manager, conversation_manager):
    session_id = conversation_manager.create_session()

    conversation_manager.chat(
        llm_manager, session_id, "سلام", "Answer in Persian."
    )
    conversation_manager.chat(
        llm_manager, session_id, "حالت چطور است؟", "Answer in Persian."
    )

    serving = llm_manager.serving

    assert len(serving.calls) == 2
    assert "User: سلام" in serving.calls[1]["user_inputs"][0]
    assert "Assistant:" in serving.calls[1]["user_inputs"][0]


def test_chat_invalid_manager(conversation_manager):
    session_id = conversation_manager.create_session()

    with pytest.raises(TypeError):
        conversation_manager.chat(
            "invalid", session_id, "سلام", "system"
        )


def test_clear_session(conversation_manager):
    session_id = conversation_manager.create_session()
    conversation_manager.add_message(session_id, "user", "سلام")

    conversation_manager.clear_session(session_id)

    assert session_id in conversation_manager
    assert conversation_manager.get_history(session_id) == []


def test_delete_session(conversation_manager):
    session_id = conversation_manager.create_session()

    assert conversation_manager.delete_session(session_id) is True
    assert session_id not in conversation_manager


def test_delete_unknown_session(conversation_manager):
    with pytest.raises(KeyError):
        conversation_manager.delete_session("unknown")


def test_session_ids(conversation_manager):
    first = conversation_manager.create_session()
    second = conversation_manager.create_session()

    assert conversation_manager.session_ids() == sorted([first, second])


def test_invalid_history_limit():
    with pytest.raises(ValueError):
        LLMConversationManager(max_history_messages=0)

    with pytest.raises(TypeError):
        LLMConversationManager(max_history_messages=True)
