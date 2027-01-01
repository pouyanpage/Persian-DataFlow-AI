
import pytest

from dataflow.core.llm_serving import LLMServingABC

from persian_dataflow.llm import (
    LLMManager,
    LLMConversationManager,
)


class FakeLLMServing(LLMServingABC):
    def __init__(self):
        self.calls = []
        self.cleaned_up = False

    def generate_from_input(self, user_inputs, system_prompt):
        self.calls.append({
            "user_inputs": user_inputs.copy(),
            "system_prompt": system_prompt,
        })

        return [
            f"پاسخ آزمایشی شماره {len(self.calls)}"
            for _ in user_inputs
        ]

    def start_serving(self):
        pass

    def cleanup(self):
        self.cleaned_up = True


@pytest.mark.cpu
def test_complete_conversation_lifecycle():

    # 1. Create LLM service
    serving = FakeLLMServing()
    llm_manager = LLMManager(serving)

    # 2. Create conversation manager
    conversation_manager = LLMConversationManager(
        max_history_messages=10
    )

    # 3. Create two independent sessions
    session_a = conversation_manager.create_session()
    session_b = conversation_manager.create_session()

    assert session_a != session_b

    # 4. Start conversation in session A
    first_response = conversation_manager.chat(
        llm_manager=llm_manager,
        session_id=session_a,
        user_message="سلام",
        system_prompt="Answer in Persian.",
    )

    assert first_response == "پاسخ آزمایشی شماره 1"

    # 5. Continue conversation in session A
    second_response = conversation_manager.chat(
        llm_manager=llm_manager,
        session_id=session_a,
        user_message="حالت چطور است؟",
        system_prompt="Answer in Persian.",
    )

    assert second_response == "پاسخ آزمایشی شماره 2"

    # 6. Start an independent conversation in session B
    third_response = conversation_manager.chat(
        llm_manager=llm_manager,
        session_id=session_b,
        user_message="هوش مصنوعی چیست؟",
        system_prompt="Answer in Persian.",
    )

    assert third_response == "پاسخ آزمایشی شماره 3"

    # 7. Verify context isolation
    history_a = conversation_manager.get_history(session_a)
    history_b = conversation_manager.get_history(session_b)

    assert len(history_a) == 4
    assert len(history_b) == 2

    assert history_a[0]["content"] == "سلام"
    assert history_a[2]["content"] == "حالت چطور است؟"

    assert history_b[0]["content"] == "هوش مصنوعی چیست؟"

    # Session B must not contain Session A messages.
    assert all(
        message["content"] != "سلام"
        for message in history_b
    )

    # 8. Verify LLM received conversation context
    assert len(serving.calls) == 3

    second_prompt = serving.calls[1]["user_inputs"][0]

    assert "User: سلام" in second_prompt
    assert "Assistant: پاسخ آزمایشی شماره 1" in second_prompt
    assert "User: حالت چطور است؟" in second_prompt

    third_prompt = serving.calls[2]["user_inputs"][0]

    assert "سلام" not in third_prompt
    assert "هوش مصنوعی چیست؟" in third_prompt

    # 9. Clear session A
    conversation_manager.clear_session(session_a)

    assert conversation_manager.get_history(session_a) == []
    assert session_a in conversation_manager

    # 10. Delete session B
    conversation_manager.delete_session(session_b)

    assert session_b not in conversation_manager
    assert len(conversation_manager) == 1

    # 11. Cleanup
    llm_manager.cleanup()

    assert llm_manager.is_closed
    assert serving.cleaned_up
