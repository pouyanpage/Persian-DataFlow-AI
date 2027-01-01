
import pytest

from persian_dataflow.agents.agent_memory import AgentMemory


def test_add_message():
    memory = AgentMemory()

    memory.add_message("user", "سلام")

    assert len(memory) == 1
    assert memory.get_messages() == [
        {"role": "user", "content": "سلام"}
    ]


def test_add_exchange():
    memory = AgentMemory()

    memory.add_exchange("سلام", "سلام، چطور می‌توانم کمک کنم؟")

    assert len(memory) == 2

    assert memory.get_messages() == [
        {"role": "user", "content": "سلام"},
        {
            "role": "assistant",
            "content": "سلام، چطور می‌توانم کمک کنم؟",
        },
    ]


def test_get_context():
    memory = AgentMemory()

    memory.add_exchange("سلام", "درود بر شما")

    assert memory.get_context() == (
        "user: سلام\nassistant: درود بر شما"
    )


def test_memory_trimming():
    memory = AgentMemory(max_messages=3)

    memory.add_message("user", "پیام اول")
    memory.add_message("assistant", "پاسخ اول")
    memory.add_message("user", "پیام دوم")
    memory.add_message("assistant", "پاسخ دوم")

    messages = memory.get_messages()

    assert len(messages) == 3
    assert messages[0]["content"] == "پاسخ اول"
    assert messages[-1]["content"] == "پاسخ دوم"


def test_clear_memory():
    memory = AgentMemory()

    memory.add_exchange("سلام", "درود")
    memory.clear()

    assert len(memory) == 0
    assert memory.get_messages() == []
    assert not memory


def test_invalid_role():
    memory = AgentMemory()

    with pytest.raises(ValueError, match="Unsupported message role"):
        memory.add_message("unknown", "سلام")


def test_empty_message():
    memory = AgentMemory()

    with pytest.raises(ValueError, match="non-empty string"):
        memory.add_message("user", "  ")


def test_invalid_max_messages():
    with pytest.raises(ValueError, match="at least 2"):
        AgentMemory(max_messages=1)

    with pytest.raises(TypeError, match="integer"):
        AgentMemory(max_messages=2.5)


def test_returned_messages_are_copies():
    memory = AgentMemory()
    memory.add_message("user", "سلام")

    messages = memory.get_messages()
    messages[0]["content"] = "تغییر یافته"

    assert memory.get_messages()[0]["content"] == "سلام"
