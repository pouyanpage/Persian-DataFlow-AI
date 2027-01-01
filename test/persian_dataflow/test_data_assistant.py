
import pytest
from unittest.mock import Mock

from persian_dataflow.agents.agent import Agent
from persian_dataflow.agents.data_assistant import DataAssistant
from persian_dataflow.llm.llm_manager import LLMManager
from persian_dataflow.rag.rag_engine import RAGEngine


@pytest.fixture
def agent():
    manager = Mock(spec=LLMManager)
    manager.generate.return_value = ["پاسخ آزمایشی"]
    return Agent(llm_manager=manager)


@pytest.fixture
def rag_engine():
    engine = Mock(spec=RAGEngine)
    engine.query.return_value = {
        "question": "پایتخت ایران کجاست؟",
        "answer": "تهران پایتخت ایران است.",
        "context": "تهران",
        "sources": [],
        "retrieval_count": 1,
    }
    return engine


@pytest.fixture
def assistant(agent):
    return DataAssistant(agent=agent)


def test_initialization(assistant):
    assert isinstance(assistant.agent, Agent)
    assert assistant.rag_engine is None


def test_initialization_with_rag(agent, rag_engine):
    assistant = DataAssistant(agent=agent, rag_engine=rag_engine)

    assert assistant.rag_engine is rag_engine


def test_chat_without_rag(assistant):
    response = assistant.chat("سلام")

    assert response == "پاسخ آزمایشی"


def test_chat_with_rag(agent, rag_engine):
    assistant = DataAssistant(agent=agent, rag_engine=rag_engine)

    response = assistant.chat("پایتخت ایران کجاست؟", use_rag=True)

    assert response == "تهران پایتخت ایران است."
    rag_engine.query.assert_called_once_with("پایتخت ایران کجاست؟")


def test_rag_chat_updates_memory(agent, rag_engine):
    assistant = DataAssistant(agent=agent, rag_engine=rag_engine)

    assistant.chat("پایتخت ایران کجاست؟", use_rag=True)

    history = assistant.get_history()

    assert len(history) == 2
    assert history[0]["content"] == "پایتخت ایران کجاست؟"
    assert history[1]["content"] == "تهران پایتخت ایران است."


def test_rag_without_engine_raises_error(assistant):
    with pytest.raises(RuntimeError):
        assistant.chat("سوال آزمایشی", use_rag=True)


def test_invalid_message(assistant):
    with pytest.raises(ValueError):
        assistant.chat("   ")


def test_invalid_message_type(assistant):
    with pytest.raises(ValueError):
        assistant.chat(None)


def test_invalid_use_rag_type(assistant):
    with pytest.raises(TypeError):
        assistant.chat("سلام", use_rag="yes")


def test_invalid_agent():
    with pytest.raises(TypeError):
        DataAssistant(agent="invalid")


def test_invalid_rag_engine(agent):
    with pytest.raises(TypeError):
        DataAssistant(agent=agent, rag_engine="invalid")


def test_invalid_rag_response(agent, rag_engine):
    rag_engine.query.return_value = {"question": "test"}

    assistant = DataAssistant(agent=agent, rag_engine=rag_engine)

    with pytest.raises(RuntimeError):
        assistant.chat("سوال", use_rag=True)


def test_empty_rag_answer(agent, rag_engine):
    rag_engine.query.return_value = {"answer": "   "}

    assistant = DataAssistant(agent=agent, rag_engine=rag_engine)

    with pytest.raises(RuntimeError):
        assistant.chat("سوال", use_rag=True)


def test_execute_tool(assistant):
    assistant.agent.execute_tool = Mock(return_value=10)

    result = assistant.execute_tool("double", {"value": 5})

    assert result == 10
    assistant.agent.execute_tool.assert_called_once_with(
        "double", {"value": 5}
    )


def test_get_available_tools(assistant):
    assistant.agent.get_available_tools = Mock(
        return_value=[{"name": "test", "description": "Test tool"}]
    )

    tools = assistant.get_available_tools()

    assert tools == [{"name": "test", "description": "Test tool"}]


def test_clear_history(assistant):
    assistant.agent.run("سلام")

    assistant.clear_history()

    assert assistant.get_history() == []


def test_cleanup(assistant):
    assistant.agent.cleanup = Mock()

    assistant.cleanup()

    assistant.agent.cleanup.assert_called_once()
