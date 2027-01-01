
import pytest
from unittest.mock import Mock

from persian_dataflow.agents.agent import Agent
from persian_dataflow.agents.agent_memory import AgentMemory
from persian_dataflow.agents.tool_registry import ToolRegistry
from persian_dataflow.llm.llm_manager import LLMManager


@pytest.fixture
def llm_manager():
    manager = Mock(spec=LLMManager)
    manager.generate.return_value = ["سلام! چطور می‌توانم کمک کنم؟"]
    return manager


@pytest.fixture
def agent(llm_manager):
    return Agent(llm_manager=llm_manager)


def test_agent_initialization(agent):
    assert isinstance(agent.memory, AgentMemory)
    assert isinstance(agent.tool_registry, ToolRegistry)
    assert agent.system_prompt


def test_run_returns_llm_response(agent, llm_manager):
    response = agent.run("سلام")

    assert response == "سلام! چطور می‌توانم کمک کنم؟"
    llm_manager.generate.assert_called_once()


def test_run_updates_memory(agent):
    agent.run("سلام")

    history = agent.get_history()

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "سلام"
    assert history[1]["role"] == "assistant"


def test_run_includes_previous_context(agent, llm_manager):
    agent.run("سلام")
    agent.run("حالت چطوره؟")

    second_prompt = llm_manager.generate.call_args_list[1].kwargs["user_inputs"][0]

    assert "سلام" in second_prompt
    assert "حالت چطوره؟" in second_prompt


def test_run_rejects_empty_input(agent):
    with pytest.raises(ValueError):
        agent.run("   ")


def test_run_rejects_invalid_input_type(agent):
    with pytest.raises(ValueError):
        agent.run(None)


def test_run_rejects_invalid_llm_response(agent, llm_manager):
    llm_manager.generate.return_value = []

    with pytest.raises(RuntimeError):
        agent.run("سلام")


def test_run_rejects_empty_llm_response(agent, llm_manager):
    llm_manager.generate.return_value = ["   "]

    with pytest.raises(RuntimeError):
        agent.run("سلام")


def test_tool_execution():
    registry = ToolRegistry()
    registry.register(lambda value: value * 2, name="double")

    agent = Agent(
        llm_manager=Mock(spec=LLMManager),
        tool_registry=registry,
    )

    assert agent.execute_tool("double", {"value": 5}) == 10


def test_get_available_tools():
    registry = ToolRegistry()
    registry.register(lambda: "ok", name="health_check", description="Check system")

    agent = Agent(
        llm_manager=Mock(spec=LLMManager),
        tool_registry=registry,
    )

    tools = agent.get_available_tools()

    assert tools == [
        {"name": "health_check", "description": "Check system"}
    ]


def test_clear_memory(agent):
    agent.run("سلام")

    agent.clear_memory()

    assert agent.get_history() == []


def test_cleanup_calls_llm_cleanup(agent, llm_manager):
    agent.cleanup()

    llm_manager.cleanup.assert_called_once()


def test_invalid_llm_manager():
    with pytest.raises(TypeError):
        Agent(llm_manager="invalid")


def test_invalid_tool_registry():
    with pytest.raises(TypeError):
        Agent(
            llm_manager=Mock(spec=LLMManager),
            tool_registry="invalid",
        )


def test_invalid_memory():
    with pytest.raises(TypeError):
        Agent(
            llm_manager=Mock(spec=LLMManager),
            memory="invalid",
        )
