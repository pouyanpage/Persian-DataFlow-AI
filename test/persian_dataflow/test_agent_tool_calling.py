
import json
import pytest
from unittest.mock import Mock

from persian_dataflow.agents import Agent, ToolRegistry
from persian_dataflow.llm.llm_manager import LLMManager


@pytest.fixture
def registry():
    tools = ToolRegistry()

    tools.register(
        lambda value: value * 2,
        name="double",
        description="Multiply a number by two.",
    )

    return tools


@pytest.fixture
def llm_manager():
    return Mock(spec=LLMManager)


@pytest.fixture
def agent(llm_manager, registry):
    return Agent(
        llm_manager=llm_manager,
        tool_registry=registry,
    )


def test_parse_final_decision():
    response = json.dumps({
        "type": "final",
        "answer": "سلام"
    })

    result = Agent._parse_tool_decision(response)

    assert result == {
        "type": "final",
        "answer": "سلام",
    }


def test_parse_tool_call_decision():
    response = json.dumps({
        "type": "tool_call",
        "tool": "double",
        "arguments": {"value": 5},
    })

    result = Agent._parse_tool_decision(response)

    assert result["type"] == "tool_call"
    assert result["tool"] == "double"
    assert result["arguments"] == {"value": 5}


def test_parse_json_inside_markdown():
    response = '```json\n{"type": "final", "answer": "سلام"}\n```'

    result = Agent._parse_tool_decision(response)

    assert result["answer"] == "سلام"


def test_parse_invalid_json():
    with pytest.raises(ValueError):
        Agent._parse_tool_decision("not valid json")


def test_parse_unsupported_decision():
    response = json.dumps({"type": "unknown"})

    with pytest.raises(ValueError):
        Agent._parse_tool_decision(response)


def test_parse_invalid_arguments():
    response = json.dumps({
        "type": "tool_call",
        "tool": "double",
        "arguments": ["invalid"],
    })

    with pytest.raises(ValueError):
        Agent._parse_tool_decision(response)


def test_run_with_tools_executes_selected_tool(agent, llm_manager):
    llm_manager.generate.side_effect = [
        [json.dumps({
            "type": "tool_call",
            "tool": "double",
            "arguments": {"value": 5},
        })],
        ["نتیجه محاسبه برابر ۱۰ است."],
    ]

    answer = agent.run_with_tools("عدد ۵ را دو برابر کن.")

    assert answer == "نتیجه محاسبه برابر ۱۰ است."
    assert len(llm_manager.generate.call_args_list) == 2
    assert len(agent.executor.execution_history) == 1
    assert agent.executor.execution_history[0]["status"] == "success"


def test_run_with_tools_returns_final_answer(agent, llm_manager):
    llm_manager.generate.return_value = [
        json.dumps({
            "type": "final",
            "answer": "سلام، چطور می‌توانم کمک کنم؟",
        })
    ]

    answer = agent.run_with_tools("سلام")

    assert answer == "سلام، چطور می‌توانم کمک کنم؟"
    assert llm_manager.generate.call_count == 1


def test_run_with_tools_rejects_unregistered_tool(agent, llm_manager):
    llm_manager.generate.return_value = [
        json.dumps({
            "type": "tool_call",
            "tool": "unknown_tool",
            "arguments": {},
        })
    ]

    with pytest.raises(ValueError, match="unregistered tool"):
        agent.run_with_tools("این ابزار را اجرا کن.")

    assert agent.executor.execution_history == []


def test_run_with_tools_rejects_invalid_json(agent, llm_manager):
    llm_manager.generate.return_value = ["invalid json"]

    with pytest.raises(ValueError):
        agent.run_with_tools("سلام")


def test_run_with_tools_without_registered_tools(agent, llm_manager):
    agent.tool_registry = ToolRegistry()
    agent.executor.registry = agent.tool_registry

    llm_manager.generate.return_value = ["پاسخ عادی"]

    answer = agent.run_with_tools("سلام")

    assert answer == "پاسخ عادی"


def test_run_with_tools_updates_memory(agent, llm_manager):
    llm_manager.generate.side_effect = [
        [json.dumps({
            "type": "tool_call",
            "tool": "double",
            "arguments": {"value": 4},
        })],
        ["عدد ۴ دو برابر شد و نتیجه ۸ است."],
    ]

    agent.run_with_tools("عدد ۴ را دو برابر کن.")

    history = agent.get_history()

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
