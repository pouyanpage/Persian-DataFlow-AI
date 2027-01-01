
import pytest

from persian_dataflow.agents.tool_registry import ToolRegistry
from persian_dataflow.agents.agent_executor import AgentExecutor


@pytest.fixture
def executor():
    registry = ToolRegistry()

    @registry.register(description="Add two numbers")
    def add(a, b):
        return a + b

    @registry.register()
    def greet(name):
        return f"سلام {name}"

    @registry.register()
    def failing_tool():
        raise RuntimeError("Tool execution failed")

    return AgentExecutor(registry)


def test_execute_tool(executor):
    result = executor.execute(
        "add",
        {"a": 10, "b": 20},
    )

    assert result == 30


def test_execute_tool_with_persian_text(executor):
    result = executor.execute(
        "greet",
        {"name": "دوست من"},
    )

    assert result == "سلام دوست من"


def test_execution_history_success(executor):
    executor.execute("add", {"a": 2, "b": 3})

    history = executor.get_execution_history()

    assert len(history) == 1
    assert history[0]["tool"] == "add"
    assert history[0]["status"] == "success"
    assert history[0]["finished_at"] is not None
    assert history[0]["duration_seconds"] >= 0
    assert history[0]["error"] is None


def test_unknown_tool_raises_error(executor):
    with pytest.raises(KeyError, match="Unknown tool"):
        executor.execute("unknown")


def test_invalid_tool_name(executor):
    with pytest.raises(ValueError, match="non-empty string"):
        executor.execute(" ")


def test_invalid_arguments_type(executor):
    with pytest.raises(TypeError, match="dictionary"):
        executor.execute("add", ["10", "20"])


def test_tool_exception_is_recorded(executor):
    with pytest.raises(RuntimeError, match="Tool execution failed"):
        executor.execute("failing_tool")

    history = executor.get_execution_history()

    assert len(history) == 1
    assert history[0]["status"] == "failed"
    assert "RuntimeError" in history[0]["error"]
    assert history[0]["finished_at"] is not None


def test_clear_history(executor):
    executor.execute("add", {"a": 1, "b": 2})

    executor.clear_history()

    assert executor.get_execution_history() == []


def test_history_returns_copies(executor):
    executor.execute("add", {"a": 1, "b": 2})

    history = executor.get_execution_history()
    history[0]["status"] = "modified"

    assert executor.get_execution_history()[0]["status"] == "success"


def test_multiple_tool_executions(executor):
    assert executor.execute("add", {"a": 1, "b": 2}) == 3
    assert executor.execute("add", {"a": 5, "b": 5}) == 10

    assert len(executor.get_execution_history()) == 2
