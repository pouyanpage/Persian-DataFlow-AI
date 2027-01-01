
import pytest

from persian_dataflow.agents.tool_registry import ToolRegistry


def test_register_and_get_tool():
    registry = ToolRegistry()

    @registry.register()
    def greet(name):
        return f"Hello {name}"

    assert registry.get("greet") is greet
    assert "greet" in registry
    assert len(registry) == 1


def test_register_with_custom_name():
    registry = ToolRegistry()

    @registry.register(
        name="persian_greeting",
        description="Generate a Persian greeting",
    )
    def greet():
        return "سلام"

    assert registry.get("persian_greeting") is greet
    assert registry.describe("persian_greeting") == {
        "name": "persian_greeting",
        "description": "Generate a Persian greeting",
    }


def test_execute_tool():
    registry = ToolRegistry()

    @registry.register()
    def add(a, b):
        return a + b

    assert registry.execute("add", 10, 20) == 30


def test_list_tools():
    registry = ToolRegistry()

    @registry.register(description="Second tool")
    def second():
        pass

    @registry.register(description="First tool")
    def first():
        pass

    assert registry.names() == ["first", "second"]

    assert registry.list_tools() == [
        {"name": "first", "description": "First tool"},
        {"name": "second", "description": "Second tool"},
    ]


def test_duplicate_registration_raises_error():
    registry = ToolRegistry()

    @registry.register()
    def greet():
        pass

    with pytest.raises(ValueError, match="already registered"):
        registry.register(greet)


def test_unknown_tool_raises_error():
    registry = ToolRegistry()

    with pytest.raises(KeyError, match="not registered"):
        registry.get("unknown")


def test_empty_tool_name_raises_error():
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="non-empty string"):
        registry.get(" ")


def test_tool_execution_propagates_exception():
    registry = ToolRegistry()

    @registry.register()
    def failing_tool():
        raise RuntimeError("Tool failed")

    with pytest.raises(RuntimeError, match="Tool failed"):
        registry.execute("failing_tool")
