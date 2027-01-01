
from __future__ import annotations

from typing import Any, Callable


class ToolRegistry:
    """Registry for tools available to Persian DataFlow agents."""

    def __init__(self) -> None:
        self._tools: dict[str, dict[str, Any]] = {}

    def register(
        self,
        tool: Callable | None = None,
        *,
        name: str | None = None,
        description: str = "",
    ) -> Callable:

        def decorator(func: Callable) -> Callable:
            if not callable(func):
                raise TypeError("Only callable objects can be registered.")

            tool_name = name or getattr(func, "__name__", None)

            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ValueError("Tool name must be a non-empty string.")

            tool_name = tool_name.strip()

            if not isinstance(description, str):
                raise TypeError("Tool description must be a string.")

            if tool_name in self._tools:
                raise ValueError(
                    f"Tool '{tool_name}' is already registered."
                )

            self._tools[tool_name] = {
                "function": func,
                "description": description.strip(),
            }

            return func

        if tool is not None:
            return decorator(tool)

        return decorator

    def get(self, name: str) -> Callable:
        """Get a registered tool by name."""

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool name must be a non-empty string.")

        try:
            return self._tools[name]["function"]
        except KeyError:
            available = ", ".join(self.names()) or "none"
            raise KeyError(
                f"Tool '{name}' is not registered. "
                f"Available tools: {available}"
            ) from None

    def describe(self, name: str) -> dict[str, str]:
        """Return tool metadata."""

        self.get(name)

        return {
            "name": name,
            "description": self._tools[name]["description"],
        }

    def list_tools(self) -> list[dict[str, str]]:
        """Return metadata for all registered tools."""

        return [
            {
                "name": tool_name,
                "description": metadata["description"],
            }
            for tool_name, metadata in sorted(self._tools.items())
        ]

    def execute(
        self,
        tool_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Execute a registered tool."""

        tool_function = self.get(tool_name)
        return tool_function(*args, **kwargs)

    def names(self) -> list[str]:
        """Return registered tool names."""

        return sorted(self._tools.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)
