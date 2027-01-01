
from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from persian_dataflow.agents.tool_registry import ToolRegistry


class AgentExecutor:
    """
    Execute registered tools for Persian DataFlow agents.

    Features:
    - Tool name validation
    - Controlled tool execution
    - Execution time measurement
    - Execution logging
    - Exception tracking
    """

    def __init__(self, registry: ToolRegistry) -> None:
        if not isinstance(registry, ToolRegistry):
            raise TypeError("registry must be a ToolRegistry instance.")

        self.registry = registry
        self.execution_history: list[dict[str, Any]] = []

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> Any:
        """Execute a registered tool and record its result."""

        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError("tool_name must be a non-empty string.")

        if arguments is None:
            arguments = {}

        if not isinstance(arguments, dict):
            raise TypeError("arguments must be a dictionary.")

        tool_name = tool_name.strip()

        if tool_name not in self.registry:
            raise KeyError(f"Unknown tool: '{tool_name}'.")

        started_at = datetime.now().astimezone()
        start_time = time.perf_counter()

        record = {
            "tool": tool_name,
            "status": "running",
            "started_at": started_at.isoformat(timespec="milliseconds"),
            "finished_at": None,
            "duration_seconds": None,
            "error": None,
        }

        self.execution_history.append(record)

        try:
            result = self.registry.execute(
                tool_name,
                **arguments,
            )

        except Exception as exc:
            record["status"] = "failed"
            record["finished_at"] = (
                datetime.now()
                .astimezone()
                .isoformat(timespec="milliseconds")
            )
            record["duration_seconds"] = round(
                time.perf_counter() - start_time,
                6,
            )
            record["error"] = f"{type(exc).__name__}: {exc}"

            raise

        record["status"] = "success"
        record["finished_at"] = (
            datetime.now()
            .astimezone()
            .isoformat(timespec="milliseconds")
        )
        record["duration_seconds"] = round(
            time.perf_counter() - start_time,
            6,
        )

        return result

    def get_execution_history(self) -> list[dict[str, Any]]:
        """Return a copy of execution history."""

        return [
            record.copy()
            for record in self.execution_history
        ]

    def clear_history(self) -> None:
        """Clear execution history."""

        self.execution_history.clear()
