
from __future__ import annotations

from typing import Any

from persian_dataflow.agents.agent import Agent
from persian_dataflow.rag.rag_engine import RAGEngine


class DataAssistant:
    """
    Persian conversational assistant integrating Agent and RAG.
    Supports normal chat, RAG, and controlled tool calling.
    """

    def __init__(
        self,
        agent: Agent,
        rag_engine: RAGEngine | None = None,
    ) -> None:
        if not isinstance(agent, Agent):
            raise TypeError("agent must be an Agent instance.")

        if rag_engine is not None and not isinstance(rag_engine, RAGEngine):
            raise TypeError("rag_engine must be a RAGEngine instance.")

        self.agent = agent
        self.rag_engine = rag_engine

    def chat(
        self,
        message: str,
        use_rag: bool = False,
        use_tools: bool = False,
    ) -> str:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string.")

        if not isinstance(use_rag, bool):
            raise TypeError("use_rag must be a boolean.")

        if not isinstance(use_tools, bool):
            raise TypeError("use_tools must be a boolean.")

        if use_rag and use_tools:
            raise ValueError("RAG and tool calling cannot be enabled together.")

        message = message.strip()

        if use_rag:
            if self.rag_engine is None:
                raise RuntimeError("RAG engine is not configured.")

            result = self.rag_engine.query(message)

            if not isinstance(result, dict) or not isinstance(
                result.get("answer"), str
            ):
                raise RuntimeError("RAG engine returned an invalid response.")

            answer = result["answer"].strip()

            if not answer:
                raise RuntimeError("RAG engine returned an empty answer.")

            self.agent.memory.add_exchange(message, answer)
            return answer

        if use_tools:
            return self.agent.run_with_tools(message)

        return self.agent.run(message)

    def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> Any:
        return self.agent.execute_tool(tool_name, arguments)

    def get_history(self) -> list[dict[str, str]]:
        return self.agent.get_history()

    def clear_history(self) -> None:
        self.agent.clear_memory()

    def get_available_tools(self) -> list[dict[str, str]]:
        return self.agent.get_available_tools()

    def cleanup(self) -> None:
        self.agent.cleanup()
