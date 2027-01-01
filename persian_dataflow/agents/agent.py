
from __future__ import annotations

import json
from typing import Any

from persian_dataflow.agents.agent_executor import AgentExecutor
from persian_dataflow.agents.agent_memory import AgentMemory
from persian_dataflow.agents.tool_registry import ToolRegistry
from persian_dataflow.llm.llm_manager import LLMManager


class Agent:
    """
    Core agent coordinating LLM responses, tools, and conversation memory.
    Supports controlled JSON-based tool calling.
    """

    def __init__(
        self,
        llm_manager: LLMManager,
        tool_registry: ToolRegistry | None = None,
        memory: AgentMemory | None = None,
        system_prompt: str | None = None,
    ) -> None:
        if not isinstance(llm_manager, LLMManager):
            raise TypeError("llm_manager must be an LLMManager instance.")

        if tool_registry is not None and not isinstance(tool_registry, ToolRegistry):
            raise TypeError("tool_registry must be a ToolRegistry instance.")

        if memory is not None and not isinstance(memory, AgentMemory):
            raise TypeError("memory must be an AgentMemory instance.")

        if system_prompt is not None and (
            not isinstance(system_prompt, str) or not system_prompt.strip()
        ):
            raise ValueError("system_prompt must be a non-empty string.")

        self.llm_manager = llm_manager
        self.tool_registry = tool_registry or ToolRegistry()
        self.executor = AgentExecutor(self.tool_registry)
        self.memory = memory or AgentMemory()

        self.system_prompt = (
            system_prompt.strip()
            if system_prompt
            else "You are a helpful Persian-speaking data assistant. "
            "Answer clearly and accurately in Persian."
        )

    def _generate(self, prompt: str) -> str:
        responses = self.llm_manager.generate(
            user_inputs=[prompt],
            system_prompt=self.system_prompt,
        )

        if not responses or not isinstance(responses[0], str):
            raise RuntimeError("LLM returned an invalid response.")

        answer = responses[0].strip()

        if not answer:
            raise RuntimeError("LLM returned an empty response.")

        return answer

    def run(self, user_input: str) -> str:
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("user_input must be a non-empty string.")

        user_input = user_input.strip()
        history = self.memory.get_context()

        prompt = (
            f"Conversation history:\n{history}\n\n"
            f"User: {user_input}\n"
            "Assistant:"
        )

        answer = self._generate(prompt)
        self.memory.add_exchange(user_input, answer)

        return answer

    def run_with_tools(self, user_input: str) -> str:
        """
        Let the LLM select a registered tool using a strict JSON protocol.

        The tool is executed only after validating its name and arguments.
        """

        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("user_input must be a non-empty string.")

        user_input = user_input.strip()
        tools = self.tool_registry.list_tools()

        if not tools:
            return self.run(user_input)

        history = self.memory.get_context()

        prompt = f"""
You are a Persian AI agent with access to registered tools.

Conversation history:
{history}

Available tools:
{json.dumps(tools, ensure_ascii=False)}

User request:
{user_input}

Decide whether a tool is required.

If a tool is required, return ONLY valid JSON:
{{
  "type": "tool_call",
  "tool": "registered_tool_name",
  "arguments": {{}}
}}

If no tool is required, return ONLY valid JSON:
{{
  "type": "final",
  "answer": "Your Persian response"
}}

Rules:
- Use only tools from the available tools list.
- Never invent a tool name.
- Arguments must be a JSON object.
- Do not include Markdown or explanations outside JSON.
- Do not execute tools yourself.
"""

        raw_response = self._generate(prompt)
        decision = self._parse_tool_decision(raw_response)

        if decision["type"] == "final":
            answer = decision["answer"].strip()

            if not answer:
                raise RuntimeError("Agent returned an empty final answer.")

            self.memory.add_exchange(user_input, answer)
            return answer

        tool_name = decision["tool"]
        arguments = decision["arguments"]

        if tool_name not in self.tool_registry:
            raise ValueError(
                f"LLM selected an unregistered tool: '{tool_name}'."
            )

        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        tool_result = self.executor.execute(tool_name, arguments)

        result_text = json.dumps(
            tool_result,
            ensure_ascii=False,
            default=str,
        )

        final_prompt = f"""
User request:
{user_input}

Executed tool:
{tool_name}

Tool result:
{result_text}

Provide a clear and accurate Persian response based on the tool result.
Do not claim that the tool did something not represented in its result.
"""

        answer = self._generate(final_prompt)
        self.memory.add_exchange(user_input, answer)

        return answer

    @staticmethod
    def _parse_tool_decision(response: str) -> dict[str, Any]:
        if not isinstance(response, str) or not response.strip():
            raise ValueError("Tool decision response must be a non-empty string.")

        content = response.strip()

        if content.startswith("```"):
            lines = content.splitlines()

            if len(lines) >= 3 and lines[-1].strip() == "```":
                content = "\n".join(lines[1:-1]).strip()

        try:
            decision = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "LLM returned invalid JSON for tool decision."
            ) from exc

        if not isinstance(decision, dict):
            raise ValueError("Tool decision must be a JSON object.")

        decision_type = decision.get("type")

        if decision_type == "final":
            answer = decision.get("answer")

            if not isinstance(answer, str):
                raise ValueError("Final answer must be a string.")

            return {
                "type": "final",
                "answer": answer,
            }

        if decision_type == "tool_call":
            tool_name = decision.get("tool")
            arguments = decision.get("arguments")

            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ValueError("Tool name must be a non-empty string.")

            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object.")

            return {
                "type": "tool_call",
                "tool": tool_name.strip(),
                "arguments": arguments,
            }

        raise ValueError("Unsupported agent decision type.")

    def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> Any:
        return self.executor.execute(tool_name, arguments)

    def get_available_tools(self) -> list[dict[str, str]]:
        return self.tool_registry.list_tools()

    def get_history(self) -> list[dict[str, str]]:
        return self.memory.get_messages()

    def clear_memory(self) -> None:
        self.memory.clear()

    def cleanup(self) -> None:
        self.llm_manager.cleanup()
