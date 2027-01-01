
import os

import pytest

from persian_dataflow.agents import Agent, DataAssistant, ToolRegistry
from persian_dataflow.llm.llm_manager import LLMManager
from persian_dataflow.llm.ollama_serving import OllamaServing


def create_llm_manager():
    model = os.getenv("OLLAMA_MODEL", "qwen3-local:latest")

    serving = OllamaServing(
        model=model,
        base_url="http://127.0.0.1:11434",
        timeout=180,
    )

    return LLMManager(serving=serving, model=model)


@pytest.mark.integration
def test_data_assistant_with_real_ollama():
    llm_manager = create_llm_manager()

    assistant = DataAssistant(
        agent=Agent(llm_manager=llm_manager)
    )

    try:
        answer = assistant.chat(
            "سلام. خودت را به زبان فارسی در یک جمله معرفی کن."
        )

        assert isinstance(answer, str)
        assert answer.strip()

        history = assistant.get_history()
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

        print("\nAssistant:", answer)

    finally:
        assistant.cleanup()


@pytest.mark.integration
def test_data_assistant_tool_calling_with_real_ollama():
    llm_manager = create_llm_manager()

    execution_results = []

    def multiply(a: int, b: int) -> int:
        result = a * b
        execution_results.append(result)
        return result

    registry = ToolRegistry()

    registry.register(
        multiply,
        name="multiply",
        description=(
            "multiply(a, b): محاسبه حاصل ضرب دو عدد صحیح. "
            "برای اجرای این ابزار باید arguments شامل a و b باشد."
        ),
    )

    assistant = DataAssistant(
        agent=Agent(
            llm_manager=llm_manager,
            tool_registry=registry,
        )
    )

    try:
        answer = assistant.chat(
            (
                "حتماً ابزار multiply را اجرا کن. "
                "مقدار a برابر 7 و مقدار b برابر 8 است. "
                "بعد از اجرای ابزار، نتیجه را به فارسی اعلام کن."
            ),
            use_tools=True,
        )

        assert isinstance(answer, str)
        assert answer.strip()

        # اطمینان از اینکه ابزار واقعاً توسط مدل فراخوانی شده است.
        assert execution_results == [56], (
            f"Tool was not executed correctly. "
            f"Execution results: {execution_results}"
        )

        assert "56" in answer

        history = assistant.get_history()
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

        print("\nTool execution results:", execution_results)
        print("\nAssistant:", answer)

    finally:
        assistant.cleanup()
