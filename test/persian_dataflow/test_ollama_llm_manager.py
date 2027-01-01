
from persian_dataflow.llm import LLMManager, OllamaServing


def main():
    print("=" * 60)
    print("OLLAMA LLM MANAGER INTEGRATION TEST")
    print("=" * 60)

    serving = OllamaServing(
        model="qwen3-local:latest",
        timeout=300,
        temperature=0.2,
    )

    manager = LLMManager(
        serving=serving,
        model="qwen3-local:latest",
    )

    try:
        responses = manager.generate(
            user_inputs=[
                "DataFlow چیست؟ در دو جمله به فارسی توضیح بده."
            ],
            system_prompt=(
                "تو دستیار فارسی‌زبان پروژه Persian DataFlow AI هستی. "
                "پاسخ‌ها باید دقیق، کوتاه و فارسی باشند."
            ),
        )

        assert len(responses) == 1
        assert isinstance(responses[0], str)
        assert responses[0].strip()

        print("\nGenerated response:")
        print(responses[0])

        print("\nLLMManager + Ollama: PASSED")

    finally:
        manager.cleanup()

    assert manager.is_closed
    print("Cleanup: OK")


if __name__ == "__main__":
    main()
