
from persian_dataflow.llm.ollama_serving import OllamaServing


def main():
    print("=" * 60)
    print("OLLAMA SERVING INTEGRATION TEST")
    print("=" * 60)

    serving = OllamaServing(
        model="qwen3-local:latest",
        timeout=300,
        temperature=0.2,
    )

    try:
        serving.start_serving()
        print("Ollama connection: OK")
        print("Model: qwen3-local:latest")

        responses = serving.generate_from_input(
            user_inputs=[
                "در یک جمله توضیح بده هوش مصنوعی چیست."
            ],
            system_prompt=(
                "تو یک دستیار فارسی‌زبان هستی. "
                "فقط به فارسی روان و دقیق پاسخ بده."
            ),
        )

        assert len(responses) == 1
        assert isinstance(responses[0], str)
        assert responses[0].strip()

        print("\nGenerated response:")
        print(responses[0])

        print("\nGeneration test: PASSED")

    finally:
        serving.cleanup()


if __name__ == "__main__":
    main()
