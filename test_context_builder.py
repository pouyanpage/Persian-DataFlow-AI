
from persian_dataflow.rag.context_builder import ContextBuilder


def main():
    builder = ContextBuilder()

    documents = [
        {
            "id": "doc-1",
            "text": "تهران پایتخت ایران است.",
            "score": 0.92,
            "metadata": {"category": "geography"},
        },
        {
            "id": "doc-2",
            "text": "ایران در خاورمیانه قرار دارد.",
            "score": 0.81,
            "metadata": {"category": "geography"},
        },
    ]

    # 1. Build context
    context = builder.build(documents)

    assert "تهران پایتخت ایران است." in context
    assert "ایران در خاورمیانه قرار دارد." in context
    assert "[سند 1]" in context
    assert "[سند 2]" in context
    assert "0.9200" in context

    print("Context building: OK")

    # 2. Build user prompt
    prompt = builder.build_user_prompt(
        question="پایتخت ایران کجاست؟",
        context=context,
    )

    assert "پایتخت ایران کجاست؟" in prompt
    assert "تهران پایتخت ایران است." in prompt

    print("User prompt building: OK")

    # 3. Empty documents
    assert builder.build([]) == ""
    print("Empty documents: OK")

    # 4. Empty context
    empty_prompt = builder.build_user_prompt(
        question="ایران کجاست؟",
        context="",
    )

    assert "هیچ سند مرتبطی پیدا نشد." in empty_prompt
    print("Empty context handling: OK")

    # 5. Invalid document
    try:
        builder.build([{"score": 0.9}])
        raise AssertionError("Invalid document was accepted")
    except ValueError:
        print("Invalid document validation: OK")

    print("=" * 45)
    print("ALL CONTEXT BUILDER TESTS PASSED")
    print("=" * 45)


if __name__ == "__main__":
    main()
