
import shutil

from dataflow.core.llm_serving import LLMServingABC

from persian_dataflow.embeddings import (
    EmbeddingConfig,
    EmbeddingManager,
)
from persian_dataflow.llm.llm_manager import LLMManager
from persian_dataflow.vector_store import VectorStore
from persian_dataflow.vector_store.vector_retriever import VectorRetriever
from persian_dataflow.rag.rag_config import RAGConfig
from persian_dataflow.rag.rag_engine import RAGEngine


DB_PATH = "./test_rag_engine_db"
MODEL_PATH = "./models/yalda-embedding"


class MockLLMServing(LLMServingABC):
    """Local fake LLM serving for integration testing."""

    def __init__(self):
        self.call_count = 0

    def generate_from_input(self, user_inputs, system_prompt):
        self.call_count += 1

        responses = []

        for prompt in user_inputs:
            if "تهران پایتخت ایران است" in prompt:
                responses.append(
                    "بر اساس اسناد بازیابی‌شده، تهران پایتخت ایران است."
                )
            else:
                responses.append(
                    "اطلاعات کافی در اسناد موجود نیست."
                )

        return responses

    def start_serving(self):
        return None

    def cleanup(self):
        return None


def main():
    shutil.rmtree(DB_PATH, ignore_errors=True)

    print("=" * 55)
    print("RAG ENGINE INTEGRATION TEST")
    print("=" * 55)

    config = EmbeddingConfig(
        model_name_or_path=MODEL_PATH,
        device="auto",
        batch_size=8,
        normalize_embeddings=True,
    )

    embedding_manager = EmbeddingManager(config)
    vector_store = VectorStore(DB_PATH, dimension=1024)

    retriever = VectorRetriever(
        embedding_manager=embedding_manager,
        vector_store=vector_store,
    )

    mock_serving = MockLLMServing()
    llm_manager = LLMManager(serving=mock_serving)

    rag = RAGEngine(
        retriever=retriever,
        llm_manager=llm_manager,
        config=RAGConfig(top_k=3),
    )

    try:
        # 1. Index documents
        documents = [
            "تهران پایتخت ایران است و بزرگ‌ترین شهر کشور محسوب می‌شود.",
            "اصفهان یکی از شهرهای تاریخی و زیبای ایران است.",
            "یادگیری ماشین یکی از شاخه‌های هوش مصنوعی است.",
            "برنج یکی از مواد غذایی پرمصرف در ایران است.",
        ]

        retriever.add_texts(documents)

        assert vector_store.count == 4
        print("Document indexing: OK")

        # 2. Ask a question
        result = rag.query("پایتخت ایران کدام شهر است؟")

        assert result["question"] == "پایتخت ایران کدام شهر است؟"
        assert len(result["sources"]) == 3
        assert result["retrieval_count"] == 3
        assert "تهران پایتخت ایران است" in result["answer"]

        print("RAG query: OK")
        print("Answer:", result["answer"])

        # 3. Verify sources
        assert result["sources"][0]["text"].startswith("تهران")
        print("Source retrieval: OK")

        # 4. Verify LLM call
        assert mock_serving.call_count == 1
        print("LLM integration: OK")

        # 5. Verify empty question validation
        try:
            rag.query("   ")
            raise AssertionError("Empty question was accepted")
        except ValueError:
            print("Question validation: OK")

        # 6. Verify response structure
        expected_keys = {
            "question",
            "answer",
            "context",
            "sources",
            "retrieval_count",
        }

        assert set(result.keys()) == expected_keys
        print("Response structure: OK")

        print("=" * 55)
        print("ALL RAG ENGINE TESTS PASSED")
        print("=" * 55)

    finally:
        llm_manager.cleanup()
        retriever.cleanup()


if __name__ == "__main__":
    main()
