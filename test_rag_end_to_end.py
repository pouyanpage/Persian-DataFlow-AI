
from pathlib import Path
import tempfile

from dataflow.core.llm_serving import LLMServingABC

from persian_dataflow.embeddings import EmbeddingConfig, EmbeddingManager
from persian_dataflow.vector_store import VectorStore, VectorRetriever
from persian_dataflow.rag import RAGConfig, RAGEngine
from persian_dataflow.llm import LLMManager


class MockLLMServing(LLMServingABC):

    def __init__(self):
        self.call_count = 0

    def generate_from_input(self, user_inputs, system_prompt):
        self.call_count += 1

        return [
            "بر اساس اسناد بازیابی‌شده، تهران پایتخت ایران است."
            if "تهران" in prompt
            else "اطلاعات کافی در اسناد بازیابی‌شده وجود ندارد."
            for prompt in user_inputs
        ]

    def start_serving(self):
        pass

    def cleanup(self):
        pass


def main():
    print("=" * 65)
    print("PERSIAN DATAFLOW - END TO END RAG TEST")
    print("=" * 65)

    model_path = Path("models/yalda-embedding")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    documents = [
        "تهران پایتخت ایران و بزرگ‌ترین شهر کشور است.",
        "اصفهان یکی از شهرهای تاریخی و زیبای ایران است.",
        "یادگیری ماشین یکی از شاخه‌های هوش مصنوعی است.",
        "برنج یکی از مواد غذایی اصلی در ایران محسوب می‌شود.",
        "دریای خزر در شمال ایران قرار دارد.",
    ]

    question = "پایتخت کشور ایران کدام شهر است؟"

    embedding_manager = EmbeddingManager(
        EmbeddingConfig(
            model_name_or_path=str(model_path),
            device="auto",
            batch_size=8,
            normalize_embeddings=True,
        )
    )

    retriever = None
    llm_manager = None

    try:
        # 1. Load embedding model
        embedding_manager.load_model()

        print("Embedding model: LOADED")
        print("Device:", embedding_manager.device)
        print("Dimension:", embedding_manager.dimension)

        # 2. Create temporary persistent vector store
        with tempfile.TemporaryDirectory() as temp_dir:
            store_path = Path(temp_dir) / "rag_vectors"

            vector_store = VectorStore(
                storage_path=store_path,
                dimension=embedding_manager.dimension,
            )

            retriever = VectorRetriever(
                embedding_manager=embedding_manager,
                vector_store=vector_store,
            )

            # 3. Index documents
            retriever.add_texts(documents)
            retriever.save()

            assert vector_store.count == len(documents)

            print("Document indexing: OK")
            print("Vector persistence: OK")

            # 4. Reload vector store
            reloaded_store = VectorStore(
                storage_path=store_path,
                dimension=embedding_manager.dimension,
            )

            assert reloaded_store.count == len(documents)

            retriever = VectorRetriever(
                embedding_manager=embedding_manager,
                vector_store=reloaded_store,
            )

            # 5. Retrieve documents
            retrieved = retriever.retrieve(
                question,
                top_k=3,
            )

            assert retrieved
            assert "تهران" in retrieved[0]["text"]

            print("Semantic retrieval: OK")
            print("Top result:", retrieved[0]["text"])
            print("Top score:", round(retrieved[0]["score"], 4))

            # 6. Initialize mock LLM
            mock_serving = MockLLMServing()

            llm_manager = LLMManager(
                serving=mock_serving
            )

            # 7. Initialize RAG engine
            rag_engine = RAGEngine(
                retriever=retriever,
                llm_manager=llm_manager,
                config=RAGConfig(
                    top_k=3,
                    min_score=None,
                ),
            )

            # 8. Execute RAG query
            result = rag_engine.query(question)

            assert result["question"] == question
            assert result["answer"]
            assert result["retrieval_count"] > 0
            assert result["sources"]
            assert "تهران" in result["answer"]
            assert mock_serving.call_count == 1

            print("RAG query: OK")
            print("Answer:", result["answer"])
            print("Retrieved sources:", result["retrieval_count"])
            print("LLM calls:", mock_serving.call_count)
            print("Source validation: OK")
            print("LLM integration: OK")

            print("=" * 65)
            print("END-TO-END RAG TEST PASSED")
            print("=" * 65)

    finally:
        if llm_manager is not None:
            llm_manager.cleanup()

        # VectorRetriever owns the embedding model lifecycle.
        if retriever is not None:
            retriever.cleanup()
        else:
            embedding_manager.cleanup()


if __name__ == "__main__":
    main()
