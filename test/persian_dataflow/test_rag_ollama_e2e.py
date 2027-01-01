from pathlib import Path
from tempfile import TemporaryDirectory

from persian_dataflow.embeddings import EmbeddingConfig, EmbeddingManager
from persian_dataflow.vector_store import VectorStore, VectorRetriever
from persian_dataflow.llm import LLMManager, OllamaServing
from persian_dataflow.rag import RAGEngine, RAGConfig


def main():
    print("=" * 65)
    print("PERSIAN DATAFLOW - REAL RAG + OLLAMA E2E TEST")
    print("=" * 65)

    embedding_manager = EmbeddingManager(
        EmbeddingConfig(
            model_name_or_path="models/yalda-embedding",
            device="auto",
            batch_size=16,
            normalize_embeddings=True,
            max_seq_length=512,
        )
    )

    serving = OllamaServing(
        model="qwen3-local:latest",
        base_url="http://127.0.0.1:11434",
        timeout=300,
        temperature=0.2,
    )

    llm_manager = None

    try:
        # 1. Load embedding model
        embedding_manager.load_model()

        print("\n[1] Embedding model loaded")
        print("Device:", embedding_manager.device)
        print("Dimension:", embedding_manager.dimension)

        # 2. Create temporary vector store
        with TemporaryDirectory(prefix="persian_rag_") as temp_dir:
            vector_store = VectorStore(
                storage_path=Path(temp_dir) / "vectors",
                dimension=embedding_manager.dimension,
            )

            retriever = VectorRetriever(
                embedding_manager=embedding_manager,
                vector_store=vector_store,
            )

            # 3. Index Persian documents
            documents = [
                (
                    "تهران پایتخت کشور ایران است. "
                    "این شهر بزرگ‌ترین شهر ایران از نظر جمعیت است."
                ),
                (
                    "اصفهان یکی از شهرهای تاریخی ایران است "
                    "و به دلیل معماری و آثار تاریخی شناخته می‌شود."
                ),
                (
                    "دریای خزر در شمال ایران قرار دارد "
                    "و بزرگ‌ترین دریاچه جهان محسوب می‌شود."
                ),
                (
                    "شیراز مرکز استان فارس است "
                    "و به شعر، باغ‌های تاریخی و حافظ شهرت دارد."
                ),
            ]

            metadata = [
                {"topic": "capital", "source": "document_1"},
                {"topic": "history", "source": "document_2"},
                {"topic": "geography", "source": "document_3"},
                {"topic": "culture", "source": "document_4"},
            ]

            ids = retriever.add_texts(
                texts=documents,
                metadatas=metadata,
            )

            retriever.save()

            print("\n[2] Documents indexed:", len(ids))
            print("[3] Vector store saved")
            print("Stored vectors:", vector_store.count)

            # 4. Connect real Ollama model
            serving.start_serving()

            llm_manager = LLMManager(
                serving=serving,
                model="qwen3-local:latest",
            )

            print("\n[4] Ollama connected")
            print("Model: qwen3-local")

            # 5. Build RAG engine
            rag = RAGEngine(
                retriever=retriever,
                llm_manager=llm_manager,
                config=RAGConfig(
                    top_k=3,
                    min_score=None,
                ),
            )

            # 6. Execute real RAG query
            question = "پایتخت ایران کدام شهر است؟"

            print("\n[5] Question:")
            print(question)

            result = rag.query(question)

            # 7. Validate retrieval
            assert result["retrieval_count"] > 0, (
                "No documents were retrieved."
            )

            assert result["sources"], (
                "Retrieved sources are empty."
            )

            assert result["context"].strip(), (
                "Retrieved context is empty."
            )

            assert result["answer"].strip(), (
                "Qwen generated an empty answer."
            )

            print("\n[6] Retrieved documents:")
            for index, source in enumerate(
                result["sources"], start=1
            ):
                print(
                    f"{index}. "
                    f"Score: {source['score']:.4f}"
                )
                print(source["text"])

            print("\n[7] Qwen answer:")
            print(result["answer"])

            # 8. Grounding check
            expected_answer = "تهران"

            assert expected_answer in result["context"], (
                "Expected answer is not present in retrieved context."
            )

            assert expected_answer in result["answer"], (
                "Qwen answer is not grounded in the expected document."
            )

            print("\n[8] Grounding validation: PASSED")
            print("RAG + Yalda + Qwen: PASSED")

            llm_manager.cleanup()
            llm_manager = None

            print("\nLLM cleanup: OK")

    finally:
        if llm_manager is not None:
            llm_manager.cleanup()

        embedding_manager.cleanup()
        print("Embedding cleanup: OK")

    print("\n" + "=" * 65)
    print("END-TO-END TEST COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()