
import shutil
import numpy as np

from persian_dataflow.embeddings import EmbeddingConfig, EmbeddingManager
from persian_dataflow.vector_store import VectorStore
from persian_dataflow.vector_store.vector_retriever import VectorRetriever


DB_PATH = "./test_vector_retriever_db"
MODEL_PATH = "./models/yalda-embedding"


def main():
    shutil.rmtree(DB_PATH, ignore_errors=True)

    print("=" * 60)
    print("VECTOR RETRIEVER - REAL YALDA MODEL TEST")
    print("=" * 60)

    config = EmbeddingConfig(
        model_name_or_path=MODEL_PATH,
        device="auto",
        batch_size=8,
        normalize_embeddings=True,
        max_seq_length=512,
    )

    manager = EmbeddingManager(config)
    store = VectorStore(DB_PATH, dimension=1024)

    retriever = VectorRetriever(
        embedding_manager=manager,
        vector_store=store,
    )

    documents = [
        "تهران پایتخت ایران و بزرگ‌ترین شهر کشور است.",
        "یادگیری ماشین یکی از شاخه‌های هوش مصنوعی است.",
        "برای پخت برنج ابتدا باید آن را شست و سپس پخت.",
        "پردازش زبان طبیعی به کامپیوتر کمک می‌کند زبان انسان را درک کند.",
        "اصفهان یکی از شهرهای تاریخی ایران است.",
    ]

    metadata = [
        {"category": "geography", "city": "تهران"},
        {"category": "technology", "topic": "machine learning"},
        {"category": "cooking", "topic": "rice"},
        {"category": "technology", "topic": "NLP"},
        {"category": "geography", "city": "اصفهان"},
    ]

    try:
        # 1. Add documents
        ids = retriever.add_texts(documents, metadata)

        assert len(ids) == 5
        assert store.count == 5
        print("Add documents: OK")

        # 2. Retrieve Persian query
        query = "پایتخت کشور ایران کدام شهر است؟"

        results = retriever.retrieve(
            query=query,
            top_k=3,
        )

        assert len(results) == 3
        assert results[0]["text"] == documents[0]
        print("Semantic retrieval: OK")

        print("\nQuery:", query)
        print("\nTop results:")

        for index, result in enumerate(results, start=1):
            print(
                f"{index}. {result['text']} "
                f"(score={result['score']:.4f})"
            )

        # 3. Save
        retriever.save()
        print("\nPersistence: OK")

        # 4. Reload
        restored_store = VectorStore(DB_PATH, dimension=1024)

        assert restored_store.count == 5
        print("Reload: OK")

        # 5. Verify metadata
        restored_item = restored_store.get(ids[0])

        assert restored_item is not None
        assert restored_item["document"]["metadata"]["city"] == "تهران"
        print("Metadata preservation: OK")

        # 6. GPU verification
        import torch

        print("\nDevice:", manager.device)
        print("CUDA available:", torch.cuda.is_available())

        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
            print(
                "GPU memory:",
                round(
                    torch.cuda.memory_allocated(0) / (1024 ** 3),
                    2,
                ),
                "GB",
            )

        print("\nALL VECTOR RETRIEVER TESTS PASSED")

    finally:
        retriever.cleanup()


if __name__ == "__main__":
    main()
