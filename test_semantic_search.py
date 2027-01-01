
import numpy as np
import pandas as pd

from persian_dataflow.embeddings import EmbeddingConfig, EmbeddingManager
from persian_dataflow.operators import TextEmbedding, SemanticSearch


class MemoryStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe.copy(deep=True)

    def read(self, key):
        if key != "dataframe":
            raise KeyError(key)
        return self.dataframe

    def write(self, dataframe):
        self.dataframe = dataframe.copy(deep=True)


def main():
    print("=" * 65)
    print("       YALDA SEMANTIC SEARCH INTEGRATION TEST")
    print("=" * 65)

    documents = pd.DataFrame({
        "text": [
            "تهران پایتخت ایران است و مرکز سیاسی کشور محسوب می‌شود.",
            "پاریس پایتخت فرانسه و یکی از شهرهای مهم اروپا است.",
            "یادگیری ماشین یکی از شاخه‌های هوش مصنوعی است.",
            "برای پخت برنج ابتدا باید آن را شست و سپس دم کرد.",
            "مدل‌های زبانی بزرگ برای پردازش زبان طبیعی استفاده می‌شوند.",
        ]
    })

    storage = MemoryStorage(documents)

    embedding_operator = TextEmbedding(
        text_column="text",
        embedding_column="embedding",
        model_name="models/yalda-embedding",
        batch_size=4,
        device="auto",
    )

    query_manager = EmbeddingManager(
        EmbeddingConfig(
            model_name_or_path="models/yalda-embedding",
            device="auto",
            normalize_embeddings=True,
        )
    )

    try:
        print("\n[1] Generating document embeddings...")
        embedding_operator.run(storage)

        print("Document embeddings generated.")

        queries = [
            {
                "text": "پایتخت کشور ایران کدام شهر است؟",
                "expected": "تهران",
            },
            {
                "text": "هوش مصنوعی و یادگیری ماشین",
                "expected": "یادگیری ماشین",
            },
            {
                "text": "روش آماده کردن برنج برای غذا",
                "expected": "برنج",
            },
        ]

        print("\n[2] Loading query embedding model...")
        query_manager.load_model()

        correct = 0

        for number, item in enumerate(queries, start=1):
            print(f"\nQuery {number}: {item['text']}")

            query_vector = query_manager.encode_one(
                f"query: {item['text']}"
            )

            search_storage = MemoryStorage(storage.dataframe)

            search_operator = SemanticSearch(
                query_vector=query_vector,
                embedding_column="embedding",
                score_column="similarity_score",
                top_k=3,
            )

            search_operator.run(search_storage)

            results = search_storage.dataframe

            for rank, (_, row) in enumerate(results.iterrows(), start=1):
                print(
                    f"  {rank}. [{row['similarity_score']:.4f}] "
                    f"{row['text']}"
                )

            top_text = results.iloc[0]["text"]

            if item["expected"] in top_text:
                correct += 1
                print("  Expected result: FOUND")
            else:
                print("  Expected result: NOT FOUND")

        print("\n[3] Evaluation")
        print(f"Correct top-1: {correct}/{len(queries)}")
        print(f"Accuracy@1: {correct / len(queries):.2%}")

        print("\n[4] Reports")
        print("Embedding:", embedding_operator.last_report)
        print("Search:", search_operator.last_report)

        assert correct == len(queries), (
            "Some queries did not retrieve the expected top result."
        )

        print("\n" + "=" * 65)
        print("SEMANTIC SEARCH TEST PASSED")
        print("=" * 65)

    finally:
        embedding_operator.cleanup()
        query_manager.cleanup()


if __name__ == "__main__":
    main()
