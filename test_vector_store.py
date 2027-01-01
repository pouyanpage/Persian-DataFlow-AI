
import shutil
import numpy as np

from persian_dataflow.vector_store import VectorStore


DB_PATH = "./test_vector_db_integration"


def main():
    shutil.rmtree(DB_PATH, ignore_errors=True)

    print("=" * 55)
    print("VECTOR STORE INTEGRATION TEST")
    print("=" * 55)

    store = VectorStore(DB_PATH, dimension=4)

    # 1. Add vectors
    vectors = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
    ], dtype=np.float32)

    texts = [
        "تهران پایتخت ایران است.",
        "هوش مصنوعی شاخه‌ای از علوم کامپیوتر است.",
        "ایران کشوری در خاورمیانه است.",
    ]

    ids = store.add_many(
        vectors=vectors,
        texts=texts,
        metadatas=[
            {"category": "geography"},
            {"category": "technology"},
            {"category": "geography"},
        ],
    )

    assert len(ids) == 3
    assert store.count == 3
    print("Add vectors: OK")

    # 2. Get vector
    item = store.get(ids[0])

    assert item["document"]["text"] == texts[0]
    assert np.allclose(item["vector"], vectors[0])
    print("Get vector: OK")

    # 3. Similarity search
    results = store.search(
        query_vector=np.array([1.0, 0.0, 0.0, 0.0]),
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["id"] == ids[0]
    assert results[0]["score"] > 0.99
    print("Similarity search: OK")
    print("Top result:", results[0]["text"])
    print("Top score:", round(results[0]["score"], 4))

    # 4. Delete
    assert store.delete(ids[1]) is True
    assert store.count == 2
    print("Delete vector: OK")

    # 5. Save
    store.save()
    print("Save to disk: OK")

    # 6. Reload
    restored = VectorStore(DB_PATH, dimension=4)

    assert restored.count == 2
    assert restored.get(ids[0])["document"]["text"] == texts[0]
    print("Reload from disk: OK")

    # 7. Dimension validation
    try:
        restored.add(
            vector=np.array([1.0, 2.0, 3.0]),
            text="Invalid dimension",
        )
        raise AssertionError("Dimension validation failed")
    except ValueError:
        print("Dimension validation: OK")

    print("=" * 55)
    print("ALL VECTOR STORE TESTS PASSED")
    print("=" * 55)


if __name__ == "__main__":
    main()
