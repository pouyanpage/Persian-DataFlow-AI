
import numpy as np

from persian_dataflow.embeddings.similarity import SimilarityEngine


def main():
    engine = SimilarityEngine()

    print("=" * 55)
    print("PERSIAN DATAFLOW - SIMILARITY ENGINE TEST")
    print("=" * 55)

    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])

    print("\n1. Cosine similarity")
    print("Same direction:", engine.cosine_similarity(a, b))
    print("Orthogonal:", engine.cosine_similarity(a, c))

    assert np.isclose(engine.cosine_similarity(a, b), 1.0)
    assert np.isclose(engine.cosine_similarity(a, c), 0.0)

    print("\n2. Similarity matrix")
    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])

    matrix = engine.similarity_matrix(vectors)
    print(matrix)

    assert matrix.shape == (3, 3)
    assert np.allclose(np.diag(matrix), 1.0)

    print("\n3. Top-K search")
    query = np.array([1.0, 0.0, 0.0])

    documents = np.array([
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.8, 0.2, 0.0],
        [-1.0, 0.0, 0.0],
    ])

    results = engine.search(query, documents, top_k=3)

    for rank, result in enumerate(results, start=1):
        print(
            f"Rank {rank}: index={result['index']}, "
            f"score={result['score']:.4f}"
        )

    assert results[0]["index"] == 1
    assert results[1]["index"] == 2
    assert results[2]["index"] == 0

    print("\n4. Minimum score filter")
    filtered = engine.search(
        query,
        documents,
        top_k=5,
        min_score=0.5,
    )

    print("Filtered results:", filtered)
    assert len(filtered) == 2

    print("\n5. Validation")
    try:
        engine.cosine_similarity([1, 2], [1, 2, 3])
        raise AssertionError("Dimension validation failed.")
    except ValueError:
        print("Dimension validation: OK")

    try:
        engine.cosine_similarity([0, 0], [1, 2])
        raise AssertionError("Zero-vector validation failed.")
    except ValueError:
        print("Zero-vector validation: OK")

    print("\nALL SIMILARITY TESTS PASSED")


if __name__ == "__main__":
    main()
