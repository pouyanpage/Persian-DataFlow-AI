
from persian_dataflow.rag.rag_evaluator import RAGEvaluator


def test_perfect_retrieval():
    result = RAGEvaluator.evaluate_query(
        retrieved_ids=["a", "b", "c"],
        relevant_ids={"a", "c"},
        k=3,
    )

    assert abs(result["precision_at_k"] - 2 / 3) < 1e-9
    assert result["recall_at_k"] == 1.0
    assert result["hit_rate"] == 1.0
    assert result["reciprocal_rank"] == 1.0


def test_partial_retrieval():
    result = RAGEvaluator.evaluate_query(
        retrieved_ids=["x", "b", "a"],
        relevant_ids={"a", "b"},
        k=2,
    )

    assert result["precision_at_k"] == 0.5
    assert result["recall_at_k"] == 0.5
    assert result["hit_rate"] == 1.0
    assert result["reciprocal_rank"] == 0.5


def test_no_relevant_results():
    result = RAGEvaluator.evaluate_query(
        retrieved_ids=["x", "y", "z"],
        relevant_ids={"a", "b"},
        k=3,
    )

    assert result["precision_at_k"] == 0.0
    assert result["recall_at_k"] == 0.0
    assert result["hit_rate"] == 0.0
    assert result["reciprocal_rank"] == 0.0


def test_dataset_evaluation():
    result = RAGEvaluator.evaluate_dataset(
        rankings=[
            ["a", "b", "c"],
            ["x", "b", "a"],
        ],
        relevant_sets=[
            {"a", "c"},
            {"a", "b"},
        ],
        k=2,
    )

    assert result["query_count"] == 2
    assert result["k"] == 2
    assert abs(result["precision_at_k"] - 0.5) < 1e-9
    assert abs(result["recall_at_k"] - 0.5) < 1e-9
    assert result["hit_rate"] == 1.0
    assert result["mrr"] == 0.75


def test_invalid_k():
    try:
        RAGEvaluator.precision_at_k(["a"], {"a"}, 0)
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_duplicate_ids():
    try:
        RAGEvaluator.evaluate_query(
            ["a", "a"],
            {"a"},
            k=2,
        )
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_empty_dataset():
    try:
        RAGEvaluator.evaluate_dataset([], [], k=5)
        assert False, "Expected ValueError"
    except ValueError:
        pass


if __name__ == "__main__":
    test_perfect_retrieval()
    test_partial_retrieval()
    test_no_relevant_results()
    test_dataset_evaluation()
    test_invalid_k()
    test_duplicate_ids()
    test_empty_dataset()

    print("=" * 55)
    print("RAG EVALUATOR TESTS")
    print("=" * 55)
    print("Perfect retrieval: PASSED")
    print("Partial retrieval: PASSED")
    print("No relevant results: PASSED")
    print("Dataset evaluation: PASSED")
    print("Invalid K validation: PASSED")
    print("Duplicate ID validation: PASSED")
    print("Empty dataset validation: PASSED")
    print("=" * 55)
    print("ALL RAG EVALUATOR TESTS PASSED")
