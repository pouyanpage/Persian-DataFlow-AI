
from __future__ import annotations

from typing import Any, Iterable, Sequence


class RAGEvaluator:
    """
    Evaluate document retrieval quality in a RAG system.

    Supported metrics:
    - Precision@K
    - Recall@K
    - Hit Rate
    - Mean Reciprocal Rank (MRR)
    """

    @staticmethod
    def _validate_ids(
        retrieved_ids: Sequence[str],
        relevant_ids: Iterable[str],
    ) -> tuple[list[str], set[str]]:
        if not isinstance(retrieved_ids, (list, tuple)):
            raise TypeError("retrieved_ids must be a list or tuple.")

        retrieved = list(retrieved_ids)

        if not all(
            isinstance(item, str) and item.strip()
            for item in retrieved
        ):
            raise ValueError(
                "All retrieved IDs must be non-empty strings."
            )

        relevant = list(relevant_ids)

        if not all(
            isinstance(item, str) and item.strip()
            for item in relevant
        ):
            raise ValueError(
                "All relevant IDs must be non-empty strings."
            )

        if len(retrieved) != len(set(retrieved)):
            raise ValueError("retrieved_ids must not contain duplicates.")

        return retrieved, set(relevant)

    @staticmethod
    def precision_at_k(
        retrieved_ids: Sequence[str],
        relevant_ids: Iterable[str],
        k: int,
    ) -> float:
        """Calculate Precision@K."""

        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer.")

        retrieved, relevant = RAGEvaluator._validate_ids(
            retrieved_ids,
            relevant_ids,
        )

        selected = retrieved[:k]

        if not selected:
            return 0.0

        hits = sum(item in relevant for item in selected)

        return hits / len(selected)

    @staticmethod
    def recall_at_k(
        retrieved_ids: Sequence[str],
        relevant_ids: Iterable[str],
        k: int,
    ) -> float:
        """Calculate Recall@K."""

        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer.")

        retrieved, relevant = RAGEvaluator._validate_ids(
            retrieved_ids,
            relevant_ids,
        )

        if not relevant:
            return 0.0

        hits = sum(item in relevant for item in retrieved[:k])

        return hits / len(relevant)

    @staticmethod
    def hit_rate(
        retrieved_ids: Sequence[str],
        relevant_ids: Iterable[str],
        k: int,
    ) -> float:
        """Return 1 if at least one relevant document is retrieved."""

        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer.")

        retrieved, relevant = RAGEvaluator._validate_ids(
            retrieved_ids,
            relevant_ids,
        )

        return float(any(item in relevant for item in retrieved[:k]))

    @staticmethod
    def reciprocal_rank(
        retrieved_ids: Sequence[str],
        relevant_ids: Iterable[str],
    ) -> float:
        """Calculate Reciprocal Rank for one query."""

        retrieved, relevant = RAGEvaluator._validate_ids(
            retrieved_ids,
            relevant_ids,
        )

        for rank, item in enumerate(retrieved, start=1):
            if item in relevant:
                return 1.0 / rank

        return 0.0

    @staticmethod
    def mean_reciprocal_rank(
        rankings: Sequence[Sequence[str]],
        relevant_sets: Sequence[Iterable[str]],
    ) -> float:
        """Calculate MRR across multiple queries."""

        if not isinstance(rankings, (list, tuple)):
            raise TypeError("rankings must be a list or tuple.")

        if not isinstance(relevant_sets, (list, tuple)):
            raise TypeError("relevant_sets must be a list or tuple.")

        if len(rankings) != len(relevant_sets):
            raise ValueError(
                "rankings and relevant_sets must have equal lengths."
            )

        if not rankings:
            return 0.0

        scores = [
            RAGEvaluator.reciprocal_rank(ranking, relevant)
            for ranking, relevant in zip(rankings, relevant_sets)
        ]

        return sum(scores) / len(scores)

    @staticmethod
    def evaluate_query(
        retrieved_ids: Sequence[str],
        relevant_ids: Iterable[str],
        k: int = 5,
    ) -> dict[str, float]:
        """Calculate all supported metrics for one query."""

        retrieved, relevant = RAGEvaluator._validate_ids(
            retrieved_ids,
            relevant_ids,
        )

        return {
            "precision_at_k": RAGEvaluator.precision_at_k(
                retrieved, relevant, k
            ),
            "recall_at_k": RAGEvaluator.recall_at_k(
                retrieved, relevant, k
            ),
            "hit_rate": RAGEvaluator.hit_rate(
                retrieved, relevant, k
            ),
            "reciprocal_rank": RAGEvaluator.reciprocal_rank(
                retrieved, relevant
            ),
        }

    @staticmethod
    def evaluate_dataset(
        rankings: Sequence[Sequence[str]],
        relevant_sets: Sequence[Iterable[str]],
        k: int = 5,
    ) -> dict[str, Any]:
        """Evaluate retrieval across a dataset of queries."""

        if not isinstance(rankings, (list, tuple)):
            raise TypeError("rankings must be a list or tuple.")

        if not isinstance(relevant_sets, (list, tuple)):
            raise TypeError("relevant_sets must be a list or tuple.")

        if len(rankings) != len(relevant_sets):
            raise ValueError(
                "rankings and relevant_sets must have equal lengths."
            )

        if not rankings:
            raise ValueError("Evaluation dataset cannot be empty.")

        results = [
            RAGEvaluator.evaluate_query(
                ranking,
                relevant,
                k,
            )
            for ranking, relevant in zip(rankings, relevant_sets)
        ]

        return {
            "query_count": len(results),
            "k": k,
            "precision_at_k": sum(
                item["precision_at_k"] for item in results
            ) / len(results),
            "recall_at_k": sum(
                item["recall_at_k"] for item in results
            ) / len(results),
            "hit_rate": sum(
                item["hit_rate"] for item in results
            ) / len(results),
            "mrr": sum(
                item["reciprocal_rank"] for item in results
            ) / len(results),
            "per_query": results,
        }
