import numpy as np
from sentence_transformers import SentenceTransformer


def main():
    model = SentenceTransformer(
        "intfloat/multilingual-e5-large",
        device="cpu")

    queries = [
        "query: پایتخت ایران کجاست؟",
        "query: چگونه برنامه پایتون بنویسیم؟",
        "query: برای پخت برنج چه کار کنیم؟",
    ]

    passages = [
        "passage: تهران پایتخت ایران است.",
        "passage: زبان پایتون برای برنامه نویسی استفاده می شود.",
        "passage: برای پخت برنج ابتدا آن را می شوییم.",
        "passage: فوتبال یک ورزش محبوب است.",
        "passage: زمین به دور خورشید می چرخد.",
        "passage: هامبورگ شهری در آلمان است.",
    ]

    expected = [0, 1, 2]

    q_vectors = model.encode(
        queries,
        normalize_embeddings=True,
    )

    p_vectors = model.encode(
        passages,
        normalize_embeddings=True,
    )

    similarities = q_vectors @ p_vectors.T

    correct = 0

    for i, query in enumerate(queries):
        ranking = np.argsort(similarities[i])[::-1]

        top_index = int(ranking[0])
        is_correct = top_index == expected[i]

        correct += int(is_correct)

        print(f"\nQuery: {query}")
        print(f"Expected: {passages[expected[i]]}")
        print(f"Top result: {passages[top_index]}")
        print(f"Similarity: {similarities[i][top_index]:.4f}")
        print(f"Correct: {is_correct}")

        print("Top 3 results:")

        for index in ranking[:3]:
            print(
                f"  {similarities[i][index]:.4f} "
                f"| {passages[index]}"
            )

    print(f"\nAccuracy@1: {correct}/{len(queries)}")


if __name__ == "__main__":
    main()