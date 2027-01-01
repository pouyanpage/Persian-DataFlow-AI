
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


MODEL_PATH = r"./models/yalda-embedding"
TOP_K = 3


def main():
    print("=" * 65)
    print("       YALDA PERSIAN EMBEDDING QUALITY TEST")
    print("=" * 65)

    # Persian retrieval queries
    queries = [
        "پایتخت ایران کدام شهر است؟",
        "چگونه با پایتون برنامه نویسی کنیم؟",
        "برای پخت برنج چه مراحلی لازم است؟",
        "علت اصلی بارش باران چیست؟",
        "یادگیری ماشین چه کاربردی دارد؟",
        "چگونه از سلامت باتری لپ تاپ مراقبت کنیم؟",
        "نقش قلب در بدن انسان چیست؟",
        "انرژی خورشیدی چگونه تولید می شود؟",
    ]

    # Candidate documents
    documents = [
        "تهران بزرگترین شهر ایران و پایتخت کشور ایران است.",
        "اصفهان شهری تاریخی در مرکز ایران است.",
        "پایتون یک زبان برنامه نویسی محبوب است که برای توسعه نرم افزار و هوش مصنوعی استفاده می شود.",
        "زبان جاوا در ساخت برنامه های سازمانی و نرم افزارهای مختلف کاربرد دارد.",
        "برای پخت برنج ابتدا آن را بشویید، سپس با آب و مقدار مناسبی نمک بپزید.",
        "برای تهیه نان از آرد، آب، خمیرمایه و نمک استفاده می شود.",
        "باران زمانی تشکیل می شود که بخار آب متراکم شده و قطرات آب در ابرها به اندازه کافی سنگین شوند.",
        "باد بر اثر اختلاف فشار هوا و جابه جایی توده های هوا ایجاد می شود.",
        "یادگیری ماشین شاخه ای از هوش مصنوعی است که به سیستم ها امکان یادگیری الگوها از داده ها را می دهد.",
        "پایگاه داده برای ذخیره سازی و مدیریت اطلاعات استفاده می شود.",
        "برای مراقبت از باتری لپ تاپ بهتر است از گرمای زیاد جلوگیری کنید و باتری را در شرایط مناسب نگه دارید.",
        "صفحه نمایش لپ تاپ تصاویر را با استفاده از پیکسل ها نمایش می دهد.",
        "قلب خون را در بدن پمپاژ می کند و اکسیژن و مواد مغذی را به بافت ها می رساند.",
        "ریه ها وظیفه تبادل اکسیژن و دی اکسید کربن را بر عهده دارند.",
        "پنل های خورشیدی نور خورشید را با استفاده از سلول های فتوولتائیک به انرژی الکتریکی تبدیل می کنند.",
        "نیروگاه بادی با استفاده از حرکت باد و توربین ها برق تولید می کند.",
    ]

    # Correct document index for each query
    expected = [0, 2, 4, 6, 8, 10, 12, 14]

    print("\nLoading model on GPU...")
    model = SentenceTransformer(MODEL_PATH, device="cuda")

    print("Model loaded:", model.device)

    print("\nGenerating embeddings...")

    query_vectors = model.encode(
        queries,
        batch_size=4,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    document_vectors = model.encode(
        documents,
        batch_size=4,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    similarities = query_vectors @ document_vectors.T

    correct_at_1 = 0
    recall_at_3 = 0
    reciprocal_rank_sum = 0.0

    print("\n" + "=" * 65)
    print("RETRIEVAL RESULTS")
    print("=" * 65)

    for i, query in enumerate(queries):
        ranking = np.argsort(similarities[i])[::-1]
        expected_index = expected[i]

        rank = int(np.where(ranking == expected_index)[0][0]) + 1

        if rank == 1:
            correct_at_1 += 1

        if rank <= TOP_K:
            recall_at_3 += 1

        reciprocal_rank_sum += 1.0 / rank

        print(f"\nQuery {i + 1}: {query}")
        print(f"Expected document rank: {rank}")
        print(f"Expected similarity: {similarities[i][expected_index]:.4f}")

        print("Top 3 results:")

        for position, doc_index in enumerate(ranking[:TOP_K], start=1):
            marker = " <-- CORRECT" if doc_index == expected_index else ""
            print(
                f"  {position}. Score={similarities[i][doc_index]:.4f} "
                f"| {documents[doc_index]}{marker}"
            )

    total = len(queries)

    accuracy_at_1 = correct_at_1 / total
    recall_at_3_score = recall_at_3 / total
    mrr_at_3 = reciprocal_rank_sum / total

    print("\n" + "=" * 65)
    print("FINAL METRICS")
    print("=" * 65)

    print(f"Accuracy@1 : {accuracy_at_1:.4f} ({correct_at_1}/{total})")
    print(f"Recall@3   : {recall_at_3_score:.4f} ({recall_at_3}/{total})")
    print(f"MRR@3      : {mrr_at_3:.4f}")
    print(f"Embedding dimension: {query_vectors.shape[1]}")
    print(f"All vectors finite: {bool(np.isfinite(query_vectors).all() and np.isfinite(document_vectors).all())}")

    if torch.cuda.is_available():
        memory = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"GPU memory allocated: {memory:.2f} GB")

    print("\nYALDA RETRIEVAL TEST COMPLETED")


if __name__ == "__main__":
    main()
