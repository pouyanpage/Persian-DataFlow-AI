import numpy as np
import pandas as pd

from persian_dataflow.operators import TextEmbedding


class MemoryStorage:
    """Simple in-memory storage for operator integration testing."""

    def __init__(self, dataframe):
        self.dataframe = dataframe.copy(deep=True)

    def read(self, key):
        if key != "dataframe":
            raise KeyError(f"Unknown key: {key}")
        return self.dataframe

    def write(self, dataframe):
        self.dataframe = dataframe.copy(deep=True)


def main():
    print("=" * 65)
    print("       TEXT EMBEDDING - YALDA INTEGRATION TEST")
    print("=" * 65)

    dataframe = pd.DataFrame({
        "text": [
            "تهران پایتخت ایران است.",
            "پایتخت فرانسه شهر پاریس است.",
            "یادگیری ماشین یکی از شاخه‌های هوش مصنوعی است.",
            "برای پخت برنج ابتدا باید آن را شست.",
        ]
    })

    storage = MemoryStorage(dataframe)

    operator = TextEmbedding(
        text_column="text",
        embedding_column="embedding",
        model_name="models/yalda-embedding",
        batch_size=4,
        device="auto",
        normalize_embeddings=True,
    )

    try:
        print("\n[1] Running TextEmbedding...")
        operator.run(storage)

        result = storage.dataframe

        print("\n[2] Checking output...")
        assert "embedding" in result.columns
        assert len(result) == len(dataframe)

        vectors = np.asarray(result["embedding"].tolist(), dtype=np.float32)

        assert vectors.ndim == 2
        assert vectors.shape[0] == len(dataframe)
        assert vectors.shape[1] == 1024
        assert np.isfinite(vectors).all()

        norms = np.linalg.norm(vectors, axis=1)

        print("Rows:", len(result))
        print("Embedding shape:", vectors.shape)
        print("Embedding dimension:", vectors.shape[1])
        print("All values finite:", np.isfinite(vectors).all())
        print("Vector norms:", np.round(norms, 4))

        print("\n[3] Operator report:")
        for key, value in operator.last_report.items():
            print(f"{key}: {value}")

        assert operator.last_report["rows_embedded"] == len(dataframe)
        assert operator.last_report["embedding_dimension"] == 1024

        print("\n[4] Checking original DataFrame...")
        assert "embedding" not in dataframe.columns
        print("Original DataFrame preserved: OK")

        print("\n[5] Checking GPU...")
        import torch

        print("PyTorch:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())

        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
            print(
                "GPU memory allocated:",
                round(torch.cuda.memory_allocated(0) / 1024**3, 2),
                "GB",
            )

        print("\n" + "=" * 65)
        print("TEXT EMBEDDING TEST PASSED")
        print("=" * 65)

    finally:
        operator.cleanup()


if __name__ == "__main__":
    main()