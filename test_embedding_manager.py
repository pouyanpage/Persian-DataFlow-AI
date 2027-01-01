
import numpy as np
import torch

from persian_dataflow.embeddings.embedding_config import EmbeddingConfig
from persian_dataflow.embeddings.embedding_manager import EmbeddingManager


def main():
    print("=" * 60)
    print("PERSIAN DATAFLOW - EMBEDDING MANAGER TEST")
    print("=" * 60)

    config = EmbeddingConfig(
        model_name_or_path="models/yalda-embedding",
        device="auto",
        batch_size=4,
        normalize_embeddings=True,
    )

    manager = EmbeddingManager(config)

    texts = [
        "تهران پایتخت ایران است.",
        "پایتون یک زبان برنامه نویسی محبوب است.",
        "قلب خون را در بدن پمپاژ می کند.",
    ]

    try:
        print("\nLoading model...")
        manager.load_model()

        print("Loaded:", manager.is_loaded)
        print("Device:", manager.device)
        print("Dimension:", manager.dimension)

        print("\nGenerating embeddings...")
        vectors = manager.encode(texts)

        print("Shape:", vectors.shape)
        print("Data type:", vectors.dtype)
        print("All finite:", bool(np.isfinite(vectors).all()))

        norms = np.linalg.norm(vectors, axis=1)
        print("Vector norms:", np.round(norms, 4))

        assert manager.is_loaded
        assert vectors.shape == (3, 1024)
        assert np.isfinite(vectors).all()
        assert np.allclose(norms, 1.0, atol=2e-3)

        print("\nTesting encode_one...")
        single_vector = manager.encode_one(texts[0])
        print("Single vector shape:", single_vector.shape)

        assert single_vector.shape == (1024,)

        print("\nGPU memory allocated:",
              round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")

        print("\nAll tests passed!")

    finally:
        manager.cleanup()
        print("Model cleaned up:", not manager.is_loaded)


if __name__ == "__main__":
    main()
