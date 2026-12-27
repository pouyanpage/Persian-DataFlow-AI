
from pathlib import Path

from dataflow.pipeline import PipelineABC
from dataflow.utils.storage import FileStorage
from dataflow.operators.general_text import PersianTextNormalizer


class PersianNormalizationPipeline(PipelineABC):

    def __init__(self, storage):
        super().__init__()

        self.storage = storage
        self.normalize = PersianTextNormalizer()

    def forward(self):
        self.normalize.run(
            self.storage.step(),
            input_key="text",
            output_key="normalized_text",
        )


def main():
    input_path = Path("data/persian_input.jsonl")
    output_dir = Path("outputs")

    output_dir.mkdir(parents=True, exist_ok=True)

    storage = FileStorage(
        first_entry_file_name=str(input_path),
        cache_path=str(output_dir),
        file_name_prefix="persian_normalized",
        cache_type="jsonl",
    )

    pipeline = PersianNormalizationPipeline(storage)

    print("\nCompiling pipeline...")
    pipeline.compile()

    print("\nRunning pipeline...")
    pipeline.forward()

    output_path = output_dir / "persian_normalized_step1.jsonl"

    print("\nPipeline completed.")
    print(f"Output file: {output_path.resolve()}")

    if output_path.exists():
        print("\nNormalized data:\n")
        print(output_path.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(
            f"Expected output file was not created: {output_path}"
        )


if __name__ == "__main__":
    main()
