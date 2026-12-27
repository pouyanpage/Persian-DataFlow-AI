from pathlib import Path

from dataflow.utils.storage import FileStorage
from persian_dataflow import PersianPipeline


def main():
    input_path = Path("data/persian_input.jsonl")
    output_dir = Path("outputs")

    output_dir.mkdir(parents=True, exist_ok=True)

    storage = FileStorage(
        first_entry_file_name=str(input_path),
        cache_path=str(output_dir),
        file_name_prefix="persian_multi_stage",
        cache_type="jsonl",
    )

    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "PersianTextNormalizer",
                "args": {
                    "digit_mode": "persian",
                },
                "runtime_args": {
                    "input_key": "text",
                    "output_key": "normalized_text",
                },
            },
            {
                "name": "PersianTextCleaner",
                "args": {},
                "runtime_args": {
                    "input_key": "normalized_text",
                    "output_key": "cleaned_text",
                },
            },
        ],
    )

    print("\n--- Compiling Pipeline ---")
    pipeline.compile()

    print("\n--- Running Pipeline ---")
    pipeline.forward()

    output_path = output_dir / "persian_multi_stage_step2.jsonl"

    if not output_path.exists():
        raise FileNotFoundError(output_path)

    print("\n--- Pipeline Output ---")
    print(output_path.read_text(encoding="utf-8"))

    print("\nTwo-stage Pipeline completed successfully!")


if __name__ == "__main__":
    main()