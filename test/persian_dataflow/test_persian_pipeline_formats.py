
import pandas as pd
import pytest

from dataflow.utils.storage import FileStorage
from persian_dataflow import PersianPipeline


def create_input_file(path, file_format):
    dataframe = pd.DataFrame({
        "text": [
            "\u064a \u0643 123",
            "\u0645\u062a\u0646 \u0641\u0627\u0631\u0633\u06cc",
        ]
    })

    if file_format == "csv":
        dataframe.to_csv(path, index=False, encoding="utf-8")

    elif file_format == "json":
        dataframe.to_json(
            path,
            orient="records",
            force_ascii=False,
            indent=2,
        )

    elif file_format == "jsonl":
        dataframe.to_json(
            path,
            orient="records",
            lines=True,
            force_ascii=False,
        )


def read_output_file(path, file_format):
    if file_format == "csv":
        return pd.read_csv(path, encoding="utf-8")

    if file_format == "json":
        return pd.read_json(path)

    if file_format == "jsonl":
        return pd.read_json(path, lines=True)

    raise ValueError(f"Unsupported format: {file_format}")


@pytest.mark.cpu
@pytest.mark.parametrize(
    "file_format",
    ["csv", "json", "jsonl"],
)
def test_persian_pipeline_input_formats(tmp_path, file_format):

    input_path = tmp_path / f"input.{file_format}"
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()

    create_input_file(input_path, file_format)

    storage = FileStorage(
        first_entry_file_name=str(input_path),
        cache_path=str(output_dir),
        file_name_prefix="format_test",
        cache_type=file_format,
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
            }
        ],
    )

    pipeline.compile()
    pipeline.forward()

    output_path = (
        output_dir / f"format_test_step1.{file_format}"
    )

    assert output_path.exists()

    result = read_output_file(output_path, file_format)

    assert len(result) == 2

    assert result["normalized_text"].iloc[0] == (
        "\u06cc \u06a9 \u06f1\u06f2\u06f3"
    )

    assert result["normalized_text"].iloc[1] == (
        "\u0645\u062a\u0646 \u0641\u0627\u0631\u0633\u06cc"
    )
