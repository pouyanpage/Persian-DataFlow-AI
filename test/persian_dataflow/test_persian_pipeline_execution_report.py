
import pandas as pd
import pytest

from dataflow.core import OperatorABC
from dataflow.utils.storage import FileStorage

from persian_dataflow import PersianPipeline
from persian_dataflow.core import OPERATOR_REGISTRY


class FailingReportOperator(OperatorABC):
    """Operator that intentionally fails for report testing."""

    def __init__(self):
        super().__init__()

    def run(self, storage, input_key):
        raise RuntimeError("Execution report test failure")


def create_storage(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_dir = tmp_path / "outputs"

    output_dir.mkdir(exist_ok=True)

    pd.DataFrame({
        "text": ["متن آزمایشی فارسی"]
    }).to_json(
        input_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    return FileStorage(
        first_entry_file_name=str(input_path),
        cache_path=str(output_dir),
        file_name_prefix="report_test",
        cache_type="jsonl",
    )


@pytest.mark.cpu
def test_successful_pipeline_execution_report(tmp_path):
    storage = create_storage(tmp_path)

    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "PersianTextNormalizer",
                "args": {"digit_mode": "persian"},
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

    pipeline.compile()
    pipeline.forward()

    report = pipeline.get_execution_report()

    assert len(report) == 2

    for record in report:
        assert record["status"] == "success"
        assert record["started_at"] is not None
        assert record["finished_at"] is not None
        assert record["duration_seconds"] >= 0
        assert record["error"] is None

    assert report[0]["operator"] == (
        "operator_0_PersianTextNormalizer"
    )

    assert report[1]["operator"] == (
        "operator_1_PersianTextCleaner"
    )

    assert report[0]["stage"] < report[1]["stage"]


@pytest.mark.cpu
def test_failed_pipeline_execution_report(
    tmp_path,
    monkeypatch,
):
    storage = create_storage(tmp_path)

    original_get = OPERATOR_REGISTRY.get

    def temporary_get(name):
        if name == "FailingReportOperator":
            return FailingReportOperator

        return original_get(name)

    monkeypatch.setattr(
        OPERATOR_REGISTRY,
        "get",
        temporary_get,
    )

    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "FailingReportOperator",
                "args": {},
                "runtime_args": {
                    "input_key": "text",
                },
            }
        ],
    )

    pipeline.compile()

    with pytest.raises(
        RuntimeError,
        match="Execution report test failure",
    ):
        pipeline.forward()

    report = pipeline.get_execution_report()

    assert len(report) == 1

    record = report[0]

    assert record["status"] == "failed"
    assert record["started_at"] is not None
    assert record["finished_at"] is not None
    assert record["duration_seconds"] >= 0

    assert record["error"] == (
        "RuntimeError: Execution report test failure"
    )


@pytest.mark.cpu
def test_execution_report_returns_independent_copy(tmp_path):
    storage = create_storage(tmp_path)

    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "PersianTextNormalizer",
                "args": {},
                "runtime_args": {
                    "input_key": "text",
                    "output_key": "normalized_text",
                },
            }
        ],
    )

    pipeline.compile()
    pipeline.forward()

    report = pipeline.get_execution_report()

    report.clear()

    assert len(pipeline.get_execution_report()) == 1
