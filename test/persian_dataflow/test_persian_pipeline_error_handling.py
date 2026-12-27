
import pandas as pd
import pytest

from dataflow.core import OperatorABC
from dataflow.utils.storage import FileStorage

from persian_dataflow import PersianPipeline
from persian_dataflow.core import OPERATOR_REGISTRY


class FailingOperator(OperatorABC):
    """Operator that intentionally raises an exception."""

    def __init__(self):
        super().__init__()

    def run(self, storage, input_key):
        raise RuntimeError("Intentional operator failure")


@pytest.mark.cpu
def test_pipeline_logs_operator_failure_and_restores_run(
    tmp_path,
    monkeypatch,
):
    # ---------------------------------------------
    # 1. Create input dataset
    # ---------------------------------------------

    input_path = tmp_path / "input.jsonl"
    output_dir = tmp_path / "outputs"

    output_dir.mkdir()

    pd.DataFrame({
        "text": ["متن آزمایشی"]
    }).to_json(
        input_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    storage = FileStorage(
        first_entry_file_name=str(input_path),
        cache_path=str(output_dir),
        file_name_prefix="error_test",
        cache_type="jsonl",
    )

    # ---------------------------------------------
    # 2. Temporarily register failing operator
    # ---------------------------------------------

    original_get = OPERATOR_REGISTRY.get

    def temporary_get(name):
        if name == "FailingOperator":
            return FailingOperator

        return original_get(name)

    monkeypatch.setattr(
        OPERATOR_REGISTRY,
        "get",
        temporary_get,
    )

    # ---------------------------------------------
    # 3. Create pipeline
    # ---------------------------------------------

    pipeline = PersianPipeline(
        storage=storage,
        operators=[
            {
                "name": "FailingOperator",
                "args": {},
                "runtime_args": {
                    "input_key": "text",
                },
            }
        ],
    )

    # ---------------------------------------------
    # 4. Capture operator error logging
    # ---------------------------------------------

    logged_errors = []

    original_exception_logger = pipeline.logger.exception

    def capture_exception(message, *args, **kwargs):
        logged_errors.append(message)
        original_exception_logger(
            message,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        pipeline.logger,
        "exception",
        capture_exception,
    )

    # ---------------------------------------------
    # 5. Compile pipeline
    # ---------------------------------------------

    pipeline.compile()

    operator_node = next(
    node
    for node in pipeline.op_nodes_list
    if node.op_obj is not None
    )

    operator = operator_node.op_obj

    original_run = operator.run
    original_run_function = original_run.__func__

    # ---------------------------------------------
    # 6. Verify exception and restoration
    # ---------------------------------------------

    with pytest.raises(
        RuntimeError,
        match="Intentional operator failure",
    ):
        pipeline.forward()

    # Original run method must be restored.
    restored_run = operator.run

    assert restored_run.__self__ is operator
    assert restored_run.__func__ is original_run_function

    # Exception must have been logged.
    assert len(logged_errors) == 1

    assert "FailingOperator" in logged_errors[0]
    assert "failed at stage" in logged_errors[0]
