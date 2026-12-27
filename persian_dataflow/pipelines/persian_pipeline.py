
from typing import Any
from datetime import datetime
import time
from types import MethodType

from dataflow.pipeline import PipelineABC
from dataflow.core import OperatorABC

from persian_dataflow.core import OPERATOR_REGISTRY


class PersianPipeline(PipelineABC):
    """
    Pipeline for Persian DataFlow operators.

    Features:
    - Independent Persian operator registry
    - Operator configuration validation
    - Multi-stage pipeline execution
    - Execution logging
    - Execution time measurement
    - Exception logging with traceback
    - Execution report
    - Native DataFlow compilation and storage lifecycle
    """

    def __init__(
        self,
        storage: Any,
        operators: list[dict[str, Any]],
    ):
        super().__init__()

        self.storage = storage
        self.operator_configs = operators

        # Stores the latest pipeline execution report.
        self.execution_report: list[dict[str, Any]] = []

        self._validate_operator_configs()
        self._initialize_operators()

    # --------------------------------------------------
    # Configuration Validation
    # --------------------------------------------------

    def _validate_operator_configs(self) -> None:
        """Validate all operator configurations before initialization."""

        if not isinstance(self.operator_configs, list):
            raise TypeError(
                "operators must be a list of dictionaries."
            )

        for index, config in enumerate(self.operator_configs):

            if not isinstance(config, dict):
                raise TypeError(
                    f"Operator config at index {index} "
                    "must be a dictionary."
                )

            operator_name = config.get("name")

            if (
                not isinstance(operator_name, str)
                or not operator_name.strip()
            ):
                raise ValueError(
                    f"Operator config at index {index} "
                    "must have a non-empty string 'name'."
                )

            operator_args = config.get("args", {})
            runtime_args = config.get("runtime_args", {})

            if not isinstance(operator_args, dict):
                raise TypeError(
                    f"'args' for operator '{operator_name}' "
                    "must be a dictionary."
                )

            if not isinstance(runtime_args, dict):
                raise TypeError(
                    f"'runtime_args' for operator '{operator_name}' "
                    "must be a dictionary."
                )

            try:
                operator_class = OPERATOR_REGISTRY.get(operator_name)

            except KeyError:
                raise ValueError(
                    f"Unknown Persian operator: '{operator_name}'."
                ) from None

            if not isinstance(operator_class, type):
                raise TypeError(
                    f"Registered operator '{operator_name}' "
                    "must be a class."
                )

            if not issubclass(operator_class, OperatorABC):
                raise TypeError(
                    f"Operator '{operator_name}' "
                    "must inherit from OperatorABC."
                )

    # --------------------------------------------------
    # Operator Initialization
    # --------------------------------------------------

    def _initialize_operators(self) -> None:
        """Create and attach validated operators to the pipeline."""

        for index, config in enumerate(self.operator_configs):

            operator_name = config["name"]
            operator_args = config.get("args", {})

            operator_class = OPERATOR_REGISTRY.get(operator_name)

            try:
                operator = operator_class(**operator_args)

            except TypeError as exc:
                raise TypeError(
                    f"Failed to initialize operator "
                    f"'{operator_name}': {exc}"
                ) from exc

            attribute_name = f"operator_{index}_{operator_name}"

            if hasattr(self, attribute_name):
                raise ValueError(
                    f"Duplicate pipeline attribute: {attribute_name}"
                )

            setattr(self, attribute_name, operator)

    # --------------------------------------------------
    # Pipeline Definition
    # --------------------------------------------------

    def forward(self):
        """
        Define pipeline execution sequence.

        DataFlow AutoOP records operator runtimes during
        compilation. Actual execution happens later.
        """

        for index, config in enumerate(self.operator_configs):

            operator_name = config["name"]
            runtime_args = config.get("runtime_args", {})

            attribute_name = f"operator_{index}_{operator_name}"
            operator = getattr(self, attribute_name)

            operator.run(
                storage=self.storage.step(),
                **runtime_args,
            )

    # --------------------------------------------------
    # Execution Report
    # --------------------------------------------------

    def get_execution_report(self) -> list[dict[str, Any]]:
        """
        Return a copy of the latest execution report.
        """

        return [
            record.copy()
            for record in self.execution_report
        ]

    # --------------------------------------------------
    # Monitored Operator Execution
    # --------------------------------------------------

    def _compiled_forward(self, resume_step: int = 0):
        """
        Monitor operator execution and collect execution reports.

        DataFlow remains responsible for the native pipeline
        lifecycle, including storage and LLM management.
        """

        monitored_methods = []

        # Start a fresh report for each pipeline execution.
        self.execution_report = []

        try:
            for index, op_node in enumerate(self.op_nodes_list):

                operator = op_node.op_obj

                if operator is None:
                    continue

                original_run = operator.run
                operator_name = op_node.op_name
                stage_number = index

                def monitored_run(
                    operator_instance,
                    *args,
                    __original_run=original_run,
                    __operator_name=operator_name,
                    __stage_number=stage_number,
                    **kwargs,
                ):
                    started_at = datetime.now().astimezone()
                    start_time = time.perf_counter()

                    record = {
                        "stage": __stage_number,
                        "operator": __operator_name,
                        "status": "running",
                        "started_at": started_at.isoformat(
                            timespec="milliseconds"
                        ),
                        "finished_at": None,
                        "duration_seconds": None,
                        "error": None,
                    }

                    self.execution_report.append(record)

                    self.logger.info(
                        f"Starting operator '{__operator_name}' "
                        f"(stage {__stage_number})"
                    )

                    try:
                        result = __original_run(*args, **kwargs)

                    except Exception as exc:
                        elapsed = time.perf_counter() - start_time

                        record["status"] = "failed"
                        record["finished_at"] = (
                            datetime.now()
                            .astimezone()
                            .isoformat(timespec="milliseconds")
                        )
                        record["duration_seconds"] = round(
                            elapsed, 6
                        )
                        record["error"] = (
                            f"{type(exc).__name__}: {exc}"
                        )

                        self.logger.exception(
                            f"Operator '{__operator_name}' "
                            f"failed at stage {__stage_number} "
                            f"after {elapsed:.3f} seconds."
                        )

                        raise

                    elapsed = time.perf_counter() - start_time

                    record["status"] = "success"
                    record["finished_at"] = (
                        datetime.now()
                        .astimezone()
                        .isoformat(timespec="milliseconds")
                    )
                    record["duration_seconds"] = round(
                        elapsed, 6
                    )

                    self.logger.info(
                        f"Operator '{__operator_name}' "
                        f"completed successfully in "
                        f"{elapsed:.3f} seconds."
                    )

                    return result

                operator.run = MethodType(
                    monitored_run,
                    operator,
                )

                monitored_methods.append(
                    (operator, original_run)
                )

            return super()._compiled_forward(
                resume_step=resume_step
            )

        finally:
            # Always restore original operator methods.
            for operator, original_run in monitored_methods:
                operator.run = original_run
