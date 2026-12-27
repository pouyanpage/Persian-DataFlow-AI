
import re
import numbers
from collections import defaultdict

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY


@OPERATOR_REGISTRY.register()
class DataValidator(OperatorABC):
    """
    Validate dataframe rows using configurable column rules.

    Supported rules:
    - required
    - dtype: int, float, str, bool, datetime, numeric
    - allowed_values
    - min / max
    - min_length / max_length
    - regex
    """

    SUPPORTED_RULES = {
        "required",
        "dtype",
        "allowed_values",
        "min",
        "max",
        "min_length",
        "max_length",
        "regex",
    }

    SUPPORTED_DTYPES = {
        "int",
        "float",
        "str",
        "bool",
        "datetime",
        "numeric",
    }

    def __init__(
        self,
        rules,
        valid_column="is_valid",
        errors_column="validation_errors",
        error_count_column="validation_error_count",
    ):
        super().__init__()

        if not isinstance(rules, dict) or not rules:
            raise TypeError("rules must be a non-empty dictionary.")

        self.rules = rules
        self.valid_column = valid_column
        self.errors_column = errors_column
        self.error_count_column = error_count_column

        output_columns = [
            valid_column,
            errors_column,
            error_count_column,
        ]

        if not all(
            isinstance(column, str) and column.strip()
            for column in output_columns
        ):
            raise ValueError("Output column names must be non-empty strings.")

        if len(set(output_columns)) != len(output_columns):
            raise ValueError("Output column names must be unique.")

        self._validate_rules()
        self.last_report = {}
        self.logger = get_logger()

    def _validate_rules(self):
        for column, column_rules in self.rules.items():
            if not isinstance(column, str) or not column.strip():
                raise ValueError("Rule column names must be non-empty strings.")

            if not isinstance(column_rules, dict):
                raise TypeError(
                    f"Rules for column '{column}' must be a dictionary."
                )

            unknown_rules = set(column_rules) - self.SUPPORTED_RULES

            if unknown_rules:
                raise ValueError(
                    f"Unsupported rules for '{column}': "
                    f"{sorted(unknown_rules)}"
                )

            dtype = column_rules.get("dtype")

            if dtype is not None and dtype not in self.SUPPORTED_DTYPES:
                raise ValueError(
                    f"Unsupported dtype '{dtype}' for column '{column}'."
                )

            for rule in ("min_length", "max_length"):
                value = column_rules.get(rule)

                if value is not None and (
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value < 0
                ):
                    raise ValueError(
                        f"{rule} for '{column}' must be a non-negative integer."
                    )

            if (
                "min_length" in column_rules
                and "max_length" in column_rules
                and column_rules["min_length"] > column_rules["max_length"]
            ):
                raise ValueError(
                    f"min_length cannot exceed max_length for '{column}'."
                )

            if "regex" in column_rules:
                if not isinstance(column_rules["regex"], str):
                    raise TypeError(
                        f"regex for '{column}' must be a string."
                    )

                try:
                    re.compile(column_rules["regex"])
                except re.error as exc:
                    raise ValueError(
                        f"Invalid regex for '{column}': {exc}"
                    ) from exc

            if "allowed_values" in column_rules:
                allowed = column_rules["allowed_values"]

                if not isinstance(allowed, (list, tuple, set, frozenset)):
                    raise TypeError(
                        f"allowed_values for '{column}' must be a collection."
                    )

                if not allowed:
                    raise ValueError(
                        f"allowed_values for '{column}' cannot be empty."
                    )

            if "min" in column_rules and "max" in column_rules:
                try:
                    if column_rules["min"] > column_rules["max"]:
                        raise ValueError(
                            f"min cannot exceed max for '{column}'."
                        )
                except TypeError as exc:
                    raise ValueError(
                        f"min and max for '{column}' must be comparable."
                    ) from exc

    @staticmethod
    def _is_missing(value):
        if isinstance(value, str):
            return not value.strip()

        if pd.api.types.is_scalar(value):
            return bool(pd.isna(value))

        return False

    @staticmethod
    def _matches_dtype(value, expected_dtype):
        if expected_dtype == "str":
            return isinstance(value, str)

        if expected_dtype == "bool":
            return isinstance(value, bool)

        if expected_dtype == "int":
            return (
                isinstance(value, numbers.Real)
                and not isinstance(value, bool)
                and float(value).is_integer()
            )

        if expected_dtype == "float":
            return (
                isinstance(value, numbers.Real)
                and not isinstance(value, bool)
                and isinstance(value, float)
            )

        if expected_dtype == "numeric":
            return (
                isinstance(value, numbers.Real)
                and not isinstance(value, bool)
            )

        if expected_dtype == "datetime":
            return isinstance(value, (pd.Timestamp,))

        return False

    def _validate_value(self, value, column_rules):
        errors = []

        if self._is_missing(value):
            if column_rules.get("required", False):
                errors.append("required")
            return errors

        if "dtype" in column_rules:
            if not self._matches_dtype(value, column_rules["dtype"]):
                errors.append("dtype")

        if "allowed_values" in column_rules:
            if value not in column_rules["allowed_values"]:
                errors.append("allowed_values")

        if "min" in column_rules:
            try:
                if value < column_rules["min"]:
                    errors.append("min")
            except TypeError:
                errors.append("min_type")

        if "max" in column_rules:
            try:
                if value > column_rules["max"]:
                    errors.append("max")
            except TypeError:
                errors.append("max_type")

        if "min_length" in column_rules:
            try:
                if len(value) < column_rules["min_length"]:
                    errors.append("min_length")
            except TypeError:
                errors.append("min_length_type")

        if "max_length" in column_rules:
            try:
                if len(value) > column_rules["max_length"]:
                    errors.append("max_length")
            except TypeError:
                errors.append("max_length_type")

        if "regex" in column_rules:
            if not isinstance(value, str) or not re.fullmatch(
                column_rules["regex"], value
            ):
                errors.append("regex")

        return errors

    def run(self, storage: DataFlowStorage):
        dataframe = storage.read("dataframe")

        missing_columns = [
            column
            for column in self.rules
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise KeyError(
                f"Columns not found in dataframe: {missing_columns}"
            )

        output_columns = [
            self.valid_column,
            self.errors_column,
            self.error_count_column,
        ]

        conflicts = [
            column
            for column in output_columns
            if column in dataframe.columns
        ]

        if conflicts:
            raise ValueError(
                f"Output columns already exist: {conflicts}"
            )

        result = dataframe.copy()

        row_errors = []
        error_statistics = defaultdict(int)

        for _, row in dataframe.iterrows():
            errors = []

            for column, column_rules in self.rules.items():
                value_errors = self._validate_value(
                    row[column],
                    column_rules,
                )

                for error in value_errors:
                    errors.append(f"{column}:{error}")
                    error_statistics[f"{column}:{error}"] += 1

            row_errors.append(errors)

        result[self.errors_column] = row_errors
        result[self.error_count_column] = [
            len(errors) for errors in row_errors
        ]
        result[self.valid_column] = [
            len(errors) == 0 for errors in row_errors
        ]

        invalid_count = sum(
            not valid for valid in result[self.valid_column]
        )

        self.last_report = {
            "total_rows": len(dataframe),
            "valid_rows": len(dataframe) - invalid_count,
            "invalid_rows": invalid_count,
            "valid_percentage": (
                (len(dataframe) - invalid_count) / len(dataframe) * 100
                if len(dataframe) > 0
                else 0.0
            ),
            "errors_by_rule": dict(error_statistics),
        }

        storage.write(result)

        self.logger.info(
            f"Data validation completed: "
            f"{self.last_report['valid_rows']} valid, "
            f"{self.last_report['invalid_rows']} invalid rows."
        )

        return output_columns
