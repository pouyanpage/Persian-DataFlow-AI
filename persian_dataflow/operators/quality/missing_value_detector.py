
import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY


@OPERATOR_REGISTRY.register()
class MissingValueDetector(OperatorABC):
    """
    Detect missing values in dataframe columns.

    Missing values include:
    - None
    - NaN
    - NaT
    - Empty strings
    - Strings containing only whitespace

    Original column values are preserved.
    A boolean column indicates whether each row contains
    at least one missing value.
    """

    def __init__(
        self,
        columns=None,
        flag_column="has_missing_values",
    ):
        super().__init__()

        if columns is not None and (
            not isinstance(columns, (list, tuple))
            or not all(isinstance(col, str) for col in columns)
        ):
            raise TypeError("columns must be a list or tuple of strings.")

        if not isinstance(flag_column, str) or not flag_column.strip():
            raise ValueError("flag_column must be a non-empty string.")

        self.columns = list(columns) if columns is not None else None
        self.flag_column = flag_column
        self.last_report = {}

        self.logger = get_logger()

    @staticmethod
    def is_missing(value):
        if isinstance(value, str):
            return not value.strip()

        if pd.api.types.is_scalar(value):
            return bool(pd.isna(value))

        return False

    def run(self, storage: DataFlowStorage):
        dataframe = storage.read("dataframe")

        if self.columns is None:
            selected_columns = list(dataframe.columns)
        else:
            selected_columns = self.columns

        missing_columns = [
            column
            for column in selected_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise KeyError(
                f"Columns not found in dataframe: {missing_columns}"
            )

        if self.flag_column in dataframe.columns:
            raise ValueError(
                f"Output column '{self.flag_column}' already exists."
            )

        report = {}
        row_missing_flags = pd.Series(
            False,
            index=dataframe.index,
            dtype=bool,
        )

        for column in selected_columns:
            missing_mask = dataframe[column].map(self.is_missing)

            missing_count = int(missing_mask.sum())
            total_count = len(dataframe)

            missing_percentage = (
                (missing_count / total_count) * 100
                if total_count > 0
                else 0.0
            )

            report[column] = {
                "total_count": total_count,
                "missing_count": missing_count,
                "missing_percentage": missing_percentage,
            }

            row_missing_flags |= missing_mask

        result = dataframe.copy()
        result[self.flag_column] = row_missing_flags

        self.last_report = {
            "total_rows": len(dataframe),
            "columns": report,
            "rows_with_missing_values": int(row_missing_flags.sum()),
        }

        storage.write(result)

        self.logger.info(
            f"Missing value detection completed for "
            f"{len(selected_columns)} columns."
        )

        return [self.flag_column]
