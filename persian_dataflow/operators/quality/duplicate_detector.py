import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY


@OPERATOR_REGISTRY.register()
class DuplicateDetector(OperatorABC):
    """
    Detect duplicate rows in a DataFrame.

    Supports:
    - Checking all columns or selected columns.
    - Keeping the first or last occurrence.
    - Marking duplicates without removing them.
    - Removing duplicate rows.
    - Generating a duplicate detection report.
    """

    def __init__(
        self,
        columns=None,
        keep="first",
        flag_column="is_duplicate",
        remove_duplicates=False,
    ):
        self.logger = get_logger()

        if keep not in ("first", "last", False):
            raise ValueError(
                "keep must be 'first', 'last', or False."
            )

        if not isinstance(remove_duplicates, bool):
            raise TypeError("remove_duplicates must be a boolean.")

        if columns is not None:
            if isinstance(columns, str):
                columns = [columns]
            elif not isinstance(columns, (list, tuple)):
                raise TypeError("columns must be a list, tuple, string, or None.")

            if not columns:
                raise ValueError("columns cannot be empty.")

            if not all(isinstance(column, str) for column in columns):
                raise TypeError("All column names must be strings.")

            if len(columns) != len(set(columns)):
                raise ValueError("columns cannot contain duplicates.")

        self.columns = list(columns) if columns is not None else None
        self.keep = keep
        self.flag_column = flag_column
        self.remove_duplicates = remove_duplicates
        self.last_report = {}

        if not isinstance(flag_column, str) or not flag_column.strip():
            raise ValueError("flag_column must be a non-empty string.")

    def run(self, storage: DataFlowStorage, **kwargs):
        dataframe = storage.read("dataframe")

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")

        if len(dataframe.columns) == 0:
          raise ValueError("Input DataFrame must contain at least one column.")

        if self.columns is not None:
            missing_columns = [
                column
                for column in self.columns
                if column not in dataframe.columns
            ]

            if missing_columns:
                raise KeyError(
                    f"Columns not found in input data: {missing_columns}"
                )

            selected_columns = self.columns
        else:
            selected_columns = list(dataframe.columns)

        if self.flag_column in dataframe.columns:
            raise ValueError(
                f"Output column '{self.flag_column}' already exists."
            )

        result = dataframe.copy()

        duplicate_mask = result.duplicated(
            subset=selected_columns,
            keep=self.keep,
        )

        total_rows = len(result)
        duplicate_count = int(duplicate_mask.sum())

        result[self.flag_column] = duplicate_mask

        self.last_report = {
            "total_rows": total_rows,
            "duplicate_rows": duplicate_count,
            "unique_rows": total_rows - duplicate_count,
            "duplicate_percentage": (
                duplicate_count / total_rows * 100
                if total_rows
                else 0.0
            ),
            "checked_columns": selected_columns,
            "keep": self.keep,
            "removed_rows": 0,
        }

        if self.remove_duplicates:
            result = result.loc[~duplicate_mask].copy()
            self.last_report["removed_rows"] = duplicate_count

        storage.write(result)

        self.logger.info(
            "Duplicate detection completed: "
            f"{duplicate_count} duplicate rows found."
        )

        return [self.flag_column]