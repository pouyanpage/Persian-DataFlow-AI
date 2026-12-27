
import math

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY


@OPERATOR_REGISTRY.register()
class AnomalyDetector(OperatorABC):
    """
    Detect numerical outliers using the IQR method.
    """

    def __init__(
        self,
        columns=None,
        factor=1.5,
        flag_column="has_anomaly",
    ):
        self.logger = get_logger()

        if isinstance(factor, bool) or not isinstance(
            factor, (int, float)
        ):
            raise TypeError("factor must be a positive number.")

        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("factor must be a finite positive number.")

        if columns is not None:
            if isinstance(columns, str):
                columns = [columns]
            elif not isinstance(columns, (list, tuple)):
                raise TypeError(
                    "columns must be a list, tuple, string, or None."
                )

            if not columns:
                raise ValueError("columns cannot be empty.")

            if not all(isinstance(column, str) for column in columns):
                raise TypeError("All column names must be strings.")

            if len(columns) != len(set(columns)):
                raise ValueError("columns cannot contain duplicates.")

        if not isinstance(flag_column, str) or not flag_column.strip():
            raise ValueError("flag_column must be a non-empty string.")

        self.columns = list(columns) if columns is not None else None
        self.factor = float(factor)
        self.flag_column = flag_column
        self.last_report = {}

    def run(self, storage: DataFlowStorage, **kwargs):
        dataframe = storage.read("dataframe")

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")

        if len(dataframe.columns) == 0:
            raise ValueError(
                "Input DataFrame must contain at least one column."
            )

        if self.columns is not None:
            selected_columns = self.columns
        else:
            selected_columns = [
                column
                for column in dataframe.columns
                if (
                    pd.api.types.is_numeric_dtype(dataframe[column])
                    and not pd.api.types.is_bool_dtype(dataframe[column])
                )
                or dataframe[column].isna().all()
            ]

        if not selected_columns:
            raise ValueError(
                "No numerical columns available for anomaly detection."
            )

        missing_columns = [
            column
            for column in selected_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise KeyError(
                f"Columns not found in input data: {missing_columns}"
            )

        non_numeric_columns = [
            column
            for column in selected_columns
            if (
                not pd.api.types.is_numeric_dtype(dataframe[column])
                or pd.api.types.is_bool_dtype(dataframe[column])
            )
            and not dataframe[column].isna().all()
        ]

        if non_numeric_columns:
            raise TypeError(
                f"Selected columns must be numerical: {non_numeric_columns}"
            )

        if self.flag_column in dataframe.columns:
            raise ValueError(
                f"Output column '{self.flag_column}' already exists."
            )

        result = dataframe.copy()
        anomaly_mask = pd.Series(
            False,
            index=result.index,
            dtype=bool,
        )

        column_reports = {}

        for column in selected_columns:
            values = result[column].dropna()

            if values.empty:
                column_reports[column] = {
                    "total_count": len(result),
                    "valid_count": 0,
                    "anomaly_count": 0,
                    "anomaly_percentage": 0.0,
                    "lower_bound": None,
                    "upper_bound": None,
                }
                continue

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1

            lower_bound = q1 - self.factor * iqr
            upper_bound = q3 + self.factor * iqr

            column_anomalies = (
                (result[column] < lower_bound)
                | (result[column] > upper_bound)
            ).fillna(False)

            anomaly_mask |= column_anomalies

            anomaly_count = int(column_anomalies.sum())

            column_reports[column] = {
                "total_count": len(result),
                "valid_count": len(values),
                "anomaly_count": anomaly_count,
                "anomaly_percentage": (
                    anomaly_count / len(values) * 100
                ),
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound),
            }

        result[self.flag_column] = anomaly_mask

        total_rows = len(result)
        anomaly_rows = int(anomaly_mask.sum())

        self.last_report = {
            "total_rows": total_rows,
            "anomaly_rows": anomaly_rows,
            "normal_rows": total_rows - anomaly_rows,
            "anomaly_percentage": (
                anomaly_rows / total_rows * 100
                if total_rows
                else 0.0
            ),
            "checked_columns": selected_columns,
            "factor": self.factor,
            "columns": column_reports,
        }

        storage.write(result)

        self.logger.info(
            f"Anomaly detection completed: "
            f"{anomaly_rows} anomalous rows found."
        )

        return [self.flag_column]
