
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY
from persian_dataflow.ml.model_manager import ModelManager


@OPERATOR_REGISTRY.register()
class ModelEvaluator(OperatorABC):
    """
    Evaluate a saved classification model on test rows only.

    The target column is recovered from the saved model metadata.
    Evaluation metrics are optionally persisted as a JSON report.
    """

    def __init__(
        self,
        model_name: str,
        models_dir: str = "models",
        version_number: int | None = None,
        split_column: str = "ml_split",
        prediction_column: str = "prediction",
        report_path: str | None = None,
        average: str = "weighted",
    ):
        super().__init__()

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if version_number is not None and (
            isinstance(version_number, bool)
            or not isinstance(version_number, int)
            or version_number < 1
        ):
            raise ValueError(
                "version_number must be a positive integer or None."
            )

        for name, value in (
            ("split_column", split_column),
            ("prediction_column", prediction_column),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")

        if split_column == prediction_column:
            raise ValueError(
                "split_column and prediction_column must be different."
            )

        if average not in ("weighted", "macro", "micro"):
            raise ValueError(
                "average must be 'weighted', 'macro', or 'micro'."
            )

        if report_path is not None and (
            not isinstance(report_path, str) or not report_path.strip()
        ):
            raise ValueError(
                "report_path must be a non-empty string or None."
            )

        self.model_name = model_name
        self.models_dir = models_dir
        self.version_number = version_number
        self.split_column = split_column
        self.prediction_column = prediction_column
        self.report_path = report_path
        self.average = average

        self.model_manager = ModelManager(models_dir)
        self.last_report: dict[str, Any] | None = None

    def _save_report(self, report: dict[str, Any]) -> None:
        """Write the JSON report using an atomic file replacement."""
        if self.report_path is None:
            return

        path = Path(self.report_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".tmp",
                prefix=f".{path.name}.",
                dir=path.parent,
                delete=False,
            ) as file:
                temp_path = Path(file.name)

                json.dump(
                    report,
                    file,
                    ensure_ascii=False,
                    indent=4,
                )

                file.flush()
                os.fsync(file.fileno())

            os.replace(temp_path, path)

        except Exception:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise

    def run(
        self,
        storage: DataFlowStorage,
        **kwargs,
    ) -> None:
        dataframe = storage.read("dataframe")

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "ModelEvaluator expects a pandas DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                "Cannot evaluate an empty DataFrame."
            )

        required_columns = [
            self.split_column,
            self.prediction_column,
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        metadata = self.model_manager.get_metadata(
            self.model_name,
            self.version_number,
        )

        model_metadata = metadata.get("metadata", {})
        target_column = model_metadata.get("target_column")

        if (
            not isinstance(target_column, str)
            or not target_column.strip()
        ):
            raise ValueError(
                "Saved model metadata does not contain a valid target_column."
            )

        if target_column not in dataframe.columns:
            raise ValueError(
                f"Target column '{target_column}' is missing."
            )

        test_data = dataframe[
            dataframe[self.split_column] == "test"
        ]

        if test_data.empty:
            raise ValueError(
                "No test rows found for evaluation."
            )

        y_true = test_data[target_column]
        y_pred = test_data[self.prediction_column]

        if y_true.isna().any():
            raise ValueError(
                "Test target column contains missing values."
            )

        if y_pred.isna().any():
            raise ValueError(
                "Test prediction column contains missing values."
            )

        labels = list(
            pd.unique(
                pd.concat(
                    [y_true, y_pred],
                    ignore_index=True,
                )
            )
        )

        accuracy = accuracy_score(y_true, y_pred)

        precision = precision_score(
            y_true,
            y_pred,
            labels=labels,
            average=self.average,
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            y_pred,
            labels=labels,
            average=self.average,
            zero_division=0,
        )

        f1 = f1_score(
            y_true,
            y_pred,
            labels=labels,
            average=self.average,
            zero_division=0,
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        )

        report = {
            "model_name": self.model_name,
            "version_number": metadata["version_number"],
            "algorithm": model_metadata.get("algorithm"),
            "evaluation_rows": len(test_data),
            "target_column": target_column,
            "prediction_column": self.prediction_column,
            "split_column": self.split_column,
            "average": self.average,
            "metrics": {
                "accuracy": float(accuracy),
                "precision": float(precision),
                "recall": float(recall),
                "f1_score": float(f1),
            },
            "confusion_matrix": {
                "labels": [str(label) for label in labels],
                "matrix": matrix.tolist(),
            },
        }

        self._save_report(report)

        # Preserve the DataFrame for the next Pipeline operator.
        storage.write(dataframe.copy())

        self.last_report = report
