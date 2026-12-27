
from __future__ import annotations

from typing import Any

import pandas as pd

from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY
from persian_dataflow.ml.model_manager import ModelManager


@OPERATOR_REGISTRY.register()
class ModelPredictor(OperatorABC):
    """
    Load a saved classification model and generate predictions.

    Feature columns and target configuration are recovered from
    the model metadata created by ModelTrainer.
    """

    def __init__(
        self,
        model_name: str,
        models_dir: str = "models",
        version_number: int | None = None,
        trusted: bool = False,
        prediction_column: str = "prediction",
        probability_column: str | None = None,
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

        if not isinstance(trusted, bool):
            raise TypeError("trusted must be a boolean.")

        if not trusted:
            raise PermissionError(
                "Loading joblib models requires explicit trusted=True."
            )

        if not isinstance(prediction_column, str) or not prediction_column.strip():
            raise ValueError(
                "prediction_column must be a non-empty string."
            )

        if probability_column is not None and (
            not isinstance(probability_column, str)
            or not probability_column.strip()
        ):
            raise ValueError(
                "probability_column must be a non-empty string or None."
            )

        if probability_column == prediction_column:
            raise ValueError(
                "probability_column and prediction_column must be different."
            )

        self.model_name = model_name
        self.models_dir = models_dir
        self.version_number = version_number
        self.trusted = trusted
        self.prediction_column = prediction_column
        self.probability_column = probability_column

        self.model_manager = ModelManager(models_dir)
        self.last_report: dict[str, Any] | None = None

    def run(
        self,
        storage: DataFlowStorage,
        **kwargs,
    ) -> None:
        dataframe = storage.read("dataframe")

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "ModelPredictor expects a pandas DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                "Cannot generate predictions for an empty DataFrame."
            )

        if self.prediction_column in dataframe.columns:
            raise ValueError(
                f"Prediction column '{self.prediction_column}' already exists."
            )

        if (
            self.probability_column is not None
            and self.probability_column in dataframe.columns
        ):
            raise ValueError(
                f"Probability column '{self.probability_column}' already exists."
            )

        metadata = self.model_manager.get_metadata(
            self.model_name,
            self.version_number,
        )

        model_metadata = metadata.get("metadata", {})
        feature_columns = model_metadata.get("feature_columns")

        if (
            not isinstance(feature_columns, list)
            or not feature_columns
            or not all(
                isinstance(column, str) and column.strip()
                for column in feature_columns
            )
        ):
            raise ValueError(
                "Saved model metadata does not contain valid feature_columns."
            )

        missing_columns = [
            column
            for column in feature_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing feature columns: {missing_columns}"
            )

        features = dataframe[feature_columns]

        if features.isna().any().any():
            raise ValueError(
                "Feature columns contain missing values."
            )

        non_numeric = [
            column
            for column in feature_columns
            if not pd.api.types.is_numeric_dtype(features[column])
        ]

        if non_numeric:
            raise TypeError(
                f"All feature columns must be numeric. Invalid: {non_numeric}"
            )

        model = self.model_manager.load_model(
            self.model_name,
            version_number=self.version_number,
            trusted=self.trusted,
        )

        predictions = model.predict(features)

        result = dataframe.copy()
        result[self.prediction_column] = predictions

        if self.probability_column is not None:
            if not hasattr(model, "predict_proba"):
                raise TypeError(
                    "The loaded model does not support predict_proba()."
                )

            probabilities = model.predict_proba(features)

            result[self.probability_column] = [
                {
                    str(label): float(probability)
                    for label, probability in zip(
                        model.classes_,
                        row,
                    )
                }
                for row in probabilities
            ]

        storage.write(result)

        self.last_report = {
            "model_name": self.model_name,
            "version_number": metadata["version_number"],
            "rows_predicted": len(result),
            "feature_columns": feature_columns.copy(),
            "prediction_column": self.prediction_column,
            "probability_column": self.probability_column,
        }
