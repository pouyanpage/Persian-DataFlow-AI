
from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY
from persian_dataflow.deep_learning import CheckpointManager


@OPERATOR_REGISTRY.register()
class NeuralModelPredictor(OperatorABC):
    """
    Load a PyTorch checkpoint and generate classification predictions.

    The model architecture must be provided as a torch.nn.Module instance.
    Model weights, feature columns and original class labels are recovered
    from the saved checkpoint.
    """

    def __init__(
        self,
        model_name: str,
        model: Any,
        checkpoints_dir: str = "checkpoints",
        version_number: int | None = None,
        device: str = "auto",
        prediction_column: str = "prediction",
        probability_column: str | None = None,
        batch_size: int = 256,
    ):
        super().__init__()

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if not callable(getattr(model, "load_state_dict", None)):
            raise TypeError("model must provide load_state_dict().")

        if not callable(getattr(model, "to", None)):
            raise TypeError("model must provide to().")

        if not callable(getattr(model, "eval", None)):
            raise TypeError("model must provide eval().")

        if version_number is not None and (
            isinstance(version_number, bool)
            or not isinstance(version_number, int)
            or version_number < 1
        ):
            raise ValueError(
                "version_number must be a positive integer or None."
            )

        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu' or 'cuda'.")

        if (
            not isinstance(prediction_column, str)
            or not prediction_column.strip()
        ):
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

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer.")

        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        self.model_name = model_name
        self.model = model
        self.checkpoints_dir = checkpoints_dir
        self.version_number = version_number
        self.device_name = device
        self.prediction_column = prediction_column
        self.probability_column = probability_column
        self.batch_size = batch_size

        self.checkpoint_manager = CheckpointManager(
            checkpoints_dir=checkpoints_dir
        )

        self.last_report: dict[str, Any] | None = None

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    @staticmethod
    def _resolve_device(torch, device_name: str):

        if device_name == "auto":
            return torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        return torch.device(device_name)

    # --------------------------------------------------
    # Checkpoint Metadata
    # --------------------------------------------------

    @staticmethod
    def _extract_model_config(checkpoint: dict[str, Any]):
        training_state = checkpoint.get("training_state")

        if not isinstance(training_state, dict):
            raise ValueError(
                "Checkpoint does not contain a valid training_state."
            )

        metadata = checkpoint.get("metadata", {})
        custom_metadata = (
            metadata.get("custom_metadata", {})
            if isinstance(metadata, dict)
            else {}
        )

        feature_columns = training_state.get("feature_columns")

        if feature_columns is None and isinstance(custom_metadata, dict):
            feature_columns = custom_metadata.get("feature_columns")

        classes = training_state.get("classes")

        if (
            not isinstance(feature_columns, list)
            or not feature_columns
            or not all(
                isinstance(column, str) and column.strip()
                for column in feature_columns
            )
        ):
            raise ValueError(
                "Checkpoint does not contain valid feature_columns."
            )

        if len(set(feature_columns)) != len(feature_columns):
            raise ValueError(
                "Checkpoint contains duplicate feature_columns."
            )

        if not isinstance(classes, list) or len(classes) < 2:
            raise ValueError(
                "Checkpoint does not contain valid classification classes."
            )

        if not all(
            isinstance(value, (str, int, float, bool))
            for value in classes
        ):
            raise ValueError(
                "Checkpoint contains unsupported class labels."
            )

        # Probability dictionaries use string representations as keys.
        if len({str(value) for value in classes}) != len(classes):
            raise ValueError(
                "Class labels must have unique string representations "
                "when probability output is enabled."
            )

        return feature_columns, classes

    # --------------------------------------------------
    # Data Validation
    # --------------------------------------------------

    def _prepare_features(
        self,
        dataframe: pd.DataFrame,
        feature_columns: list[str],
    ) -> np.ndarray:

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "NeuralModelPredictor expects a pandas DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                "Cannot generate predictions for an empty DataFrame."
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

        feature_array = features.to_numpy(dtype=np.float32)

        if not np.isfinite(feature_array).all():
            raise ValueError(
                "Feature columns contain infinite or invalid values."
            )

        return feature_array

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------

    def run(
        self,
        storage: DataFlowStorage,
        **kwargs,
    ) -> None:

        import torch

        dataframe = storage.read("dataframe")

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "NeuralModelPredictor expects a pandas DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                "Cannot generate predictions for an empty DataFrame."
            )

        checkpoint = self.checkpoint_manager.load_checkpoint(
            model_name=self.model_name,
            version_number=self.version_number,
            map_location="cpu",
        )

        feature_columns, classes = self._extract_model_config(
            checkpoint
        )

        feature_array = self._prepare_features(
            dataframe,
            feature_columns,
        )

        if not isinstance(checkpoint.get("model_state_dict"), dict):
            raise ValueError(
                "Checkpoint does not contain a valid model_state_dict."
            )

        device = self._resolve_device(
            torch,
            self.device_name,
        )

        try:
            self.model.load_state_dict(
                checkpoint["model_state_dict"],
                strict=True,
            )
        except Exception as exc:
            raise ValueError(
                "Checkpoint weights are incompatible with the supplied "
                "model architecture."
            ) from exc

        self.model.to(device)
        self.model.eval()

        predictions = []
        probability_rows = []

        with torch.no_grad():

            for start in range(0, len(feature_array), self.batch_size):

                batch_array = feature_array[
                    start:start + self.batch_size
                ]

                batch_features = torch.as_tensor(
                    batch_array,
                    dtype=torch.float32,
                    device=device,
                )

                logits = self.model(batch_features)

                if (
                    not isinstance(logits, torch.Tensor)
                    or logits.ndim != 2
                    or logits.shape[0] != len(batch_array)
                    or logits.shape[1] != len(classes)
                ):
                    raise ValueError(
                        "Model output must have shape "
                        "(batch_size, number_of_classes)."
                    )

                if not torch.isfinite(logits).all():
                    raise ValueError(
                        "Model produced non-finite prediction values."
                    )

                predicted_indices = torch.argmax(
                    logits,
                    dim=1,
                )

                predictions.extend(
                    classes[index]
                    for index in predicted_indices.cpu().tolist()
                )

                if self.probability_column is not None:

                    probabilities = torch.softmax(
                        logits,
                        dim=1,
                    )

                    probability_rows.extend(
                        probabilities.cpu().tolist()
                    )

        result = dataframe.copy(deep=True)

        result[self.prediction_column] = predictions

        if self.probability_column is not None:
            result[self.probability_column] = [
                {
                    str(label): float(probability)
                    for label, probability in zip(classes, row)
                }
                for row in probability_rows
            ]

        storage.write(result)

        metadata = checkpoint.get("metadata", {})

        self.last_report = {
            "model_name": self.model_name,
            "version_number": metadata.get("version_number"),
            "rows_predicted": len(result),
            "feature_columns": deepcopy(feature_columns),
            "classes": deepcopy(classes),
            "device": str(device),
            "batch_size": self.batch_size,
            "prediction_column": self.prediction_column,
            "probability_column": self.probability_column,
        }
