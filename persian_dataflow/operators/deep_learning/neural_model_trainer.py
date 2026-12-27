

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from dataflow.core import OperatorABC

from persian_dataflow.core import OPERATOR_REGISTRY
from persian_dataflow.deep_learning import CheckpointManager


@OPERATOR_REGISTRY.register()
class NeuralModelTrainer(OperatorABC):
    """
    Train a custom PyTorch neural network for tabular classification.

    The model architecture must be provided as a torch.nn.Module instance.

    Expected model output:
        A tensor with shape (batch_size, number_of_classes).

    Target labels are encoded internally as integers.
    The original class labels are stored in the checkpoint.
    """

    def __init__(
        self,
        model_name: str,
        model: Any,
        feature_columns: list[str],
        target_column: str,
        checkpoints_dir: str = "checkpoints",
        test_size: float = 0.2,
        random_state: int = 42,
        epochs: int = 10,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        device: str = "auto",
        stratify: bool = True,
    ):
        super().__init__()

        self.model_name = model_name
        self.model = model
        self.feature_columns = list(feature_columns)
        self.target_column = target_column
        self.checkpoints_dir = checkpoints_dir
        self.test_size = test_size
        self.random_state = random_state
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device_name = device
        self.stratify = stratify

        self.checkpoint_manager = CheckpointManager(
            checkpoints_dir=checkpoints_dir
        )

        self.last_report: dict[str, Any] | None = None

        self._validate_config()

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    def _validate_config(self) -> None:

        if not isinstance(self.model_name, str) or not self.model_name:
            raise ValueError("model_name must be a non-empty string.")

        if not callable(getattr(self.model, "state_dict", None)):
            raise TypeError("model must provide state_dict().")

        if not callable(getattr(self.model, "parameters", None)):
            raise TypeError("model must provide parameters().")

        if not self.feature_columns:
            raise ValueError("feature_columns cannot be empty.")

        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("feature_columns cannot contain duplicates.")

        if self.target_column in self.feature_columns:
            raise ValueError(
                "target_column cannot be included in feature_columns."
            )

        if not isinstance(self.target_column, str) or not self.target_column:
            raise ValueError("target_column must be a non-empty string.")

        if (
            isinstance(self.test_size, bool)
            or not isinstance(self.test_size, (int, float))
            or not 0 < self.test_size < 1
        ):
            raise ValueError("test_size must be between 0 and 1.")

        for name, value in (
            ("epochs", self.epochs),
            ("batch_size", self.batch_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

            if value < 1:
                raise ValueError(f"{name} must be positive.")

        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be positive.")

        if self.device_name not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu' or 'cuda'.")

        if not isinstance(self.stratify, bool):
            raise TypeError("stratify must be a boolean.")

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
    # Data Preparation
    # --------------------------------------------------

    def _prepare_data(self, dataframe: pd.DataFrame):

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Input DataFrame is empty.")

        required_columns = (
            self.feature_columns + [self.target_column]
        )

        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        if "ml_split" in dataframe.columns:
            raise ValueError(
                "Input DataFrame already contains 'ml_split'."
            )

        features = dataframe[self.feature_columns]

        if features.isna().any().any():
            raise ValueError("Feature columns contain missing values.")

        if not all(
            pd.api.types.is_numeric_dtype(features[column])
            for column in self.feature_columns
        ):
            raise TypeError("All feature columns must be numeric.")

        feature_array = features.to_numpy(dtype=np.float32)

        if not np.isfinite(feature_array).all():
            raise ValueError(
                "Feature columns contain infinite or invalid values."
            )

        target = dataframe[self.target_column]

        if target.isna().any():
            raise ValueError("Target column contains missing values.")

        labels, unique_classes = pd.factorize(
            target,
            sort=False,
        )

        if len(unique_classes) < 2:
            raise ValueError(
                "Classification requires at least two classes."
            )

        classes = []

        for value in unique_classes.tolist():

            if isinstance(value, np.generic):
                value = value.item()

            if not isinstance(value, (str, int, float, bool)):
                raise TypeError(
                    "Target labels must be strings or numeric values."
                )

            classes.append(value)

        if not np.isfinite(labels).all():
            raise ValueError("Target labels could not be encoded.")

        return feature_array, labels.astype(np.int64), classes

    # --------------------------------------------------
    # Training
    # --------------------------------------------------

    def run(self, storage, **kwargs) -> None:

        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
        from sklearn.model_selection import train_test_split

        dataframe = storage.read("dataframe")

        feature_array, labels, classes = self._prepare_data(
            dataframe
        )

        indices = np.arange(len(feature_array))

        stratify_labels = labels if self.stratify else None

        if self.stratify:
            class_counts = np.bincount(labels)

            if np.any(class_counts < 2):
                raise ValueError(
                    "Each class needs at least two samples "
                    "when stratify=True."
                )

        try:
            train_indices, test_indices = train_test_split(
                indices,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=stratify_labels,
            )
        except ValueError as exc:
            raise ValueError(
                f"Unable to split dataset: {exc}"
            ) from exc

        device = self._resolve_device(
            torch,
            self.device_name,
        )

        x_train = torch.tensor(
            feature_array[train_indices],
            dtype=torch.float32,
        )

        y_train = torch.tensor(
            labels[train_indices],
            dtype=torch.long,
        )

        train_dataset = TensorDataset(x_train, y_train)

        generator = torch.Generator()
        generator.manual_seed(self.random_state)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        self.model.to(device)

        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
        )

        history = []

        for epoch in range(1, self.epochs + 1):

            self.model.train()

            total_loss = 0.0
            total_samples = 0

            for batch_features, batch_labels in train_loader:

                batch_features = batch_features.to(device)
                batch_labels = batch_labels.to(device)

                optimizer.zero_grad()

                logits = self.model(batch_features)

                if (
                    not isinstance(logits, torch.Tensor)
                    or logits.ndim != 2
                    or logits.shape[0] != batch_labels.shape[0]
                    or logits.shape[1] != len(classes)
                ):
                    raise ValueError(
                        "Model output must have shape "
                        "(batch_size, number_of_classes)."
                    )

                loss = criterion(logits, batch_labels)

                if not torch.isfinite(loss):
                    raise ValueError(
                        "Training produced a non-finite loss."
                    )

                loss.backward()
                optimizer.step()

                batch_count = batch_labels.size(0)

                total_loss += loss.item() * batch_count
                total_samples += batch_count

            epoch_loss = total_loss / total_samples

            history.append({
                "epoch": epoch,
                "loss": epoch_loss,
            })

        # Save model weights and optimizer state.
        checkpoint_metadata = self.checkpoint_manager.save_checkpoint(
            model_name=self.model_name,
            model=self.model,
            optimizer=optimizer,
            epoch=self.epochs,
            metadata={
                "algorithm": "PyTorch",
                "feature_columns": self.feature_columns,
                "target_column": self.target_column,
                "class_count": len(classes),
                "device": str(device),
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "learning_rate": self.learning_rate,
                "train_rows": len(train_indices),
                "test_rows": len(test_indices),
            },
            training_state={
                "classes": classes,
                "history": history,
                "feature_columns": self.feature_columns,
                "target_column": self.target_column,
            },
        )

        # Add split information without changing the original DataFrame.
        result = dataframe.copy(deep=True)

        split_labels = np.full(
            len(result),
            "test",
            dtype=object,
        )

        split_labels[train_indices] = "train"

        result["ml_split"] = split_labels

        storage.write(result)

        self.last_report = {
            "model_name": self.model_name,
            "version_number": checkpoint_metadata["version_number"],
            "model_class": checkpoint_metadata["model_class"],
            "device": str(device),
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "train_rows": len(train_indices),
            "test_rows": len(test_indices),
            "class_count": len(classes),
            "classes": deepcopy(classes),
            "final_train_loss": history[-1]["loss"],
            "history": deepcopy(history),
        }
