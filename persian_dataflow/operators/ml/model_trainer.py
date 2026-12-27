
from __future__ import annotations

from typing import Any

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY
from persian_dataflow.ml.model_manager import ModelManager


@OPERATOR_REGISTRY.register()
class ModelTrainer(OperatorABC):
    """
    Train a classification model and persist it through ModelManager.

    The input DataFrame is preserved and receives an additional
    split column containing 'train' or 'test'.
    """

    def __init__(
        self,
        model_name: str,
        feature_columns: list[str],
        target_column: str,
        models_dir: str = "models",
        test_size: float = 0.2,
        random_state: int = 42,
        n_estimators: int = 100,
        max_depth: int | None = None,
        stratify: bool = True,
        split_column: str = "ml_split",
    ):
        super().__init__()

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if (
            not isinstance(feature_columns, list)
            or not feature_columns
            or not all(isinstance(c, str) and c.strip() for c in feature_columns)
        ):
            raise ValueError("feature_columns must be a non-empty list of column names.")

        if len(feature_columns) != len(set(feature_columns)):
            raise ValueError("feature_columns must not contain duplicates.")

        if target_column in feature_columns:
            raise ValueError("target_column cannot also be a feature column.")

        if not isinstance(target_column, str) or not target_column.strip():
            raise ValueError("target_column must be a non-empty string.")

        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1.")

        if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer.")

        if max_depth is not None and (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None.")

        if not isinstance(stratify, bool):
            raise TypeError("stratify must be a boolean.")

        if not isinstance(split_column, str) or not split_column.strip():
            raise ValueError("split_column must be a non-empty string.")

        self.model_name = model_name
        self.feature_columns = feature_columns.copy()
        self.target_column = target_column
        self.models_dir = models_dir
        self.test_size = test_size
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.stratify = stratify
        self.split_column = split_column

        self.model_manager = ModelManager(models_dir)
        self.last_report: dict[str, Any] | None = None

    def run(
        self,
        storage: DataFlowStorage,
        **kwargs,
    ) -> None:
        dataframe = storage.read("dataframe")

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("ModelTrainer expects a pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Cannot train a model on an empty DataFrame.")

        if self.split_column in dataframe.columns:
            raise ValueError(
                f"Split column '{self.split_column}' already exists."
            )

        required_columns = self.feature_columns + [self.target_column]
        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        X = dataframe[self.feature_columns]
        y = dataframe[self.target_column]

        if X.isna().any().any():
            raise ValueError("Feature columns contain missing values.")

        if y.isna().any():
            raise ValueError("Target column contains missing values.")

        non_numeric = [
            column
            for column in self.feature_columns
            if not pd.api.types.is_numeric_dtype(X[column])
        ]

        if non_numeric:
            raise TypeError(
                f"All feature columns must be numeric. Invalid: {non_numeric}"
            )

        if not y.nunique() >= 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        if self.stratify:
            class_counts = y.value_counts()
            if class_counts.min() < 2:
                raise ValueError(
                    "Stratified splitting requires at least two samples "
                    "for every target class. Set stratify=False to disable it."
                )

        positions = list(range(len(dataframe)))

        stratify_values = y if self.stratify else None

        train_positions, test_positions = train_test_split(
            positions,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify_values,
        )

        X_train = X.iloc[train_positions]
        y_train = y.iloc[train_positions]

        model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
        )

        model.fit(X_train, y_train)

        # Save the model only after successful training.
        metadata = {
            "algorithm": "RandomForestClassifier",
            "feature_columns": self.feature_columns,
            "target_column": self.target_column,
            "test_size": self.test_size,
            "random_state": self.random_state,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "train_rows": len(train_positions),
            "test_rows": len(test_positions),
        }

        version_record = self.model_manager.save_model(
            model=model,
            model_name=self.model_name,
            description="RandomForest classification model",
            metadata=metadata,
        )

        # Use positional assignment so duplicate DataFrame indices
        # do not affect train/test labeling.
        result = dataframe.copy()
        split_values = [""] * len(result)

        for position in train_positions:
            split_values[position] = "train"

        for position in test_positions:
            split_values[position] = "test"

        result[self.split_column] = split_values

        storage.write(result)

        self.last_report = {
            "model_name": self.model_name,
            "version_number": version_record["version_number"],
            "train_rows": len(train_positions),
            "test_rows": len(test_positions),
            "feature_columns": self.feature_columns.copy(),
            "target_column": self.target_column,
            "algorithm": "RandomForestClassifier",
        }
