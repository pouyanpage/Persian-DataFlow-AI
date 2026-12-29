
from __future__ import annotations

from copy import deepcopy
from typing import Any

import pandas as pd

from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY
from persian_dataflow.transformers import TransformerModelManager


@OPERATOR_REGISTRY.register()
class TransformerTextClassifier(OperatorABC):
    """
    Perform batched text classification using a pretrained
    Hugging Face sequence classification model.

    The model must be compatible with AutoModelForSequenceClassification.

    The input DataFrame is preserved and prediction columns are appended.
    """

    def __init__(
        self,
        model_name: str,
        text_column: str,
        prediction_column: str = "prediction",
        probability_column: str | None = None,
        max_length: int = 256,
        batch_size: int = 32,
        device: str = "auto",
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        model_kwargs: dict[str, Any] | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
    ):
        super().__init__()

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if not isinstance(text_column, str) or not text_column.strip():
            raise ValueError("text_column must be a non-empty string.")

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
                "prediction_column and probability_column must be different."
            )

        if isinstance(max_length, bool) or not isinstance(max_length, int):
            raise TypeError("max_length must be an integer.")

        if max_length < 1:
            raise ValueError("max_length must be positive.")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer.")

        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu' or 'cuda'.")

        if not isinstance(trust_remote_code, bool):
            raise TypeError("trust_remote_code must be a boolean.")

        if not isinstance(local_files_only, bool):
            raise TypeError("local_files_only must be a boolean.")

        if model_kwargs is not None and not isinstance(model_kwargs, dict):
            raise TypeError("model_kwargs must be a dictionary or None.")

        if tokenizer_kwargs is not None and not isinstance(
            tokenizer_kwargs, dict
        ):
            raise TypeError("tokenizer_kwargs must be a dictionary or None.")

        self.model_name = model_name
        self.text_column = text_column
        self.prediction_column = prediction_column
        self.probability_column = probability_column
        self.max_length = max_length
        self.batch_size = batch_size
        self.local_files_only = local_files_only

        self.model_kwargs = deepcopy(model_kwargs or {})
        self.tokenizer_kwargs = deepcopy(tokenizer_kwargs or {})

        self.model_manager = TransformerModelManager(
            device=device,
            trust_remote_code=trust_remote_code,
        )

        self.last_report: dict[str, Any] | None = None

    # --------------------------------------------------
    # Model Loading
    # --------------------------------------------------

    def _load_bundle(self):
        try:
            from transformers import AutoModelForSequenceClassification
        except ImportError as exc:
            raise ImportError(
                "Transformer dependencies are missing. "
                "Install them with: pip install -e '.[transformers]'"
            ) from exc

        return self.model_manager.load_model(
            model_name=self.model_name,
            model_kwargs=self.model_kwargs,
            tokenizer_kwargs=self.tokenizer_kwargs,
            model_class=AutoModelForSequenceClassification,
            local_files_only=self.local_files_only,
        )

    # --------------------------------------------------
    # Data Validation
    # --------------------------------------------------

    def _prepare_texts(self, dataframe: pd.DataFrame) -> list[str]:
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "TransformerTextClassifier expects a pandas DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                "Cannot classify an empty DataFrame."
            )

        if self.text_column not in dataframe.columns:
            raise ValueError(
                f"Text column '{self.text_column}' does not exist."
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

        values = dataframe[self.text_column]

        if values.isna().any():
            raise ValueError(
                f"Text column '{self.text_column}' contains missing values."
            )

        if not values.map(lambda value: isinstance(value, str)).all():
            raise TypeError(
                f"All values in '{self.text_column}' must be strings."
            )

        if values.map(lambda value: not value.strip()).any():
            raise ValueError(
                f"Text column '{self.text_column}' contains empty strings."
            )

        return values.tolist()

    # --------------------------------------------------
    # Label Mapping
    # --------------------------------------------------

    @staticmethod
    def _extract_labels(model, number_of_classes: int) -> list[Any]:
        id2label = getattr(model.config, "id2label", None)

        if not isinstance(id2label, dict):
            return list(range(number_of_classes))

        labels = []

        for index in range(number_of_classes):
            label = id2label.get(index, id2label.get(str(index)))

            if not isinstance(label, str) or not label.strip():
                return list(range(number_of_classes))

            labels.append(label)

        if len(set(labels)) != len(labels):
            return list(range(number_of_classes))

        return labels

    # --------------------------------------------------
    # Classification
    # --------------------------------------------------

    def _classify(
        self,
        texts: list[str],
        model,
        tokenizer,
        device: str,
    ):
        import torch

        predictions = []
        probability_rows = []
        output_class_count = None

        model.eval()

        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = texts[
                    start:start + self.batch_size
                ]

                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

                if not isinstance(encoded, dict):
                    encoded = dict(encoded)

                model_inputs = {
                    key: value.to(device)
                    for key, value in encoded.items()
                    if isinstance(value, torch.Tensor)
                }

                if not model_inputs:
                    raise ValueError(
                        "Tokenizer did not produce valid tensor inputs."
                    )

                outputs = model(**model_inputs)

                logits = getattr(outputs, "logits", None)

                if (
                    not isinstance(logits, torch.Tensor)
                    or logits.ndim != 2
                    or logits.shape[0] != len(batch_texts)
                    or logits.shape[1] < 2
                ):
                    raise ValueError(
                        "Classification model must return logits "
                        "with shape (batch_size, number_of_classes >= 2)."
                    )

                # Validate output class count.
                current_class_count = logits.shape[1]

                if output_class_count is None:
                    output_class_count = current_class_count
                elif current_class_count != output_class_count:
                    raise ValueError(
                        "Classification model returned inconsistent "
                        "numbers of classes across batches."
                    )

                # Validate model configuration.
                config_classes = getattr(
                    model.config,
                    "num_labels",
                    None,
                )

                if (
                    isinstance(config_classes, bool)
                    or not isinstance(config_classes, int)
                    or config_classes < 2
                ):
                    raise ValueError(
                        "Model configuration does not contain a valid num_labels."
                    )

                if current_class_count != config_classes:
                    raise ValueError(
                        "Model logits class count does not match "
                        "model.config.num_labels."
                    )

                if not torch.isfinite(logits).all():
                    raise ValueError(
                        "Model produced non-finite logits."
                    )

                probabilities = torch.softmax(logits, dim=-1)

                predicted_indices = torch.argmax(
                    probabilities,
                    dim=-1,
                )

                predictions.extend(
                    predicted_indices.cpu().tolist()
                )

                if self.probability_column is not None:
                    probability_rows.extend(
                        probabilities.cpu().tolist()
                    )

        if output_class_count is None:
            raise ValueError(
                "Classification did not produce any model outputs."
            )

        number_of_classes = output_class_count

        labels = self._extract_labels(
            model,
            number_of_classes,
        )

        mapped_predictions = [
            labels[index]
            for index in predictions
        ]

        probabilities_output = None

        if self.probability_column is not None:
            probabilities_output = [
                {
                    str(label): float(probability)
                    for label, probability in zip(labels, row)
                }
                for row in probability_rows
            ]

        return mapped_predictions, probabilities_output, labels

    # --------------------------------------------------
    # Operator Execution
    # --------------------------------------------------

    def run(
        self,
        storage: DataFlowStorage,
        **kwargs,
    ) -> None:
        dataframe = storage.read("dataframe")

        texts = self._prepare_texts(dataframe)

        bundle = self._load_bundle()

        predictions, probabilities, labels = self._classify(
            texts=texts,
            model=bundle.model,
            tokenizer=bundle.tokenizer,
            device=bundle.device,
        )

        result = dataframe.copy(deep=True)

        result[self.prediction_column] = predictions

        if self.probability_column is not None:
            result[self.probability_column] = probabilities

        storage.write(result)

        self.last_report = {
            "model_name": self.model_name,
            "model_class": bundle.model_class,
            "rows_classified": len(result),
            "text_column": self.text_column,
            "prediction_column": self.prediction_column,
            "probability_column": self.probability_column,
            "number_of_classes": len(labels),
            "labels": deepcopy(labels),
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "device": bundle.device,
            "local_files_only": self.local_files_only,
        }
