
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from persian_dataflow.core import OPERATOR_REGISTRY
from persian_dataflow.operators.transformers.text_classifier import (
    TransformerTextClassifier,
)


class MemoryStorage:

    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.output = None

    def read(self, output_type):
        assert output_type == "dataframe"
        return self.dataframe

    def write(self, data):
        self.output = data


class FakeTokenizer:

    def __init__(self):
        self.calls = []

    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ):
        self.calls.append(list(texts))

         # Deterministic token representation:
        # Negative texts activate class 0.
        # Positive texts activate class 1.
        input_ids = []

        for text in texts:
            first_value = 5 if "منفی" in text else 0
            second_value = 5 if "مثبت" in text else 0

            input_ids.append([
                first_value,
                second_value,
            ])

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long,
            ),
            "attention_mask": torch.ones(
                len(texts),
                2,
                dtype=torch.long,
            ),
        }


class FakeSequenceClassifier(torch.nn.Module):

    def __init__(
        self,
        id2label=None,
        invalid_output=False,
        invalid_logits=False,
    ):
        super().__init__()

        self.config = SimpleNamespace(
            num_labels=2,
            id2label=id2label or {
                0: "negative",
                1: "positive",
            },
        )

        self.invalid_output = invalid_output
        self.invalid_logits = invalid_logits

        self.forward_calls = []

    def forward(self, input_ids, attention_mask=None):
        self.forward_calls.append(len(input_ids))

        if self.invalid_output:
            return SimpleNamespace()

        logits = input_ids.float()

        if self.invalid_logits:
            logits[0, 0] = float("nan")

        return SimpleNamespace(logits=logits)


class FakeModelManager:

    def __init__(
        self,
        device="cpu",
        trust_remote_code=False,
        model=None,
        tokenizer=None,
    ):
        self.device = device
        self.trust_remote_code = trust_remote_code

        self.model = model or FakeSequenceClassifier()
        self.tokenizer = tokenizer or FakeTokenizer()

        self.calls = []

    def load_model(self, **kwargs):
        self.calls.append(kwargs)

        return SimpleNamespace(
            model_name=kwargs["model_name"],
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            model_class=(
                "transformers.models.auto."
                "modeling_auto.AutoModelForSequenceClassification"
            ),
        )


@pytest.fixture
def input_dataframe():
    return pd.DataFrame({
        "text": [
            "متن مثبت اول",
            "متن منفی اول",
            "متن مثبت دوم",
            "متن منفی دوم",
        ],
        "extra": [10, 20, 30, 40],
    })


@pytest.fixture
def fake_manager(monkeypatch):
    import persian_dataflow.operators.transformers.text_classifier as module

    manager = FakeModelManager()

    def manager_factory(**kwargs):
        requested_device = kwargs.get("device", "auto")

        # Simulate the real manager's automatic device selection.
        manager.device = (
            "cpu" if requested_device == "auto"
            else requested_device
        )

        manager.trust_remote_code = kwargs.get(
            "trust_remote_code",
            False,
        )

        return manager

    monkeypatch.setattr(
        module,
        "TransformerModelManager",
        manager_factory,
    )

    return manager

def make_classifier(**kwargs):
    return TransformerTextClassifier(
        model_name="test/model",
        text_column="text",
        **kwargs,
    )


def test_successful_classification(
    input_dataframe,
    fake_manager,
):
    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier()

    classifier.run(storage)

    assert storage.output is not None

    assert storage.output["prediction"].tolist() == [
        "positive",
        "negative",
        "positive",
        "negative",
    ]

    assert len(storage.output) == 4


def test_classification_with_probabilities(
    input_dataframe,
    fake_manager,
):
    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier(
        probability_column="probabilities",
    )

    classifier.run(storage)

    probabilities = storage.output["probabilities"].tolist()

    assert len(probabilities) == 4

    for row in probabilities:
        assert set(row) == {"negative", "positive"}
        assert sum(row.values()) == pytest.approx(1.0)

        assert all(
            0.0 <= value <= 1.0
            for value in row.values()
        )


def test_classification_uses_batches(
    input_dataframe,
    fake_manager,
):
    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier(batch_size=2)

    classifier.run(storage)

    assert fake_manager.tokenizer.calls == [
        ["متن مثبت اول", "متن منفی اول"],
        ["متن مثبت دوم", "متن منفی دوم"],
    ]

    assert fake_manager.model.forward_calls == [2, 2]

    assert classifier.last_report["batch_size"] == 2


def test_original_dataframe_is_not_modified(
    input_dataframe,
    fake_manager,
):
    original = input_dataframe.copy(deep=True)

    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier()

    classifier.run(storage)

    pd.testing.assert_frame_equal(
        input_dataframe,
        original,
    )


def test_missing_text_column(fake_manager):
    dataframe = pd.DataFrame({
        "other": ["متن"],
    })

    storage = MemoryStorage(dataframe)

    classifier = make_classifier()

    with pytest.raises(ValueError, match="does not exist"):
        classifier.run(storage)

    assert fake_manager.calls == []


def test_missing_text_value(fake_manager):
    dataframe = pd.DataFrame({
        "text": ["متن", None],
    })

    storage = MemoryStorage(dataframe)

    classifier = make_classifier()

    with pytest.raises(ValueError, match="missing values"):
        classifier.run(storage)

    assert fake_manager.calls == []


def test_non_string_text(fake_manager):
    dataframe = pd.DataFrame({
        "text": ["متن", 123],
    })

    storage = MemoryStorage(dataframe)

    classifier = make_classifier()

    with pytest.raises(TypeError, match="must be strings"):
        classifier.run(storage)

    assert fake_manager.calls == []


def test_empty_text(fake_manager):
    dataframe = pd.DataFrame({
        "text": ["متن", "   "],
    })

    storage = MemoryStorage(dataframe)

    classifier = make_classifier()

    with pytest.raises(ValueError, match="empty strings"):
        classifier.run(storage)

    assert fake_manager.calls == []


def test_empty_dataframe(fake_manager):
    dataframe = pd.DataFrame(
        columns=["text"]
    )

    storage = MemoryStorage(dataframe)

    classifier = make_classifier()

    with pytest.raises(ValueError, match="empty"):
        classifier.run(storage)

    assert fake_manager.calls == []


def test_prediction_column_collision(fake_manager):
    dataframe = pd.DataFrame({
        "text": ["متن"],
        "prediction": ["old"],
    })

    storage = MemoryStorage(dataframe)

    classifier = make_classifier()

    with pytest.raises(ValueError, match="already exists"):
        classifier.run(storage)


def test_probability_column_collision(fake_manager):
    dataframe = pd.DataFrame({
        "text": ["متن"],
        "probabilities": [{}],
    })

    storage = MemoryStorage(dataframe)

    classifier = make_classifier(
        probability_column="probabilities",
    )

    with pytest.raises(ValueError, match="already exists"):
        classifier.run(storage)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_name": ""},
        {"text_column": ""},
        {"prediction_column": ""},
        {"probability_column": ""},
    ],
)
def test_invalid_string_parameters(kwargs):
    defaults = {
        "model_name": "test/model",
        "text_column": "text",
        "prediction_column": "prediction",
        "probability_column": None,
    }

    defaults.update(kwargs)

    with pytest.raises(ValueError):
        TransformerTextClassifier(**defaults)


def test_prediction_and_probability_columns_must_differ():
    with pytest.raises(ValueError, match="must be different"):
        make_classifier(
            probability_column="prediction",
        )


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("max_length", 0),
        ("max_length", -1),
        ("batch_size", 0),
        ("batch_size", -1),
    ],
)
def test_invalid_positive_integer_parameters(parameter, value):
    with pytest.raises(ValueError):
        make_classifier(**{parameter: value})


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("max_length", True),
        ("batch_size", True),
        ("max_length", 1.5),
        ("batch_size", "2"),
    ],
)
def test_invalid_integer_types(parameter, value):
    with pytest.raises(TypeError):
        make_classifier(**{parameter: value})


def test_invalid_device():
    with pytest.raises(ValueError, match="device"):
        make_classifier(device="tpu")


def test_invalid_trust_remote_code():
    with pytest.raises(TypeError, match="trust_remote_code"):
        make_classifier(trust_remote_code="true")


def test_invalid_local_files_only():
    with pytest.raises(TypeError, match="local_files_only"):
        make_classifier(local_files_only=1)


@pytest.mark.parametrize(
    "parameter",
    [
        "model_kwargs",
        "tokenizer_kwargs",
    ],
)
def test_invalid_kwargs_type(parameter):
    with pytest.raises(TypeError, match="dictionary"):
        make_classifier(**{parameter: []})


def test_model_class_is_forwarded(
    input_dataframe,
    fake_manager,
):
    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier()

    classifier.run(storage)

    from transformers import AutoModelForSequenceClassification

    assert fake_manager.calls[0]["model_class"] is (
        AutoModelForSequenceClassification
    )


def test_loading_configuration_is_forwarded(
    input_dataframe,
    fake_manager,
):
    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier(
        trust_remote_code=True,
        local_files_only=True,
        model_kwargs={"revision": "main"},
        tokenizer_kwargs={"use_fast": False},
    )

    assert fake_manager.trust_remote_code is True

    classifier.run(storage)

    call = fake_manager.calls[0]

    assert call["model_name"] == "test/model"
    assert call["local_files_only"] is True
    assert call["model_kwargs"] == {"revision": "main"}
    assert call["tokenizer_kwargs"] == {"use_fast": False}


def test_invalid_model_output(
    input_dataframe,
    monkeypatch,
):
    import persian_dataflow.operators.transformers.text_classifier as module

    manager = FakeModelManager(
        model=FakeSequenceClassifier(invalid_output=True),
    )

    monkeypatch.setattr(
        module,
        "TransformerModelManager",
        lambda **kwargs: manager,
    )

    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier()

    with pytest.raises(ValueError, match="logits"):
        classifier.run(storage)

def test_model_logits_class_count_mismatch(
    input_dataframe,
    fake_manager,
):
    # The model returns 2 logits but claims to have 3 labels.
    fake_manager.model.config.num_labels = 3

    storage = MemoryStorage(input_dataframe)
    classifier = make_classifier()

    with pytest.raises(
        ValueError,
        match="does not match model.config.num_labels",
    ):
        classifier.run(storage)

    assert storage.output is None
    assert classifier.last_report is None


def test_non_finite_logits(
    input_dataframe,
    monkeypatch,
):
    import persian_dataflow.operators.transformers.text_classifier as module

    manager = FakeModelManager(
        model=FakeSequenceClassifier(invalid_logits=True),
    )

    monkeypatch.setattr(
        module,
        "TransformerModelManager",
        lambda **kwargs: manager,
    )

    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier()

    with pytest.raises(ValueError, match="non-finite"):
        classifier.run(storage)


def test_last_report(
    input_dataframe,
    fake_manager,
):
    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier()

    classifier.run(storage)

    report = classifier.last_report

    assert report["model_name"] == "test/model"
    assert report["rows_classified"] == 4
    assert report["text_column"] == "text"
    assert report["prediction_column"] == "prediction"
    assert report["number_of_classes"] == 2
    assert report["labels"] == ["negative", "positive"]
    assert report["device"] == "cpu"


def test_label_mapping_fallback(
    input_dataframe,
    monkeypatch,
):
    import persian_dataflow.operators.transformers.text_classifier as module

    manager = FakeModelManager(
        model=FakeSequenceClassifier(
            id2label={
                0: "LABEL_0",
            },
        ),
    )

    monkeypatch.setattr(
        module,
        "TransformerModelManager",
        lambda **kwargs: manager,
    )

    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier()

    classifier.run(storage)

    assert storage.output["prediction"].tolist() == [
        1,
        0,
        1,
        0,
    ]


def test_registry_registration():
    assert (
        "TransformerTextClassifier"
        in OPERATOR_REGISTRY
    )


def test_custom_output_columns(
    input_dataframe,
    fake_manager,
):
    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier(
        prediction_column="sentiment",
        probability_column="confidence",
    )

    classifier.run(storage)

    assert "sentiment" in storage.output.columns
    assert "confidence" in storage.output.columns


def test_last_report_is_not_set_before_success(
    input_dataframe,
    monkeypatch,
):
    import persian_dataflow.operators.transformers.text_classifier as module

    manager = FakeModelManager(
        model=FakeSequenceClassifier(invalid_output=True),
    )

    monkeypatch.setattr(
        module,
        "TransformerModelManager",
        lambda **kwargs: manager,
    )

    storage = MemoryStorage(input_dataframe)

    classifier = make_classifier()

    with pytest.raises(ValueError):
        classifier.run(storage)

    assert classifier.last_report is None
