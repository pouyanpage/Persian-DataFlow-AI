
import pandas as pd
import pytest

from dataflow.core.llm_serving import LLMServingABC

from persian_dataflow.llm import LLMManager
from persian_dataflow.operators.llm.text_generator import LLMTextGenerator


class FakeLLMServing(LLMServingABC):
    def __init__(self):
        self.received_batches = []
        self.received_prompts = []

    def generate_from_input(self, user_inputs, system_prompt):
        self.received_batches.append(list(user_inputs))
        self.received_prompts.append(system_prompt)

        return [
            f"پاسخ تولیدشده: {text}"
            for text in user_inputs
        ]

    def start_serving(self):
        pass

    def cleanup(self):
        pass


class MemoryStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.output = None

    def read(self, key):
        assert key == "dataframe"
        return self.dataframe

    def write(self, dataframe):
        self.output = dataframe.copy(deep=True)


@pytest.fixture
def dataframe():
    return pd.DataFrame({
        "text": [
            "سلام",
            "حال شما چطور است؟",
            "هوش مصنوعی چیست؟",
        ],
        "id": [1, 2, 3],
    })


@pytest.fixture
def serving():
    return FakeLLMServing()


@pytest.fixture
def manager(serving):
    return LLMManager(serving)


@pytest.fixture
def storage(dataframe):
    return MemoryStorage(dataframe)


def make_generator(manager, **kwargs):
    defaults = {
        "llm_manager": manager,
        "text_column": "text",
    }
    defaults.update(kwargs)
    return LLMTextGenerator(**defaults)


def test_generator_initialization(manager):
    generator = make_generator(manager)

    assert generator.text_column == "text"
    assert generator.output_column == "generated_text"
    assert generator.batch_size == 8
    assert generator.last_report is None


def test_generator_rejects_invalid_manager():
    with pytest.raises(TypeError, match="llm_manager"):
        LLMTextGenerator(
            llm_manager=object(),
            text_column="text",
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"text_column": ""},
        {"text_column": "   "},
        {"output_column": ""},
        {"output_column": "   "},
        {"system_prompt": ""},
        {"prompt_template": ""},
    ],
)
def test_generator_rejects_empty_configuration(manager, kwargs):
    with pytest.raises(ValueError):
        make_generator(manager, **kwargs)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_generator_rejects_invalid_batch_size(manager, batch_size):
    with pytest.raises(ValueError, match="greater than zero"):
        make_generator(manager, batch_size=batch_size)


@pytest.mark.parametrize("batch_size", [True, 1.5, "2"])
def test_generator_rejects_non_integer_batch_size(manager, batch_size):
    with pytest.raises(TypeError, match="integer"):
        make_generator(manager, batch_size=batch_size)


def test_build_prompt(manager):
    generator = make_generator(
        manager,
        prompt_template="این متن را تحلیل کن: {text}",
    )

    assert generator._build_prompt("سلام") == (
        "این متن را تحلیل کن: سلام"
    )


def test_run_generates_text(manager, storage):
    generator = make_generator(manager)

    result = generator.run(storage)

    assert "generated_text" in result.columns
    assert result["generated_text"].tolist() == [
        "پاسخ تولیدشده: سلام",
        "پاسخ تولیدشده: حال شما چطور است؟",
        "پاسخ تولیدشده: هوش مصنوعی چیست؟",
    ]

    assert storage.output is not None
    assert len(storage.output) == 3


def test_run_preserves_original_columns(manager, storage):
    generator = make_generator(manager)

    result = generator.run(storage)

    assert "text" in result.columns
    assert "id" in result.columns
    assert result["id"].tolist() == [1, 2, 3]


def test_run_does_not_modify_original_dataframe(manager, storage):
    original = storage.dataframe.copy(deep=True)

    generator = make_generator(manager)
    generator.run(storage)

    pd.testing.assert_frame_equal(storage.dataframe, original)


def test_run_uses_custom_output_column(manager, storage):
    generator = make_generator(
        manager,
        output_column="answer",
    )

    result = generator.run(storage)

    assert "answer" in result.columns
    assert "generated_text" not in result.columns


def test_run_uses_custom_prompt_template(manager, serving, storage):
    generator = make_generator(
        manager,
        prompt_template="خلاصه کن: {text}",
    )

    generator.run(storage)

    assert serving.received_batches[0][0] == "خلاصه کن: سلام"


def test_run_respects_batch_size(manager, serving, storage):
    generator = make_generator(
        manager,
        batch_size=2,
    )

    generator.run(storage)

    assert len(serving.received_batches) == 2
    assert len(serving.received_batches[0]) == 2
    assert len(serving.received_batches[1]) == 1


def test_run_passes_system_prompt(manager, serving, storage):
    generator = make_generator(
        manager,
        system_prompt="فقط به فارسی پاسخ بده.",
    )

    generator.run(storage)

    assert serving.received_prompts == [
        "فقط به فارسی پاسخ بده."
    ]


def test_run_rejects_missing_input_column(manager, dataframe):
    storage = MemoryStorage(dataframe)

    generator = make_generator(
        manager,
        text_column="missing",
    )

    with pytest.raises(ValueError, match="was not found"):
        generator.run(storage)

    assert storage.output is None


def test_run_rejects_missing_values(manager):
    storage = MemoryStorage(
        pd.DataFrame({"text": ["سلام", None]})
    )

    generator = make_generator(manager)

    with pytest.raises(ValueError, match="missing values"):
        generator.run(storage)

    assert storage.output is None


@pytest.mark.parametrize(
    "values",
    [
        ["سلام", ""],
        ["سلام", "   "],
        ["سلام", 123],
    ],
)
def test_run_rejects_invalid_text_values(manager, values):
    storage = MemoryStorage(
        pd.DataFrame({"text": values})
    )

    generator = make_generator(manager)

    with pytest.raises(ValueError, match="non-empty strings"):
        generator.run(storage)

    assert storage.output is None


def test_run_rejects_non_dataframe(manager):
    storage = MemoryStorage(["سلام", "خوبی"])

    generator = make_generator(manager)

    with pytest.raises(TypeError, match="pandas DataFrame"):
        generator.run(storage)


def test_run_empty_dataframe(manager):
    storage = MemoryStorage(
        pd.DataFrame({"text": pd.Series(dtype="object")})
    )

    generator = make_generator(manager)

    result = generator.run(storage)

    assert result.empty
    assert "generated_text" in result.columns
    assert storage.output is not None
    assert generator.last_report["input_rows"] == 0


def test_run_creates_execution_report(manager, storage):
    generator = make_generator(
        manager,
        batch_size=2,
    )

    generator.run(storage)

    assert generator.last_report == {
        "input_rows": 3,
        "generated_rows": 3,
        "batch_size": 2,
    }


def test_operator_is_registered(manager):
    from persian_dataflow.core.registry import OPERATOR_REGISTRY

    assert "LLMTextGenerator" in OPERATOR_REGISTRY.names()
