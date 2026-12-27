
import pytest

from persian_dataflow import PersianPipeline


def test_operators_must_be_a_list():
    with pytest.raises(TypeError, match="operators must be a list"):
        PersianPipeline(storage=None, operators=None)


def test_operator_config_must_be_a_dictionary():
    with pytest.raises(TypeError, match="must be a dictionary"):
        PersianPipeline(storage=None, operators=["invalid"])


def test_operator_name_is_required():
    with pytest.raises(ValueError, match="must have a non-empty string 'name'"):
        PersianPipeline(storage=None, operators=[{}])


def test_operator_name_must_not_be_empty():
    with pytest.raises(ValueError, match="must have a non-empty string 'name'"):
        PersianPipeline(
            storage=None,
            operators=[{"name": "  "}],
        )


def test_unknown_operator_is_rejected():
    with pytest.raises(ValueError, match="Unknown Persian operator"):
        PersianPipeline(
            storage=None,
            operators=[{"name": "UnknownOperator"}],
        )


def test_operator_args_must_be_a_dictionary():
    with pytest.raises(TypeError, match="'args'"):
        PersianPipeline(
            storage=None,
            operators=[
                {
                    "name": "PersianTextNormalizer",
                    "args": ["invalid"],
                }
            ],
        )


def test_runtime_args_must_be_a_dictionary():
    with pytest.raises(TypeError, match="'runtime_args'"):
        PersianPipeline(
            storage=None,
            operators=[
                {
                    "name": "PersianTextNormalizer",
                    "runtime_args": ["invalid"],
                }
            ],
        )


def test_valid_pipeline_initialization():
    pipeline = PersianPipeline(
        storage=None,
        operators=[
            {
                "name": "PersianTextNormalizer",
                "args": {"digit_mode": "persian"},
                "runtime_args": {
                    "input_key": "text",
                    "output_key": "normalized_text",
                },
            },
            {
                "name": "PersianTextCleaner",
                "runtime_args": {
                    "input_key": "normalized_text",
                    "output_key": "cleaned_text",
                },
            },
        ],
    )

    assert hasattr(pipeline, "operator_0_PersianTextNormalizer")
    assert hasattr(pipeline, "operator_1_PersianTextCleaner")
