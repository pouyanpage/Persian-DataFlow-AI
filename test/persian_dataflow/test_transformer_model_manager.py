import pytest

from unittest.mock import MagicMock, patch
from transformers import AutoModel, AutoTokenizer

from persian_dataflow.transformers.model_manager import (
    TransformerModelManager,
    TransformerModelBundle,
)


@pytest.fixture
def manager():
    return TransformerModelManager(device="cpu")


def test_manager_initialization():
    manager = TransformerModelManager(device="cpu")

    assert manager.device == "cpu"
    assert manager.trust_remote_code is False
    assert len(manager) == 0


def test_auto_device_selection():
    manager = TransformerModelManager(device="auto")

    assert manager.device in ("cpu", "cuda")


def test_invalid_device():
    with pytest.raises(ValueError):
        TransformerModelManager(device="invalid")


def test_cuda_unavailable():
    with patch(
        "torch.cuda.is_available",
        return_value=False,
    ):
        with pytest.raises(RuntimeError):
            TransformerModelManager(device="cuda")

@pytest.mark.parametrize(
    "model_name",
    [
        "",
        " ",
        "../model",
        "model/../other",
        "/model",
        "model/",
        "model\\name",
        "model//name",
        ".",
        "..",
    ],
)
def test_invalid_model_name(manager, model_name):
    with pytest.raises(ValueError):
        manager.load_model(model_name)


def test_invalid_model_kwargs(manager):
    with pytest.raises(TypeError):
        manager.load_model(
            "bert-base-uncased",
            model_kwargs=[],
        )


def test_invalid_tokenizer_kwargs(manager):
    with pytest.raises(TypeError):
        manager.load_model(
            "bert-base-uncased",
            tokenizer_kwargs=[],
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trust_remote_code": True},
        {"local_files_only": True},
    ],
)
def test_protected_model_kwargs(manager, kwargs):
    with pytest.raises(ValueError):
        manager.load_model(
            "bert-base-uncased",
            model_kwargs=kwargs,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trust_remote_code": True},
        {"local_files_only": True},
    ],
)
def test_protected_tokenizer_kwargs(manager, kwargs):
    with pytest.raises(ValueError):
        manager.load_model(
            "bert-base-uncased",
            tokenizer_kwargs=kwargs,
        )


def test_load_model_and_cache(manager):
    mock_tokenizer = MagicMock()
    mock_model = MagicMock()

    with (
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=mock_tokenizer,
        ) as tokenizer_loader,
        patch(
            "transformers.AutoModel.from_pretrained",
            return_value=mock_model,
        ) as model_loader,
    ):
        first = manager.load_model("test-model")
        second = manager.load_model("test-model")

    assert isinstance(first, TransformerModelBundle)
    assert first is second

    assert first.model is mock_model
    assert first.tokenizer is mock_tokenizer
    assert first.device == "cpu"

    mock_model.to.assert_called_once_with("cpu")
    mock_model.eval.assert_called_once()

    assert tokenizer_loader.call_count == 1
    assert model_loader.call_count == 1

    assert len(manager) == 1
    assert manager.is_loaded("test-model")


def test_load_model_force_reload(manager):
    with (
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=MagicMock(),
        ) as tokenizer_loader,
        patch(
            "transformers.AutoModel.from_pretrained",
            return_value=MagicMock(),
        ) as model_loader,
    ):
        manager.load_model("test-model")

        second = manager.load_model(
            "test-model",
            force_reload=True,
        )

    assert second is not None
    assert tokenizer_loader.call_count == 2
    assert model_loader.call_count == 2
    assert len(manager) == 1


def test_trust_remote_code_is_forwarded():
    manager = TransformerModelManager(
        device="cpu",
        trust_remote_code=True,
    )

    with (
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=MagicMock(),
        ) as tokenizer_loader,
        patch(
            "transformers.AutoModel.from_pretrained",
            return_value=MagicMock(),
        ) as model_loader,
    ):
        manager.load_model("test-model")

    assert tokenizer_loader.call_args.kwargs["trust_remote_code"] is True
    assert model_loader.call_args.kwargs["trust_remote_code"] is True


def test_get_loaded_models(manager):
    with (
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=MagicMock(),
        ),
        patch(
            "transformers.AutoModel.from_pretrained",
            return_value=MagicMock(),
        ),
    ):
        manager.load_model("model-a")
        manager.load_model("model-b")

    assert manager.get_loaded_models() == [
        "model-a",
        "model-b",
    ]


def test_unload_model(manager):
    with (
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=MagicMock(),
        ),
        patch(
            "transformers.AutoModel.from_pretrained",
            return_value=MagicMock(),
        ),
    ):
        manager.load_model("model-a")
        manager.load_model("model-b")

    removed = manager.unload_model("model-a")

    assert removed == 1
    assert not manager.is_loaded("model-a")
    assert manager.is_loaded("model-b")
    assert len(manager) == 1


def test_clear_cache(manager):
    with (
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=MagicMock(),
        ),
        patch(
            "transformers.AutoModel.from_pretrained",
            return_value=MagicMock(),
        ),
    ):
        manager.load_model("model-a")
        manager.load_model("model-b")

    removed = manager.clear_cache()

    assert removed == 2
    assert len(manager) == 0
    assert manager.get_loaded_models() == []


def test_invalid_force_reload(manager):
    with pytest.raises(TypeError):
        manager.load_model(
            "test-model",
            force_reload=1,
        )


def test_invalid_trust_remote_code():
    with pytest.raises(TypeError):
        TransformerModelManager(
            trust_remote_code=1,
        )
        
def test_load_model_from_local_directory(manager, tmp_path):
    local_model = tmp_path / "local-transformer"
    local_model.mkdir()

    expected_path = str(local_model.resolve())

    with (
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=MagicMock(),
        ) as tokenizer_loader,
        patch(
            "transformers.AutoModel.from_pretrained",
            return_value=MagicMock(),
        ) as model_loader,
    ):
        bundle = manager.load_model(str(local_model))

    assert bundle.model_name == expected_path

    tokenizer_loader.assert_called_once()
    model_loader.assert_called_once()

    assert tokenizer_loader.call_args.args[0] == expected_path
    assert model_loader.call_args.args[0] == expected_path