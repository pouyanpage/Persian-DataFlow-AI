
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TransformerModelBundle:
    model_name: str
    model: Any
    tokenizer: Any
    device: str
    model_class: str


class TransformerModelManager:
    """
    Manage Hugging Face Transformer models and tokenizers.

    Features:
    - Lazy imports for optional dependencies.
    - Support for different Hugging Face model classes.
    - In-memory model and tokenizer caching.
    - Local model directory and Hub ID support.
    - Explicit offline and remote-code settings.
    """

    def __init__(
        self,
        device="auto",
        trust_remote_code=False,
    ):
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError(
                "device must be 'auto', 'cpu', or 'cuda'."
            )

        if not isinstance(trust_remote_code, bool):
            raise TypeError(
                "trust_remote_code must be a boolean."
            )

        if device == "cpu":
            self.device = "cpu"

        else:
            try:
                import torch
                cuda_available = torch.cuda.is_available()

            except ImportError:
                cuda_available = False

            if device == "cuda" and not cuda_available:
                raise RuntimeError("CUDA is not available.")

            self.device = (
                "cuda" if cuda_available else "cpu"
            )

        self.trust_remote_code = trust_remote_code

        self._models = {}
        self._lock = threading.RLock()

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    @staticmethod
    def _validate_model_name(model_name):
        if (
            not isinstance(model_name, str)
            or not model_name.strip()
            or model_name != model_name.strip()
        ):
            raise ValueError("Invalid model_name.")

        local_path = Path(model_name).expanduser()

        if local_path.is_dir():
            return str(local_path.resolve())

        if (
            model_name.startswith("/")
            or model_name.endswith("/")
            or "\\" in model_name
            or ".." in model_name
            or any(
                part in ("", ".", "..")
                for part in model_name.split("/")
            )
        ):
            raise ValueError("Invalid model_name.")

        return model_name

    @staticmethod
    def _validate_kwargs(kwargs, name):
        if not isinstance(kwargs, dict):
            raise TypeError(
                f"{name} must be a dictionary."
            )

        protected_keys = {
            "trust_remote_code",
            "local_files_only",
        }

        if protected_keys.intersection(kwargs):
            raise ValueError(
                f"{name} cannot override protected options."
            )

        return dict(kwargs)

    @classmethod
    def _freeze(cls, value):
        """
        Convert nested configuration values into stable,
        hashable cache-key components.
        """

        if value is None or isinstance(
            value, (str, int, float, bool, bytes)
        ):
            return (type(value).__name__, repr(value))

        if isinstance(value, Path):
            return ("path", str(value.expanduser().resolve()))

        if isinstance(value, dict):
            items = [
                (cls._freeze(key), cls._freeze(item))
                for key, item in value.items()
            ]
            return ("dict", tuple(sorted(items, key=repr)))

        if isinstance(value, (list, tuple)):
            return (
                type(value).__name__,
                tuple(cls._freeze(item) for item in value),
            )

        if isinstance(value, (set, frozenset)):
            return (
                type(value).__name__,
                tuple(sorted(
                    (cls._freeze(item) for item in value),
                    key=repr,
                )),
            )

        if isinstance(value, type):
            return (
                "type",
                value.__module__,
                value.__qualname__,
            )

        return (
            "object",
            type(value).__module__,
            type(value).__qualname__,
            id(value),
        )

    @staticmethod
    def _get_class_name(model_class):
        return (
            f"{model_class.__module__}."
            f"{model_class.__qualname__}"
        )

    # --------------------------------------------------
    # Loading
    # --------------------------------------------------

    def load_model(
        self,
        model_name,
        model_kwargs=None,
        tokenizer_kwargs=None,
        force_reload=False,
        model_class=None,
        local_files_only=False,
    ):
        """
        Load a Transformer model and its tokenizer.

        Args:
            model_name:
                Hugging Face Hub ID or local model directory.

            model_kwargs:
                Additional arguments for model.from_pretrained.

            tokenizer_kwargs:
                Additional arguments for tokenizer.from_pretrained.

            force_reload:
                Force loading even if the model is cached.

            model_class:
                Hugging Face model class.
                Defaults to AutoModel.

            local_files_only:
                Load only from local cache/files.

        Returns:
            TransformerModelBundle
        """

        model_name = self._validate_model_name(model_name)

        if model_kwargs is None:
            model_kwargs = {}

        if tokenizer_kwargs is None:
            tokenizer_kwargs = {}

        model_kwargs = self._validate_kwargs(
            model_kwargs,
            "model_kwargs",
        )

        tokenizer_kwargs = self._validate_kwargs(
            tokenizer_kwargs,
            "tokenizer_kwargs",
        )

        if not isinstance(force_reload, bool):
            raise TypeError(
                "force_reload must be a boolean."
            )

        if not isinstance(local_files_only, bool):
            raise TypeError(
                "local_files_only must be a boolean."
            )

        # Lazy import: Transformers remains optional.
        try:
            from transformers import AutoModel, AutoTokenizer

        except ImportError as exc:
            raise ImportError(
                "Transformer dependencies are missing. "
                "Install them with: pip install -e "
                "'.[transformers]'"
            ) from exc

        if model_class is None:
            model_class = AutoModel

        if not callable(
            getattr(model_class, "from_pretrained", None)
        ):
            raise TypeError(
                "model_class must provide from_pretrained()."
            )

        class_name = self._get_class_name(model_class)

        cache_key = (
            model_name,
            self.device,
            class_name,
            self._freeze(model_kwargs),
            self._freeze(tokenizer_kwargs),
            local_files_only,
        )

        with self._lock:

            if (
                not force_reload
                and cache_key in self._models
            ):
                return self._models[cache_key]

            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=self.trust_remote_code,
                local_files_only=local_files_only,
                **tokenizer_kwargs,
            )

            model = model_class.from_pretrained(
                model_name,
                trust_remote_code=self.trust_remote_code,
                local_files_only=local_files_only,
                **model_kwargs,
            )

            model.to(self.device)
            model.eval()

            bundle = TransformerModelBundle(
                model_name=model_name,
                model=model,
                tokenizer=tokenizer,
                device=self.device,
                model_class=class_name,
            )

            # Cache only after successful model and tokenizer loading.
            self._models[cache_key] = bundle

            return bundle

    # --------------------------------------------------
    # Cache Management
    # --------------------------------------------------

    def get_loaded_models(self):
        with self._lock:
            return sorted({
                key[0]
                for key in self._models
            })

    def is_loaded(self, model_name):
        model_name = self._validate_model_name(model_name)

        with self._lock:
            return any(
                key[0] == model_name
                for key in self._models
            )

    def unload_model(self, model_name):
        model_name = self._validate_model_name(model_name)

        with self._lock:
            keys = [
                key
                for key in self._models
                if key[0] == model_name
            ]

            for key in keys:
                del self._models[key]

            if self.device == "cuda":
                try:
                    import torch
                    torch.cuda.empty_cache()
                except ImportError:
                    pass

            return len(keys)

    def clear_cache(self):
        with self._lock:
            count = len(self._models)
            self._models.clear()

            if self.device == "cuda":
                try:
                    import torch
                    torch.cuda.empty_cache()
                except ImportError:
                    pass

            return count

    def __len__(self):
        with self._lock:
            return len(self._models)
