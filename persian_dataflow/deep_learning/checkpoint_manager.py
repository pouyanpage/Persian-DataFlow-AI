
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class CheckpointManager:
    """
    Manage versioned PyTorch model checkpoints.

    Checkpoints contain:
    - model_state_dict
    - optimizer_state_dict
    - epoch
    - training_state

    Model architecture is not serialized.
    It must be provided separately when loading a model.
    """

    def __init__(self, checkpoints_dir: str | Path = "checkpoints"):
        self.checkpoints_dir = Path(checkpoints_dir).expanduser().resolve()
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    @staticmethod
    def _validate_model_name(model_name: str) -> str:

        if not isinstance(model_name, str):
            raise TypeError("model_name must be a string.")

        if not model_name or not re.fullmatch(
            r"[A-Za-z0-9_.-]+", model_name
        ):
            raise ValueError(
                "model_name may only contain letters, numbers, "
                "underscores, dots and hyphens."
            )

        if model_name in {".", ".."}:
            raise ValueError("Invalid model name.")

        return model_name

    @staticmethod
    def _validate_epoch(epoch: int) -> int:

        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise TypeError("epoch must be an integer.")

        if epoch < 0:
            raise ValueError("epoch cannot be negative.")

        return epoch

    @staticmethod
    def _validate_json_data(
        value: Any,
        field_name: str,
    ) -> None:

        try:
            json.dumps(value, ensure_ascii=False)

        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"{field_name} must contain JSON-serializable data."
            ) from exc

    # --------------------------------------------------
    # Paths
    # --------------------------------------------------

    def _get_model_dir(self, model_name: str) -> Path:

        model_name = self._validate_model_name(model_name)

        path = self.checkpoints_dir / model_name

        if path.is_symlink():
            raise ValueError("Symbolic model directories are not allowed.")

        resolved = path.resolve()

        if not resolved.is_relative_to(self.checkpoints_dir):
            raise ValueError("Invalid model directory.")

        return resolved

    def _get_version_dir(
        self,
        model_name: str,
        version_number: int,
    ) -> Path:

        if (
            isinstance(version_number, bool)
            or not isinstance(version_number, int)
            or version_number < 1
        ):
            raise ValueError("version_number must be a positive integer.")

        model_dir = self._get_model_dir(model_name)

        path = model_dir / f"version_{version_number}"

        if path.is_symlink():
            raise ValueError("Symbolic checkpoint directories are not allowed.")

        resolved = path.resolve()

        if not resolved.is_relative_to(model_dir):
            raise ValueError("Invalid checkpoint directory.")

        return resolved

    # --------------------------------------------------
    # Version Management
    # --------------------------------------------------

    def _list_version_numbers(self, model_name: str) -> list[int]:

        model_dir = self._get_model_dir(model_name)

        if not model_dir.exists():
            return []

        versions = []

        for path in model_dir.iterdir():

            if path.is_symlink() or not path.is_dir():
                continue

            match = re.fullmatch(r"version_(\d+)", path.name)

            if match:
                versions.append(int(match.group(1)))

        return sorted(versions)

    def _next_version_number(self, model_name: str) -> int:

        versions = self._list_version_numbers(model_name)

        return max(versions, default=0) + 1

    # --------------------------------------------------
    # Checkpoint Saving
    # --------------------------------------------------

    def save_checkpoint(
        self,
        model_name: str,
        model: Any,
        optimizer: Any = None,
        epoch: int = 0,
        metadata: dict[str, Any] | None = None,
        training_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Save a new checkpoint version.

        PyTorch is imported lazily so importing Persian DataFlow
        does not require the optional dependency.
        """

        import torch

        model_name = self._validate_model_name(model_name)
        epoch = self._validate_epoch(epoch)

        if not callable(getattr(model, "state_dict", None)):
            raise TypeError("model must provide state_dict().")

        if optimizer is not None and not callable(
            getattr(optimizer, "state_dict", None)
        ):
            raise TypeError("optimizer must provide state_dict().")

        metadata = metadata or {}
        training_state = training_state or {}

        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary.")

        if not isinstance(training_state, dict):
            raise TypeError("training_state must be a dictionary.")

        self._validate_json_data(metadata, "metadata")
        self._validate_json_data(training_state, "training_state")

        model_dir = self._get_model_dir(model_name)
        model_dir.mkdir(parents=True, exist_ok=True)

        version_number = self._next_version_number(model_name)
        version_dir = self._get_version_dir(
            model_name,
            version_number,
        )

        created_at = datetime.now(timezone.utc).isoformat()

        checkpoint_metadata = {
            "model_name": model_name,
            "version_number": version_number,
            "epoch": epoch,
            "created_at": created_at,
            "model_class": (
                f"{model.__class__.__module__}."
                f"{model.__class__.__qualname__}"
            ),
            "torch_version": torch.__version__,
            "custom_metadata": deepcopy(metadata),
        }

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": (
                optimizer.state_dict()
                if optimizer is not None
                else None
            ),
            "epoch": epoch,
            "training_state": deepcopy(training_state),
        }

        temp_dir = Path(
            tempfile.mkdtemp(
                prefix=".checkpoint_tmp_",
                dir=str(model_dir),
            )
        )

        try:
            checkpoint_path = temp_dir / "checkpoint.pt"
            metadata_path = temp_dir / "metadata.json"

            torch.save(checkpoint, checkpoint_path)

            with metadata_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    checkpoint_metadata,
                    file,
                    ensure_ascii=False,
                    indent=4,
                )
                file.flush()
                os.fsync(file.fileno())

            # Atomic directory replacement on the same filesystem.
            os.replace(temp_dir, version_dir)

        except Exception:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

            raise

        return deepcopy(checkpoint_metadata)

    # --------------------------------------------------
    # Checkpoint Loading
    # --------------------------------------------------

    def load_checkpoint(
        self,
        model_name: str,
        version_number: int | None = None,
        map_location: str = "cpu",
    ) -> dict[str, Any]:
        """
        Load checkpoint data.

        weights_only=True prevents unrestricted pickle loading.
        This method returns state dictionaries, not a model object.
        """

        import torch

        model_name = self._validate_model_name(model_name)

        if version_number is None:
            versions = self._list_version_numbers(model_name)

            if not versions:
                raise FileNotFoundError(
                    f"No checkpoints found for model '{model_name}'."
                )

            version_number = versions[-1]

        version_dir = self._get_version_dir(
            model_name,
            version_number,
        )

        checkpoint_path = version_dir / "checkpoint.pt"
        metadata_path = version_dir / "metadata.json"

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint file not found: {checkpoint_path}"
            )

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_path}"
            )

        with metadata_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            metadata = json.load(file)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=map_location,
            weights_only=True,
        )

        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid checkpoint structure.")

        required_keys = {
            "model_state_dict",
            "optimizer_state_dict",
            "epoch",
            "training_state",
        }

        if not required_keys.issubset(checkpoint):
            raise ValueError("Checkpoint is missing required fields.")

        checkpoint["metadata"] = metadata

        return checkpoint

    # --------------------------------------------------
    # Metadata
    # --------------------------------------------------

    def get_metadata(
        self,
        model_name: str,
        version_number: int | None = None,
    ) -> dict[str, Any]:

        model_name = self._validate_model_name(model_name)

        if version_number is None:
            versions = self._list_version_numbers(model_name)

            if not versions:
                raise FileNotFoundError(
                    f"No checkpoints found for '{model_name}'."
                )

            version_number = versions[-1]

        version_dir = self._get_version_dir(
            model_name,
            version_number,
        )

        metadata_path = version_dir / "metadata.json"

        if not metadata_path.is_file():
            raise FileNotFoundError("Checkpoint metadata not found.")

        with metadata_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    # --------------------------------------------------
    # Listing
    # --------------------------------------------------

    def list_models(self) -> list[str]:

        models = []

        for path in self.checkpoints_dir.iterdir():

            if path.is_symlink() or not path.is_dir():
                continue

            if self._list_version_numbers(path.name):
                models.append(path.name)

        return sorted(models)

    def list_versions(self, model_name: str) -> list[int]:

        return self._list_version_numbers(model_name)

    def __len__(self) -> int:

        return len(self.list_models())
