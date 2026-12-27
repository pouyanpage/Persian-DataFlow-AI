
import json
import os
import re
import tempfile

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


class ModelManager:
    """
    Manage ML model artifacts, metadata, and model versions.

    Directory structure:

        models/
            random_forest/
                version_1/
                    model.joblib
                    metadata.json
                version_2/
                    model.joblib
                    metadata.json
    """

    def __init__(self, models_dir="./models"):
        self.models_dir = Path(models_dir).expanduser().resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    def _validate_model_name(self, model_name):
        if (
            not isinstance(model_name, str)
            or not model_name.strip()
            or not re.fullmatch(
                r"[A-Za-z0-9_.-]+",
                model_name,
            )
            or model_name in (".", "..")
        ):
            raise ValueError("Invalid model_name.")

        return model_name

    def _get_model_dir(self, model_name):
        model_name = self._validate_model_name(model_name)

        path = (self.models_dir / model_name).resolve()

        if not path.is_relative_to(self.models_dir):
            raise ValueError("Model path is outside models directory.")

        return path

    def _get_version_dir(self, model_name, version_number):
        if (
            isinstance(version_number, bool)
            or not isinstance(version_number, int)
            or version_number < 1
        ):
            raise ValueError(
                "version_number must be a positive integer."
            )

        path = (
            self._get_model_dir(model_name)
            / f"version_{version_number}"
        ).resolve()

        if not path.is_relative_to(self.models_dir):
            raise ValueError("Version path is outside models directory.")

        return path

    # --------------------------------------------------
    # Version Management
    # --------------------------------------------------

    def _list_version_numbers(self, model_name):
        model_dir = self._get_model_dir(model_name)

        if not model_dir.exists():
            return []

        versions = []

        for path in model_dir.iterdir():
            if not path.is_dir():
                continue

            match = re.fullmatch(r"version_(\d+)", path.name)

            if match:
                versions.append(int(match.group(1)))

        return sorted(set(versions))

    def _next_version_number(self, model_name):
        versions = self._list_version_numbers(model_name)
        return max(versions, default=0) + 1

    # --------------------------------------------------
    # Metadata
    # --------------------------------------------------

    def _build_metadata(
        self,
        model,
        model_name,
        version_number,
        description,
        metadata,
    ):
        if not isinstance(description, str):
            raise TypeError("description must be a string.")

        if metadata is None:
            metadata = {}

        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary.")

        record = {
            "model_name": model_name,
            "version_number": version_number,
            "created_at": _utc_now(),
            "description": description,
            "model_class": (
                f"{type(model).__module__}."
                f"{type(model).__qualname__}"
            ),
            "metadata": deepcopy(metadata),
        }

        # Ensure metadata can be stored as JSON.
        json.dumps(record, ensure_ascii=False)

        return record

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    def save_model(
        self,
        model,
        model_name,
        description="",
        metadata=None,
    ):
        """
        Save a model as a new version.

        Returns:
            dict: Saved model metadata.
        """

        try:
            import joblib
        except ImportError as exc:
            raise ImportError(
                "Joblib is required. Install it with: pip install joblib"
            ) from exc

        model_dir = self._get_model_dir(model_name)
        version_number = self._next_version_number(model_name)

        record = self._build_metadata(
            model=model,
            model_name=model_name,
            version_number=version_number,
            description=description,
            metadata=metadata,
        )

        version_dir = self._get_version_dir(
            model_name,
            version_number,
        )

        model_dir.mkdir(parents=True, exist_ok=True)

        # Use a temporary directory in the same parent directory
        # so os.replace can perform an atomic directory rename.
        temp_dir = Path(
            tempfile.mkdtemp(
                prefix=".model_tmp_",
                dir=model_dir,
            )
        )

        try:
            artifact_path = temp_dir / "model.joblib"
            metadata_path = temp_dir / "metadata.json"

            joblib.dump(model, artifact_path)

            with metadata_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    record,
                    file,
                    ensure_ascii=False,
                    indent=4,
                )
                file.flush()
                os.fsync(file.fileno())

            if version_dir.exists():
                raise FileExistsError(
                    f"Model version already exists: {version_number}"
                )

            os.replace(temp_dir, version_dir)

        finally:
            if temp_dir.exists():
                import shutil
                shutil.rmtree(temp_dir)

        return deepcopy(record)

    # --------------------------------------------------
    # Load
    # --------------------------------------------------

    def load_model(
        self,
        model_name,
        version_number=None,
        trusted=False,
    ):
        """
        Load a saved model.

        Joblib uses pickle-based serialization. Only load
        artifacts from trusted sources.

        Args:
            model_name: Model identifier.
            version_number: Version to load. Latest if None.
            trusted: Explicit confirmation that the artifact
                     is trusted.

        Returns:
            Loaded model object.
        """

        if trusted is not True:
            raise PermissionError(
                "Loading Joblib artifacts requires trusted=True. "
                "Only load models from trusted sources."
            )

        try:
            import joblib
        except ImportError as exc:
            raise ImportError(
                "Joblib is required. Install it with: pip install joblib"
            ) from exc

        versions = self._list_version_numbers(model_name)

        if not versions:
            raise FileNotFoundError(
                f"No saved models found for '{model_name}'."
            )

        if version_number is None:
            version_number = max(versions)

        version_dir = self._get_version_dir(
            model_name,
            version_number,
        )

        artifact_path = version_dir / "model.joblib"

        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {artifact_path}"
            )

        return joblib.load(artifact_path)

    # --------------------------------------------------
    # Metadata Retrieval
    # --------------------------------------------------

    def get_metadata(self, model_name, version_number=None):
        versions = self._list_version_numbers(model_name)

        if not versions:
            raise FileNotFoundError(
                f"No saved models found for '{model_name}'."
            )

        if version_number is None:
            version_number = max(versions)

        version_dir = self._get_version_dir(
            model_name,
            version_number,
        )

        metadata_path = version_dir / "metadata.json"

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Model metadata not found: {metadata_path}"
            )

        try:
            with metadata_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                record = json.load(file)

        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(
                f"Could not load model metadata: {exc}"
            ) from exc

        if (
            not isinstance(record, dict)
            or record.get("model_name") != model_name
            or record.get("version_number") != version_number
        ):
            raise ValueError("Invalid model metadata.")

        return deepcopy(record)

    # --------------------------------------------------
    # Listing
    # --------------------------------------------------

    def list_models(self):
        """
        Return model names and their available versions.
        """

        result = []

        for path in self.models_dir.iterdir():
            if not path.is_dir():
                continue

            model_name = path.name

            if not re.fullmatch(
                r"[A-Za-z0-9_.-]+",
                model_name,
            ):
                continue

            versions = self._list_version_numbers(model_name)

            if versions:
                result.append({
                    "model_name": model_name,
                    "versions": versions,
                    "latest_version": max(versions),
                })

        return sorted(
            result,
            key=lambda item: item["model_name"],
        )

    def list_versions(self, model_name):
        return self._list_version_numbers(model_name)

    def __len__(self):
        return sum(
            len(self._list_version_numbers(path.name))
            for path in self.models_dir.iterdir()
            if path.is_dir()
        )
