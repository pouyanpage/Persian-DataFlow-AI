
import re

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage


@OPERATOR_REGISTRY.register()
class PersianTextNormalizer(OperatorABC):
    """Deterministic normalizer for Persian text."""

    def __init__(self, digit_mode="persian"):
        super().__init__()

        if digit_mode not in {"persian", "english", "keep"}:
            raise ValueError(
                "digit_mode must be 'persian', 'english', or 'keep'"
            )

        self.logger = get_logger()
        self.digit_mode = digit_mode

        self.logger.info("Initializing PersianTextNormalizer")

    @staticmethod
    def normalize_text(text, digit_mode="persian"):
        if not isinstance(text, str):
            return text

        if digit_mode not in {"persian", "english", "keep"}:
            raise ValueError(
                "digit_mode must be 'persian', 'english', or 'keep'"
            )

        # Normalize Arabic characters.
        text = text.replace("ي", "ی").replace("ك", "ک")

        # Remove selected invisible characters.
        text = text.replace("\u200b", "")
        text = text.replace("\ufeff", "")
        text = text.replace("\u00ad", "")

        # Normalize digits.
        if digit_mode == "persian":
            source = "0123456789٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹"
            target = "۰۱۲۳۴۵۶۷۸۹" * 3
            text = text.translate(str.maketrans(source, target))

        elif digit_mode == "english":
            source = "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹"
            target = "0123456789" * 2
            text = text.translate(str.maketrans(source, target))

        # Normalize line endings.
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Normalize whitespace while preserving paragraphs.
        text = re.sub(r"[ \t\f\v]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Preserve Persian half-space (ZWNJ).
        text = re.sub(r"[ \t]*\u200c[ \t]*", "\u200c", text)
        text = re.sub(r"\u200c{2,}", "\u200c", text)

        return text.strip()

    def run(
        self,
        storage: DataFlowStorage,
        input_key: str,
        output_key: str = None,
    ):
        output_key = output_key or input_key

        dataframe = storage.read("dataframe")

        if input_key not in dataframe.columns:
            raise KeyError(f"Input column '{input_key}' was not found")

        if output_key != input_key and output_key in dataframe.columns:
            raise ValueError(
                f"Output column '{output_key}' already exists"
            )

        if output_key != input_key:
            dataframe = dataframe.copy()

        dataframe[output_key] = dataframe[input_key].apply(
            lambda value: self.normalize_text(value, self.digit_mode)
        )

        storage.write(dataframe)

        self.logger.info(
            f"Persian normalization completed: "
            f"{input_key} -> {output_key}"
        )

        return [output_key]
