
import unicodedata

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core import OPERATOR_REGISTRY


@OPERATOR_REGISTRY.register()
class PersianTextCleaner(OperatorABC):
    """
    Conservatively clean Persian text by removing
    invalid control characters while preserving
    newlines, tabs, and Persian half-spaces.
    """

    def __init__(self):
        super().__init__()

        self.logger = get_logger()
        self.logger.info("Initializing PersianTextCleaner")

    @staticmethod
    def clean_text(text):
        if not isinstance(text, str):
            return text

        cleaned_chars = []

        for char in text:
            if char in {"\n", "\t"}:
                cleaned_chars.append(char)
                continue

            if unicodedata.category(char) == "Cc":
                continue

            cleaned_chars.append(char)

        return "".join(cleaned_chars)

    def run(
        self,
        storage: DataFlowStorage,
        input_key: str,
        output_key: str = None,
    ):
        output_key = output_key or input_key

        dataframe = storage.read("dataframe")

        if input_key not in dataframe.columns:
            raise KeyError(
                f"Input column '{input_key}' was not found"
            )

        if output_key != input_key and output_key in dataframe.columns:
            raise ValueError(
                f"Output column '{output_key}' already exists"
            )

        if output_key != input_key:
            dataframe = dataframe.copy()

        dataframe[output_key] = dataframe[input_key].apply(
            self.clean_text
        )

        storage.write(dataframe)

        self.logger.info(
            f"Persian text cleaning completed: "
            f"{input_key} -> {output_key}"
        )

        return [output_key]
