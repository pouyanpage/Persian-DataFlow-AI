
import re
from typing import Optional

import pandas as pd

from dataflow.core import OperatorABC
from persian_dataflow.core.registry import OPERATOR_REGISTRY


@OPERATOR_REGISTRY.register()
class PersianTokenizer(OperatorABC):
    """
    Rule-based tokenizer for Persian text.

    Features:
    - Word tokenization
    - Persian half-space preservation
    - Punctuation separation
    - Null value preservation
    - List or space-separated text output
    """

    TOKEN_PATTERN = re.compile(
        r"\w+(?:\u200c\w+)*|[^\w\s]",
        flags=re.UNICODE,
    )

    def __init__(self, output_format: str = "list"):
        super().__init__()

        if output_format not in ("list", "text"):
            raise ValueError(
                "output_format must be either 'list' or 'text'."
            )

        self.output_format = output_format

    def tokenize(self, text):
        """Split a text into tokens."""

        if not isinstance(text, str):
            return text

        tokens = self.TOKEN_PATTERN.findall(text)

        if self.output_format == "text":
            return " ".join(tokens)

        return tokens

    def run(
        self,
        storage,
        input_key: str,
        output_key: Optional[str] = None,
    ):
        dataframe = storage.read("dataframe")

        if input_key not in dataframe.columns:
            raise KeyError(
                f"Input column '{input_key}' does not exist."
            )

        if output_key is None:
            output_key = input_key

        if output_key != input_key:
            dataframe = dataframe.copy()

        dataframe[output_key] = dataframe[input_key].map(
            self.tokenize
        )

        storage.write(dataframe)

        self.logger.info(
            "PersianTokenizer processed column '%s'.",
            input_key,
        )

        return [output_key]
