
import re

try:
    from hazm import Lemmatizer
except ImportError:
    Lemmatizer = None

from dataflow.core import OperatorABC
from persian_dataflow.core.registry import OPERATOR_REGISTRY


@OPERATOR_REGISTRY.register()
class PersianLemmatizer(OperatorABC):
    """
    Persian text lemmatization operator powered by Hazm.
    """

    TOKEN_PATTERN = re.compile(
        r"\w+(?:\u200c\w+)*|[^\w\s]",
        flags=re.UNICODE,
    )

    def __init__(self, output_format="same"):
        super().__init__()

        if output_format not in ("same", "text", "list"):
            raise ValueError(
                "output_format must be 'same', 'text', or 'list'."
            )

        if Lemmatizer is None:
            raise ImportError(
                'PersianLemmatizer requires Hazm. Install it with: '
                'pip install "open-dataflow[persian]" '
                '(or pip install -e ".[persian]" from the source repository).'
            )

        self.output_format = output_format
        self.lemmatizer = Lemmatizer()

    def lemmatize_token(self, token):
        if not isinstance(token, str):
            return token

        return self.lemmatizer.lemmatize(token)

    def lemmatize_text(self, text):
        if not isinstance(text, str):
            return text

        tokens = self.TOKEN_PATTERN.findall(text)

        return [
            self.lemmatize_token(token)
            for token in tokens
        ]

    def lemmatize_value(self, value):
        if isinstance(value, str):
            tokens = self.lemmatize_text(value)
            input_was_text = True
        elif isinstance(value, list):
            tokens = [
                self.lemmatize_token(token)
                for token in value
            ]
            input_was_text = False
        else:
            return value

        output_format = self.output_format

        if output_format == "same":
            output_format = "text" if input_was_text else "list"

        if output_format == "text":
            return " ".join(str(token) for token in tokens)

        return tokens

    def run(self, storage, input_key, output_key=None):
        dataframe = storage.read("dataframe")

        if input_key not in dataframe.columns:
            raise KeyError(
                f"Input column '{input_key}' not found in dataframe."
            )

        if output_key is None:
            output_key = input_key

        if output_key != input_key:
            dataframe = dataframe.copy()

        dataframe[output_key] = dataframe[input_key].map(
            self.lemmatize_value
        )

        storage.write(dataframe)

        self.logger.info(
            f"PersianLemmatizer processed column '{input_key}'."
        )

        return [output_key]
