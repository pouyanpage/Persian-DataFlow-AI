
import re
from typing import Iterable, Optional

from dataflow.core import OperatorABC
from persian_dataflow.core.registry import OPERATOR_REGISTRY


@OPERATOR_REGISTRY.register()
class PersianStopWordsRemover(OperatorABC):
    """
    Remove common Persian stopwords from text or tokenized data.
    """

    DEFAULT_STOPWORDS = frozenset({
        "از", "به", "با", "برای", "تا", "در", "بر", "را",
        "که", "و", "یا", "اما", "اگر", "چون", "پس",
        "این", "آن", "اینکه", "آنکه", "هم", "نیز",
        "من", "تو", "او", "ما", "شما", "آنها",
        "است", "هست", "بود", "باشد", "شد", "شود",
        "می", "نمی", "های", "ها", "تر", "ترین",
        "یک", "هر", "همه", "بسیار", "خیلی",
        "چه", "چرا", "چگونه", "کجا", "کی",
    })

    TOKEN_PATTERN = re.compile(r"\w+(?:\u200c\w+)*|[^\w\s]", re.UNICODE)

    def __init__(
        self,
        stopwords: Optional[Iterable[str]] = None,
        preserve_words: Optional[Iterable[str]] = None,
        output_format: str = "same",
    ):
        super().__init__()

        if output_format not in ("same", "text", "list"):
            raise ValueError(
                "output_format must be 'same', 'text', or 'list'."
            )

        self.stopwords = set(
            self.DEFAULT_STOPWORDS if stopwords is None else stopwords
        )
        self.preserve_words = set(preserve_words or [])
        self.stopwords.difference_update(self.preserve_words)
        self.output_format = output_format

    def remove_stopwords(self, value):
        if isinstance(value, str):
            tokens = self.TOKEN_PATTERN.findall(value)
            input_was_text = True
        elif isinstance(value, list):
            tokens = value
            input_was_text = False
        else:
            return value

        filtered = [
            token for token in tokens
            if not isinstance(token, str) or token not in self.stopwords
        ]

        output_format = self.output_format
        if output_format == "same":
            output_format = "text" if input_was_text else "list"

        if output_format == "text":
            return " ".join(str(token) for token in filtered)

        return filtered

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
            self.remove_stopwords
        )

        storage.write(dataframe)

        self.logger.info(
            f"PersianStopWordsRemover processed column '{input_key}'."
        )

        return [output_key]
