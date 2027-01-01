
from __future__ import annotations

from typing import Any

import pandas as pd

from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage

from persian_dataflow.core.registry import OPERATOR_REGISTRY
from persian_dataflow.llm import (
    LLMManager,
    PromptManager,
    ResponseHandler,
)


@OPERATOR_REGISTRY.register()
class LLMTextGenerator(OperatorABC):
    """Generate text for DataFrame rows using an LLM service."""

    def __init__(
        self,
        llm_manager: LLMManager,
        text_column: str,
        output_column: str = "generated_text",
        system_prompt: str = "You are a helpful assistant. Answer in Persian.",
        prompt_template: str = "{text}",
        batch_size: int = 8,
        response_handler: ResponseHandler | None = None,
    ) -> None:
        super().__init__()

        if not isinstance(llm_manager, LLMManager):
            raise TypeError("llm_manager must be an LLMManager instance.")

        if not isinstance(text_column, str) or not text_column.strip():
            raise ValueError("text_column must be a non-empty string.")

        if not isinstance(output_column, str) or not output_column.strip():
            raise ValueError("output_column must be a non-empty string.")

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string.")

        if not isinstance(prompt_template, str) or not prompt_template.strip():
            raise ValueError("prompt_template must be a non-empty string.")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer.")

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        if response_handler is not None and not isinstance(
            response_handler,
            ResponseHandler,
        ):
            raise TypeError(
                "response_handler must be a ResponseHandler instance."
            )

        self.llm_manager = llm_manager
        self.text_column = text_column.strip()
        self.output_column = output_column.strip()
        self.system_prompt = system_prompt
        self.prompt_template = prompt_template
        self.batch_size = batch_size

        self.response_handler = (
            response_handler
            if response_handler is not None
            else ResponseHandler()
        )

        self.prompt_manager = PromptManager(
            templates={
                "generation": self.prompt_template,
            }
        )

        self.last_report: dict[str, Any] | None = None

    def _build_prompt(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("Prompt input must be a string.")

        return self.prompt_manager.render(
            "generation",
            {"text": text},
        )

    def _generate_batch(self, prompts: list[str]) -> list[str]:
        responses = self.llm_manager.generate(
            user_inputs=prompts,
            system_prompt=self.system_prompt,
        )

        return self.response_handler.clean_many(responses)

    def run(
        self,
        storage: DataFlowStorage,
        **kwargs: Any,
    ) -> pd.DataFrame:
        dataframe = storage.read("dataframe")

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Storage must return a pandas DataFrame.")

        if self.text_column not in dataframe.columns:
            raise ValueError(
                f"Input column '{self.text_column}' was not found."
            )

        if dataframe[self.text_column].isna().any():
            raise ValueError(
                f"Input column '{self.text_column}' contains missing values."
            )

        if not all(
            isinstance(value, str) and value.strip()
            for value in dataframe[self.text_column]
        ):
            raise ValueError(
                f"All values in '{self.text_column}' must be non-empty strings."
            )

        result = dataframe.copy(deep=True)

        if result.empty:
            result[self.output_column] = pd.Series(
                index=result.index,
                dtype="object",
            )

            storage.write(result)

            self.last_report = {
                "input_rows": 0,
                "generated_rows": 0,
                "batch_size": self.batch_size,
            }

            return result

        texts = result[self.text_column].tolist()
        generated: list[str] = []

        for start in range(0, len(texts), self.batch_size):
            batch_texts = texts[start : start + self.batch_size]

            prompts = [
                self._build_prompt(text)
                for text in batch_texts
            ]

            generated.extend(
                self._generate_batch(prompts)
            )

        if len(generated) != len(result):
            raise ValueError(
                "Generated response count does not match input rows."
            )

        result[self.output_column] = generated

        storage.write(result)

        self.last_report = {
            "input_rows": len(result),
            "generated_rows": len(generated),
            "batch_size": self.batch_size,
        }

        return result
