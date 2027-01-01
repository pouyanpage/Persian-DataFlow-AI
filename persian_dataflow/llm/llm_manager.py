
from __future__ import annotations

from typing import Any

from dataflow.core.llm_serving import LLMServingABC
from persian_dataflow.llm.response_cache import LLMResponseCache


class LLMManager:
    """
    Manage an upstream DataFlow LLM serving instance.

    Supports optional response caching while keeping
    provider dependencies optional and lazy-loaded.
    """

    def __init__(
        self,
        serving: LLMServingABC,
        response_cache: LLMResponseCache | None = None,
        model: str | None = None,
    ) -> None:
        if not isinstance(serving, LLMServingABC):
            raise TypeError(
                "serving must be an instance of LLMServingABC."
            )

        if (
            response_cache is not None
            and not isinstance(response_cache, LLMResponseCache)
        ):
            raise TypeError(
                "response_cache must be an LLMResponseCache instance."
            )

        if model is not None:
            if not isinstance(model, str) or not model.strip():
                raise ValueError(
                    "model must be a non-empty string or None."
                )

        self.serving = serving
        self.response_cache = response_cache
        self.model = model
        self._closed = False

    @classmethod
    def from_litellm(
        cls,
        response_cache: LLMResponseCache | None = None,
        **serving_kwargs: Any,
    ) -> LLMManager:
        """
        Create an LLM manager using upstream LiteLLMServing.
        """

        try:
            from dataflow.serving.lite_llm_serving import LiteLLMServing

        except ImportError as exc:
            raise ImportError(
                "LiteLLM dependencies are missing. "
                "Install them with: pip install -e '.[litellm]'"
            ) from exc

        serving_kwargs.setdefault("validate_on_init", False)

        model = serving_kwargs.get("model")

        serving = LiteLLMServing(**serving_kwargs)

        return cls(
            serving=serving,
            response_cache=response_cache,
            model=model,
        )

    def generate(
        self,
        user_inputs: list[str],
        system_prompt: str,
    ) -> list[str]:
        """
        Generate responses, using cache when enabled.
        """

        if self._closed:
            raise RuntimeError("LLMManager is closed.")

        if not isinstance(user_inputs, list):
            raise TypeError(
                "user_inputs must be a list of strings."
            )

        if not all(
            isinstance(item, str) and item.strip()
            for item in user_inputs
        ):
            raise ValueError(
                "All user_inputs must be non-empty strings."
            )

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError(
                "system_prompt must be a non-empty string."
            )

        if not user_inputs:
            return []

        if self.response_cache is None:
            return self._generate_uncached(
                user_inputs,
                system_prompt,
            )

        results: list[str | None] = [None] * len(user_inputs)
        missing_inputs: dict[str, list[int]] = {}

        for index, user_input in enumerate(user_inputs):
            cached = self.response_cache.get(
                user_input=user_input,
                system_prompt=system_prompt,
                model=self.model,
            )

            if cached is not None:
                results[index] = cached
            else:
                missing_inputs.setdefault(
                    user_input,
                    [],
                ).append(index)

        if missing_inputs:
            unique_inputs = list(missing_inputs)

            generated = self._generate_uncached(
                unique_inputs,
                system_prompt,
            )

            for user_input, response in zip(
                unique_inputs,
                generated,
            ):
                self.response_cache.set(
                    user_input=user_input,
                    system_prompt=system_prompt,
                    response=response,
                    model=self.model,
                )

                for index in missing_inputs[user_input]:
                    results[index] = response

        if any(response is None for response in results):
            raise RuntimeError(
                "Failed to resolve all LLM responses."
            )

        return [response for response in results if response is not None]

    def _generate_uncached(
        self,
        user_inputs: list[str],
        system_prompt: str,
    ) -> list[str]:
        responses = self.serving.generate_from_input(
            user_inputs=user_inputs,
            system_prompt=system_prompt,
        )

        if not isinstance(responses, list):
            raise TypeError(
                "LLM serving must return a list of responses."
            )

        if len(responses) != len(user_inputs):
            raise ValueError(
                "LLM serving returned an unexpected number of responses."
            )

        for index, response in enumerate(responses):
            if not isinstance(response, str):
                raise TypeError(
                    f"Response at index {index} must be a string."
                )

            if response.startswith("Error:"):
                raise RuntimeError(
                    f"LLM generation failed at index {index}: {response}"
                )

        return responses

    def cleanup(self) -> None:
        """
        Release resources held by the serving instance.
        """

        if self._closed:
            return

        self.serving.cleanup()
        self._closed = True

    @property
    def is_closed(self) -> bool:
        return self._closed
