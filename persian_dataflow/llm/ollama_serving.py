
from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dataflow.core.llm_serving import LLMServingABC


class OllamaServing(LLMServingABC):
    """
    Local LLM serving through the Ollama HTTP API.
    """

    def __init__(
        self,
        model: str = "qwen3-local",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 300.0,
        temperature: float = 0.7,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")

        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")

        if timeout <= 0:
            raise ValueError("timeout must be positive.")

        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2.")

        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self._started = False
        self._closed = False

    def _request(
        self,
        endpoint: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{endpoint}"

        data = None
        headers = {}

        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = Request(
            url,
            data=data,
            headers=headers,
            method="POST" if payload is not None else "GET",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))

        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Ollama HTTP error {exc.code}: {detail}"
            ) from exc

        except URLError as exc:
            raise ConnectionError(
                "Cannot connect to Ollama. "
                "Make sure Ollama is running on "
                f"{self.base_url}. Details: {exc}"
            ) from exc

        except TimeoutError as exc:
            raise TimeoutError(
                "Ollama request timed out."
            ) from exc

        if not isinstance(result, dict):
            raise RuntimeError("Invalid response received from Ollama.")

        return result

    def start_serving(self) -> None:
        if self._closed:
            raise RuntimeError("OllamaServing is closed.")

        result = self._request("/api/tags")

        models = result.get("models", [])

        available_models = [
            item.get("name")
            for item in models
            if isinstance(item, dict)
        ]

        if self.model not in available_models:
            raise RuntimeError(
                f"Model '{self.model}' was not found in Ollama. "
                f"Available models: {available_models}"
            )

        self._started = True

    def generate_from_input(
        self,
        user_inputs: list[str],
        system_prompt: str,
    ) -> list[str]:

        if self._closed:
            raise RuntimeError("OllamaServing is closed.")

        if not isinstance(user_inputs, list):
            raise TypeError("user_inputs must be a list.")

        if not all(
            isinstance(item, str) and item.strip()
            for item in user_inputs
        ):
            raise ValueError(
                "All user inputs must be non-empty strings."
            )

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError(
                "system_prompt must be a non-empty string."
            )

        if not user_inputs:
            return []

        if not self._started:
            self.start_serving()

        responses: list[str] = []

        for user_input in user_inputs:
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_input,
                    },
                ],
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                },
            }

            result = self._request("/api/chat", payload)

            message = result.get("message")

            if not isinstance(message, dict):
                raise RuntimeError(
                    "Ollama returned an invalid message."
                )

            content = message.get("content")

            if not isinstance(content, str):
                raise RuntimeError(
                    "Ollama returned an invalid response content."
                )

            responses.append(content)

        return responses

    def load_model(
        self,
        model_name_or_path: str,
        **kwargs: Any,
    ) -> None:
        if not isinstance(model_name_or_path, str):
            raise TypeError("Model name must be a string.")

        if not model_name_or_path.strip():
            raise ValueError("Model name cannot be empty.")

        self.model = model_name_or_path.strip()
        self._started = False

    def cleanup(self) -> None:
        self._started = False
        self._closed = True
