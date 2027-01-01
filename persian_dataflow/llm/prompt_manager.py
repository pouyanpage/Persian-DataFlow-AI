
from __future__ import annotations

import re
from string import Formatter
from typing import Any


class PromptManager:
    """Manage and render reusable Persian and multilingual prompt templates."""

    def __init__(
        self,
        templates: dict[str, str] | None = None,
    ) -> None:
        self._templates: dict[str, str] = {}

        if templates is not None:
            if not isinstance(templates, dict):
                raise TypeError("templates must be a dictionary.")

            for name, template in templates.items():
                self.register(name, template)

    @staticmethod
    def _validate_name(name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Template name must be a non-empty string.")

    @staticmethod
    def _validate_template(template: str) -> None:
        if not isinstance(template, str) or not template.strip():
            raise ValueError("Template must be a non-empty string.")

        try:
            fields = list(Formatter().parse(template))
        except ValueError as exc:
            raise ValueError("Template contains invalid formatting syntax.") from exc

        for _, field_name, format_spec, conversion in fields:
            if field_name is None:
                continue

            if not field_name.isidentifier():
                raise ValueError(
                    f"Invalid template variable name: {field_name}"
                )

            if format_spec or conversion:
                raise ValueError(
                    "Format specifications and conversions are not supported."
                )

    def register(
        self,
        name: str,
        template: str,
        *,
        overwrite: bool = False,
    ) -> None:
        self._validate_name(name)
        self._validate_template(template)

        name = name.strip()

        if name in self._templates and not overwrite:
            raise ValueError(f"Template '{name}' already exists.")

        self._templates[name] = template

    def get(self, name: str) -> str:
        self._validate_name(name)

        try:
            return self._templates[name]
        except KeyError as exc:
            raise KeyError(f"Template '{name}' was not found.") from exc

    def render(
        self,
        name: str,
        variables: dict[str, Any] | None = None,
    ) -> str:
        template = self.get(name)

        if variables is None:
            variables = {}

        if not isinstance(variables, dict):
            raise TypeError("variables must be a dictionary.")

        required_variables = {
            field_name
            for _, field_name, _, _ in Formatter().parse(template)
            if field_name is not None
        }

        provided_variables = set(variables)

        missing = required_variables - provided_variables
        extra = provided_variables - required_variables

        if missing:
            raise ValueError(
                f"Missing template variables: {sorted(missing)}"
            )

        if extra:
            raise ValueError(
                f"Unexpected template variables: {sorted(extra)}"
            )

        for key, value in variables.items():
            if not isinstance(key, str):
                raise TypeError("Variable names must be strings.")

            if not isinstance(value, str):
                raise TypeError(
                    f"Value for variable '{key}' must be a string."
                )

        try:
            rendered = template.format_map(variables)
        except (KeyError, ValueError, IndexError) as exc:
            raise ValueError("Failed to render prompt template.") from exc

        if re.search(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}", rendered):
            raise ValueError("Rendered prompt contains unresolved variables.")

        return rendered

    def remove(self, name: str) -> bool:
        self._validate_name(name)
        return self._templates.pop(name.strip(), None) is not None

    def names(self) -> list[str]:
        return sorted(self._templates)

    def clear(self) -> None:
        self._templates.clear()

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._templates

    def __len__(self) -> int:
        return len(self._templates)
