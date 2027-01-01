
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RAGConfig:
    """
    Configuration for Retrieval-Augmented Generation.
    """

    top_k: int = 5
    min_score: float | None = None

    system_prompt: str = (
        "تو یک دستیار هوشمند فارسی‌زبان هستی. "
        "پاسخ را فقط بر اساس اسناد ارائه‌شده تولید کن. "
        "اگر اطلاعات کافی در اسناد وجود ندارد، "
        "صادقانه اعلام کن که پاسخ در منابع موجود نیست. "
        "از ساختن اطلاعات یا منابع غیرواقعی خودداری کن. "
        "پاسخ را دقیق، روشن و به زبان فارسی ارائه بده."
    )

    context_separator: str = "\n\n"

    def __post_init__(self) -> None:
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        if self.min_score is not None:
            if isinstance(self.min_score, bool):
                raise TypeError("min_score must be numeric or None.")

            if not isinstance(self.min_score, (int, float)):
                raise TypeError("min_score must be numeric or None.")

            if not 0.0 <= self.min_score <= 1.0:
                raise ValueError(
                    "min_score must be between 0 and 1."
                )

        if (
            not isinstance(self.system_prompt, str)
            or not self.system_prompt.strip()
        ):
            raise ValueError(
                "system_prompt must be a non-empty string."
            )

        if (
            not isinstance(self.context_separator, str)
            or not self.context_separator
        ):
            raise ValueError(
                "context_separator must be a non-empty string."
            )
