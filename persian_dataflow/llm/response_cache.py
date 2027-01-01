
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any


class LLMResponseCache:
    """In-memory cache for LLM responses with TTL and capacity limits."""

    def __init__(
        self,
        max_size: int = 1000,
        ttl_seconds: float | None = 3600,
    ) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int):
            raise TypeError("max_size must be an integer.")

        if max_size <= 0:
            raise ValueError("max_size must be greater than zero.")

        if ttl_seconds is not None:
            if isinstance(ttl_seconds, bool) or not isinstance(
                ttl_seconds, (int, float)
            ):
                raise TypeError("ttl_seconds must be a number or None.")

            if ttl_seconds <= 0:
                raise ValueError("ttl_seconds must be greater than zero.")

        self.max_size = max_size
        self.ttl_seconds = (
            float(ttl_seconds) if ttl_seconds is not None else None
        )

        self._cache: OrderedDict[
            str, tuple[str, float | None]
        ] = OrderedDict()

        self._hits = 0
        self._misses = 0

    @staticmethod
    def _make_key(
        user_input: str,
        system_prompt: str,
        model: str | None = None,
    ) -> str:
        """Create a stable hash for an LLM request."""

        if not isinstance(user_input, str):
            raise TypeError("user_input must be a string.")

        if not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string.")

        if model is not None and not isinstance(model, str):
            raise TypeError("model must be a string or None.")

        payload = {
            "user_input": user_input,
            "system_prompt": system_prompt,
            "model": model,
        }

        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def set(
        self,
        user_input: str,
        system_prompt: str,
        response: str,
        model: str | None = None,
    ) -> None:
        """Store an LLM response."""

        if not isinstance(response, str):
            raise TypeError("response must be a string.")

        key = self._make_key(
            user_input=user_input,
            system_prompt=system_prompt,
            model=model,
        )

        expires_at = (
            time.monotonic() + self.ttl_seconds
            if self.ttl_seconds is not None
            else None
        )

        self._cache.pop(key, None)
        self._cache[key] = (response, expires_at)

        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)

    def get(
        self,
        user_input: str,
        system_prompt: str,
        model: str | None = None,
    ) -> str | None:
        """Retrieve a cached response, or None on a cache miss."""

        key = self._make_key(
            user_input=user_input,
            system_prompt=system_prompt,
            model=model,
        )

        entry = self._cache.get(key)

        if entry is None:
            self._misses += 1
            return None

        response, expires_at = entry

        if expires_at is not None and time.monotonic() >= expires_at:
            del self._cache[key]
            self._misses += 1
            return None

        self._cache.move_to_end(key)
        self._hits += 1

        return response

    def delete(
        self,
        user_input: str,
        system_prompt: str,
        model: str | None = None,
    ) -> bool:
        """Delete a cached response."""

        key = self._make_key(
            user_input=user_input,
            system_prompt=system_prompt,
            model=model,
        )

        return self._cache.pop(key, None) is not None

    def clear(self) -> None:
        """Clear all cached responses and statistics."""

        self._cache.clear()
        self._hits = 0
        self._misses = 0

    def cleanup_expired(self) -> int:
        """Remove expired entries and return the number removed."""

        now = time.monotonic()
        expired_keys = [
            key
            for key, (_, expires_at) in self._cache.items()
            if expires_at is not None and now >= expires_at
        ]

        for key in expired_keys:
            del self._cache[key]

        return len(expired_keys)

    def stats(self) -> dict[str, Any]:
        """Return cache statistics."""

        self.cleanup_expired()

        total_requests = self._hits + self._misses

        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": (
                self._hits / total_requests
                if total_requests
                else 0.0
            ),
        }

    def __len__(self) -> int:
        return len(self._cache)
