
import time

import pytest

from persian_dataflow.llm.response_cache import LLMResponseCache


def test_cache_set_and_get():
    cache = LLMResponseCache()

    cache.set("سلام", "فارسی پاسخ بده", "سلام!")

    assert cache.get("سلام", "فارسی پاسخ بده") == "سلام!"


def test_cache_miss():
    cache = LLMResponseCache()

    assert cache.get("unknown", "system") is None


def test_cache_separates_system_prompts():
    cache = LLMResponseCache()

    cache.set("Hello", "English", "Hi!")
    cache.set("Hello", "Persian", "سلام!")

    assert cache.get("Hello", "English") == "Hi!"
    assert cache.get("Hello", "Persian") == "سلام!"


def test_cache_separates_models():
    cache = LLMResponseCache()

    cache.set("Hello", "system", "Response A", model="model-a")
    cache.set("Hello", "system", "Response B", model="model-b")

    assert cache.get("Hello", "system", model="model-a") == "Response A"
    assert cache.get("Hello", "system", model="model-b") == "Response B"


def test_cache_overwrite():
    cache = LLMResponseCache()

    cache.set("Hello", "system", "First")
    cache.set("Hello", "system", "Second")

    assert cache.get("Hello", "system") == "Second"
    assert len(cache) == 1


def test_cache_capacity_limit():
    cache = LLMResponseCache(max_size=2, ttl_seconds=None)

    cache.set("A", "system", "Response A")
    cache.set("B", "system", "Response B")
    cache.set("C", "system", "Response C")

    assert len(cache) == 2
    assert cache.get("A", "system") is None
    assert cache.get("B", "system") == "Response B"
    assert cache.get("C", "system") == "Response C"


def test_cache_uses_lru_eviction():
    cache = LLMResponseCache(max_size=2, ttl_seconds=None)

    cache.set("A", "system", "Response A")
    cache.set("B", "system", "Response B")

    # Access A, making B the least recently used.
    assert cache.get("A", "system") == "Response A"

    cache.set("C", "system", "Response C")

    assert cache.get("A", "system") == "Response A"
    assert cache.get("B", "system") is None
    assert cache.get("C", "system") == "Response C"


def test_cache_ttl_expiration():
    cache = LLMResponseCache(ttl_seconds=0.05)

    cache.set("Hello", "system", "Response")

    time.sleep(0.08)

    assert cache.get("Hello", "system") is None
    assert len(cache) == 0


def test_cleanup_expired():
    cache = LLMResponseCache(ttl_seconds=0.05)

    cache.set("A", "system", "Response A")
    cache.set("B", "system", "Response B")

    time.sleep(0.08)

    removed = cache.cleanup_expired()

    assert removed == 2
    assert len(cache) == 0


def test_delete_existing_entry():
    cache = LLMResponseCache()

    cache.set("Hello", "system", "Response")

    assert cache.delete("Hello", "system") is True
    assert cache.get("Hello", "system") is None


def test_delete_missing_entry():
    cache = LLMResponseCache()

    assert cache.delete("unknown", "system") is False


def test_clear_cache_and_statistics():
    cache = LLMResponseCache()

    cache.set("Hello", "system", "Response")
    cache.get("Hello", "system")
    cache.get("Unknown", "system")

    cache.clear()

    assert len(cache) == 0
    assert cache.stats() == {
        "size": 0,
        "max_size": 1000,
        "hits": 0,
        "misses": 0,
        "hit_rate": 0.0,
    }


def test_cache_statistics():
    cache = LLMResponseCache()

    cache.set("A", "system", "Response A")

    cache.get("A", "system")
    cache.get("Unknown", "system")
    cache.get("A", "system")

    stats = cache.stats()

    assert stats["hits"] == 2
    assert stats["misses"] == 1
    assert stats["size"] == 1
    assert stats["hit_rate"] == pytest.approx(2 / 3)


def test_invalid_max_size():
    with pytest.raises(ValueError):
        LLMResponseCache(max_size=0)

    with pytest.raises(TypeError):
        LLMResponseCache(max_size=True)


def test_invalid_ttl():
    with pytest.raises(ValueError):
        LLMResponseCache(ttl_seconds=0)

    with pytest.raises(TypeError):
        LLMResponseCache(ttl_seconds=True)


def test_invalid_cache_input_types():
    cache = LLMResponseCache()

    with pytest.raises(TypeError):
        cache.set(123, "system", "response")

    with pytest.raises(TypeError):
        cache.set("input", "system", 123)

    with pytest.raises(TypeError):
        cache.get("input", "system", model=123)


def test_no_ttl():
    cache = LLMResponseCache(ttl_seconds=None)

    cache.set("Hello", "system", "Response")

    assert cache.get("Hello", "system") == "Response"


def test_unicode_response():
    cache = LLMResponseCache()

    cache.set(
        "سلام",
        "فارسی پاسخ بده",
        "پاسخ آزمایشی فارسی",
    )

    assert cache.get("سلام", "فارسی پاسخ بده") == "پاسخ آزمایشی فارسی"
