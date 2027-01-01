
import pytest

from dataflow.core.llm_serving import LLMServingABC

from persian_dataflow.llm import LLMManager, LLMResponseCache


class FakeLLMServing(LLMServingABC):
    def __init__(self):
        self.calls = []

    def generate_from_input(self, user_inputs, system_prompt):
        self.calls.append({
            "inputs": user_inputs.copy(),
            "system_prompt": system_prompt,
        })
        return [f"Response: {text}" for text in user_inputs]

    def start_serving(self):
        pass

    def cleanup(self):
        pass


@pytest.fixture
def setup_manager():
    serving = FakeLLMServing()
    cache = LLMResponseCache()
    manager = LLMManager(
        serving=serving,
        response_cache=cache,
        model="test-model",
    )
    return serving, cache, manager


def test_first_request_calls_llm(setup_manager):
    serving, _, manager = setup_manager

    result = manager.generate(["Hello"], "system")

    assert result == ["Response: Hello"]
    assert len(serving.calls) == 1


def test_repeated_request_uses_cache(setup_manager):
    serving, cache, manager = setup_manager

    first = manager.generate(["Hello"], "system")
    second = manager.generate(["Hello"], "system")

    assert first == second
    assert len(serving.calls) == 1
    assert cache.stats()["hits"] == 1


def test_multiple_requests_use_cache(setup_manager):
    serving, _, manager = setup_manager

    manager.generate(["A", "B"], "system")
    result = manager.generate(["A", "B"], "system")

    assert result == ["Response: A", "Response: B"]
    assert len(serving.calls) == 1


def test_only_missing_inputs_call_llm(setup_manager):
    serving, _, manager = setup_manager

    manager.generate(["A", "B"], "system")
    result = manager.generate(["A", "C"], "system")

    assert result == ["Response: A", "Response: C"]
    assert len(serving.calls) == 2
    assert serving.calls[1]["inputs"] == ["C"]


def test_duplicate_inputs_are_generated_once(setup_manager):
    serving, _, manager = setup_manager

    result = manager.generate(
        ["A", "A", "B", "A"],
        "system",
    )

    assert result == [
        "Response: A",
        "Response: A",
        "Response: B",
        "Response: A",
    ]

    assert len(serving.calls) == 1
    assert serving.calls[0]["inputs"] == ["A", "B"]


def test_cache_separates_system_prompts(setup_manager):
    serving, _, manager = setup_manager

    manager.generate(["Hello"], "system A")
    manager.generate(["Hello"], "system B")

    assert len(serving.calls) == 2


def test_cache_separates_models():
    serving = FakeLLMServing()
    cache = LLMResponseCache()

    manager_a = LLMManager(serving, cache, model="model-a")
    manager_b = LLMManager(serving, cache, model="model-b")

    manager_a.generate(["Hello"], "system")
    manager_b.generate(["Hello"], "system")

    assert len(serving.calls) == 2


def test_cache_disabled_preserves_generation():
    serving = FakeLLMServing()
    manager = LLMManager(serving)

    manager.generate(["Hello"], "system")
    manager.generate(["Hello"], "system")

    assert len(serving.calls) == 2


def test_empty_input_does_not_call_llm(setup_manager):
    serving, _, manager = setup_manager

    assert manager.generate([], "system") == []
    assert serving.calls == []


def test_cleanup_with_cache(setup_manager):
    serving, _, manager = setup_manager

    manager.generate(["Hello"], "system")
    manager.cleanup()

    assert manager.is_closed
    assert serving.calls

    with pytest.raises(RuntimeError):
        manager.generate(["Hello"], "system")
