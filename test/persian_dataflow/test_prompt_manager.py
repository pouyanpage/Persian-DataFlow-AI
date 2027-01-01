
import pytest

from persian_dataflow.llm.prompt_manager import PromptManager


def test_manager_initialization():
    manager = PromptManager()

    assert len(manager) == 0
    assert manager.names() == []


def test_manager_initialization_with_templates():
    manager = PromptManager(
        templates={
            "greeting": "سلام {name}",
            "question": "سؤال: {question}",
        }
    )

    assert len(manager) == 2
    assert "greeting" in manager
    assert "question" in manager


def test_register_template():
    manager = PromptManager()

    manager.register("greeting", "سلام {name}")

    assert manager.get("greeting") == "سلام {name}"
    assert len(manager) == 1


def test_register_duplicate_template():
    manager = PromptManager()
    manager.register("greeting", "سلام {name}")

    with pytest.raises(ValueError, match="already exists"):
        manager.register("greeting", "درود {name}")


def test_register_template_with_overwrite():
    manager = PromptManager()
    manager.register("greeting", "سلام {name}")

    manager.register(
        "greeting",
        "درود {name}",
        overwrite=True,
    )

    assert manager.get("greeting") == "درود {name}"


def test_render_persian_prompt():
    manager = PromptManager()
    manager.register(
        "sentiment",
        "احساس متن زیر را تحلیل کن: {text}",
    )

    result = manager.render(
        "sentiment",
        {"text": "این محصول بسیار عالی است."},
    )

    assert result == "احساس متن زیر را تحلیل کن: این محصول بسیار عالی است."


def test_render_multiple_variables():
    manager = PromptManager()
    manager.register(
        "summary",
        "متن: {text}\nزبان پاسخ: {language}",
    )

    result = manager.render(
        "summary",
        {
            "text": "هوش مصنوعی",
            "language": "فارسی",
        },
    )

    assert "هوش مصنوعی" in result
    assert "فارسی" in result


def test_render_missing_variable():
    manager = PromptManager()
    manager.register("greeting", "سلام {name}")

    with pytest.raises(ValueError, match="Missing template variables"):
        manager.render("greeting", {})


def test_render_unexpected_variable():
    manager = PromptManager()
    manager.register("greeting", "سلام {name}")

    with pytest.raises(ValueError, match="Unexpected template variables"):
        manager.render(
            "greeting",
            {
                "name": "علی",
                "age": "25",
            },
        )


def test_render_rejects_non_string_variable():
    manager = PromptManager()
    manager.register("greeting", "سلام {name}")

    with pytest.raises(TypeError, match="must be a string"):
        manager.render("greeting", {"name": 123})


def test_render_rejects_non_dictionary_variables():
    manager = PromptManager()
    manager.register("greeting", "سلام {name}")

    with pytest.raises(TypeError, match="variables must be a dictionary"):
        manager.render("greeting", ["علی"])


def test_render_without_variables():
    manager = PromptManager()
    manager.register("simple", "به هوش مصنوعی خوش آمدید.")

    assert manager.render("simple") == "به هوش مصنوعی خوش آمدید."


def test_register_rejects_invalid_template_name():
    manager = PromptManager()

    with pytest.raises(ValueError, match="Template name"):
        manager.register("", "سلام")


def test_register_rejects_empty_template():
    manager = PromptManager()

    with pytest.raises(ValueError, match="Template must be"):
        manager.register("empty", "   ")


def test_register_rejects_invalid_variable_name():
    manager = PromptManager()

    with pytest.raises(ValueError, match="Invalid template variable"):
        manager.register("invalid", "سلام {user.name}")


def test_register_rejects_format_specification():
    manager = PromptManager()

    with pytest.raises(ValueError, match="Format specifications"):
        manager.register("invalid", "عدد: {number:.2f}")


def test_get_unknown_template():
    manager = PromptManager()

    with pytest.raises(KeyError, match="was not found"):
        manager.get("unknown")


def test_remove_template():
    manager = PromptManager()
    manager.register("greeting", "سلام {name}")

    result = manager.remove("greeting")

    assert result is True
    assert len(manager) == 0
    assert "greeting" not in manager


def test_remove_unknown_template():
    manager = PromptManager()

    assert manager.remove("unknown") is False


def test_names_returns_sorted_names():
    manager = PromptManager(
        templates={
            "zebra": "قالب اول",
            "apple": "قالب دوم",
            "middle": "قالب سوم",
        }
    )

    assert manager.names() == ["apple", "middle", "zebra"]


def test_clear_templates():
    manager = PromptManager(
        templates={
            "first": "قالب اول",
            "second": "قالب دوم",
        }
    )

    manager.clear()

    assert len(manager) == 0
    assert manager.names() == []


def test_contains_template():
    manager = PromptManager()
    manager.register("greeting", "سلام")

    assert "greeting" in manager
    assert "unknown" not in manager
    assert 123 not in manager