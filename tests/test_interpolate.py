import pytest

from prompttest.errors import InterpolateError
from prompttest.interpolate import (
    find_placeholders,
    interpolate,
    interpolate_value,
)


def test_replaces_placeholders():
    result = interpolate("Hello {{name}}, you have {{count}}.", {"name": "Ada", "count": 3})
    assert result == "Hello Ada, you have 3."


def test_allows_whitespace_inside_braces():
    assert interpolate("{{ name }}", {"name": "ok"}) == "ok"


def test_missing_variable_raises():
    with pytest.raises(InterpolateError, match="Missing template variable: title"):
        interpolate("Title: {{title}}", {"other": "x"})


def test_missing_variables_are_listed_once_in_order():
    with pytest.raises(InterpolateError, match="Missing template variables: a, b"):
        interpolate("{{a}} {{b}} {{a}}", {})


def test_unused_variables_are_ignored():
    assert interpolate("static", {"extra": "nope"}) == "static"


def test_find_placeholders_dedupes_and_preserves_order():
    assert find_placeholders("{{b}} then {{a}} and {{b}}") == ["b", "a"]


def test_interpolates_nested_dictionary():
    value = {"equals": "{{expected}}"}
    result = interpolate_value(value, {"expected": "bug"})
    assert result == {"equals": "bug"}


def test_interpolates_nested_list():
    value = [
        {"equals": "{{expected}}"},
        {"contains": "{{keyword}}"},
    ]
    result = interpolate_value(
        value,
        {"expected": "bug", "keyword": "login"},
    )
    assert result == [
        {"equals": "bug"},
        {"contains": "login"},
    ]


def test_preserves_non_string_values():
    value = {"min_chars": 5, "enabled": True}
    assert interpolate_value(value, {}) == value