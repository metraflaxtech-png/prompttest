"""Assertions that score a model response against a case's expect list."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_FENCED_JSON = re.compile(
    r"^```(?:json)?\s*\n(.*)\n```\s*$",
    re.DOTALL | re.IGNORECASE,
)


@dataclass(frozen=True)
class AssertionResult:
    name: str
    passed: bool
    message: str


def run_assertions(output: str, expect: list[dict[str, Any]]) -> list[AssertionResult]:
    """Run every assertion in *expect* against *output*."""
    results: list[AssertionResult] = []
    if not isinstance(expect, list):
        return [
            AssertionResult(
                name="expect",
                passed=False,
                message="`expect` must be a list of assertion mappings",
            )
        ]
    if not expect:
        return [
            AssertionResult(
                name="expect",
                passed=False,
                message="`expect` must contain at least one assertion",
            )
        ]

    for index, item in enumerate(expect):
        if not isinstance(item, dict) or not item:
            results.append(
                AssertionResult(
                    name=f"expect[{index}]",
                    passed=False,
                    message="each `expect` item must be a non-empty mapping, "
                    "e.g. `{contains: bug}`",
                )
            )
            continue
        for key, value in item.items():
            checker = _ASSERTIONS.get(key)
            if checker is None:
                known = ", ".join(sorted(_ASSERTIONS))
                results.append(
                    AssertionResult(
                        name=key,
                        passed=False,
                        message=f"unknown assertion '{key}' (known: {known})",
                    )
                )
            else:
                results.append(checker(output, value))
    return results


def _as_str(value: Any) -> str:
    return value if isinstance(value, str) else str(value)


def _preview(text: str, limit: int = 200) -> str:
    text = text.replace("\n", "\\n")
    if len(text) > limit:
        return text[:limit] + "..."
    return text


def _contains(output: str, value: Any) -> AssertionResult:
    if isinstance(value, list):
        return AssertionResult(
            "contains",
            False,
            "contains expects a string; use contains_all or contains_any for lists",
        )
    needle = _as_str(value)
    if needle in output:
        return AssertionResult("contains", True, f"found {needle!r}")
    return AssertionResult(
        "contains",
        False,
        f"expected {needle!r} to appear in output: {_preview(output)!r}",
    )


def _not_contains(output: str, value: Any) -> AssertionResult:
    if isinstance(value, list):
        return AssertionResult(
            "not_contains",
            False,
            "not_contains expects a string; list items are not checked individually",
        )
    needle = _as_str(value)
    if needle not in output:
        return AssertionResult("not_contains", True, f"did not find {needle!r}")
    return AssertionResult(
        "not_contains",
        False,
        f"expected {needle!r} not to appear in output: {_preview(output)!r}",
    )


def _contains_all(output: str, value: Any) -> AssertionResult:
    if not isinstance(value, list) or not value:
        return AssertionResult(
            "contains_all", False, "contains_all expects a non-empty list of strings"
        )
    missing = [item for item in value if _as_str(item) not in output]
    if not missing:
        return AssertionResult("contains_all", True, "found all expected substrings")
    shown = ", ".join(repr(_as_str(item)) for item in missing)
    return AssertionResult(
        "contains_all",
        False,
        f"missing {shown} in output: {_preview(output)!r}",
    )


def _contains_any(output: str, value: Any) -> AssertionResult:
    if not isinstance(value, list) or not value:
        return AssertionResult(
            "contains_any", False, "contains_any expects a non-empty list of strings"
        )
    for item in value:
        if _as_str(item) in output:
            return AssertionResult(
                "contains_any", True, f"found {_as_str(item)!r}"
            )
    options = ", ".join(repr(_as_str(item)) for item in value)
    return AssertionResult(
        "contains_any",
        False,
        f"expected one of {options} in output: {_preview(output)!r}",
    )


def _regex(output: str, value: Any) -> AssertionResult:
    pattern = _as_str(value)
    try:
        compiled = re.compile(pattern, re.MULTILINE)
    except re.error as exc:
        return AssertionResult("regex", False, f"invalid regex {pattern!r}: {exc}")
    if compiled.search(output):
        return AssertionResult("regex", True, f"matched {pattern!r}")
    return AssertionResult(
        "regex",
        False,
        f"regex {pattern!r} did not match output: {_preview(output)!r}",
    )


def _equals(output: str, value: Any) -> AssertionResult:
    expected = _as_str(value).strip()
    actual = output.strip()
    if actual == expected:
        return AssertionResult("equals", True, "output matched")
    return AssertionResult(
        "equals",
        False,
        f"expected {expected!r}, got {actual!r}",
    )


def _equals_exact(output: str, value: Any) -> AssertionResult:
    expected = _as_str(value)
    if output == expected:
        return AssertionResult("equals_exact", True, "output matched exactly")
    return AssertionResult(
        "equals_exact",
        False,
        f"expected {expected!r}, got {output!r}",
    )


def _equals_ignore_case(output: str, value: Any) -> AssertionResult:
    expected = _as_str(value).strip()
    actual = output.strip()
    if actual.lower() == expected.lower():
        return AssertionResult("equals_ignore_case", True, "output matched")
    return AssertionResult(
        "equals_ignore_case",
        False,
        f"expected {expected!r} (ignore case), got {actual!r}",
    )


def _starts_with(output: str, value: Any) -> AssertionResult:
    prefix = _as_str(value)
    if output.startswith(prefix) or output.lstrip().startswith(prefix):
        return AssertionResult("starts_with", True, f"starts with {prefix!r}")
    return AssertionResult(
        "starts_with",
        False,
        f"expected output to start with {prefix!r}: {_preview(output)!r}",
    )


def _ends_with(output: str, value: Any) -> AssertionResult:
    suffix = _as_str(value)
    if output.endswith(suffix) or output.rstrip().endswith(suffix):
        return AssertionResult("ends_with", True, f"ends with {suffix!r}")
    return AssertionResult(
        "ends_with",
        False,
        f"expected output to end with {suffix!r}: {_preview(output)!r}",
    )


def _min_chars(output: str, value: Any) -> AssertionResult:
    try:
        minimum = int(value)
    except (TypeError, ValueError):
        return AssertionResult("min_chars", False, "min_chars expects an integer")
    length = len(output)
    if length >= minimum:
        return AssertionResult("min_chars", True, f"length {length} >= {minimum}")
    return AssertionResult(
        "min_chars",
        False,
        f"output is {length} character(s); expected at least {minimum}",
    )


def _max_chars(output: str, value: Any) -> AssertionResult:
    try:
        maximum = int(value)
    except (TypeError, ValueError):
        return AssertionResult("max_chars", False, "max_chars expects an integer")
    length = len(output)
    if length <= maximum:
        return AssertionResult("max_chars", True, f"length {length} <= {maximum}")
    return AssertionResult(
        "max_chars",
        False,
        f"output is {length} character(s); expected at most {maximum}",
    )


def _min_words(output: str, value: Any) -> AssertionResult:
    try:
        minimum = int(value)
    except (TypeError, ValueError):
        return AssertionResult("min_words", False, "min_words expects an integer")
    count = len(output.split())
    if count >= minimum:
        return AssertionResult("min_words", True, f"{count} word(s) >= {minimum}")
    return AssertionResult(
        "min_words",
        False,
        f"output has {count} word(s); expected at least {minimum}",
    )


def _max_words(output: str, value: Any) -> AssertionResult:
    try:
        maximum = int(value)
    except (TypeError, ValueError):
        return AssertionResult("max_words", False, "max_words expects an integer")
    count = len(output.split())
    if count <= maximum:
        return AssertionResult("max_words", True, f"{count} word(s) <= {maximum}")
    return AssertionResult(
        "max_words",
        False,
        f"output has {count} word(s); expected at most {maximum}",
    )


def _not_empty(output: str, value: Any) -> AssertionResult:
    should_be_nonempty = bool(value)
    empty = output.strip() == ""
    if should_be_nonempty and empty:
        return AssertionResult("not_empty", False, "output was empty")
    if not should_be_nonempty and not empty:
        return AssertionResult(
            "not_empty",
            False,
            f"expected empty output, got {_preview(output)!r}",
        )
    return AssertionResult("not_empty", True, "ok")


def _one_of(output: str, value: Any) -> AssertionResult:
    if not isinstance(value, list) or not value:
        return AssertionResult("one_of", False, "one_of expects a non-empty list")
    actual = output.strip()
    options = [_as_str(item) for item in value]
    if actual in options:
        return AssertionResult("one_of", True, f"output was {actual!r}")
    shown = ", ".join(repr(item) for item in options)
    return AssertionResult(
        "one_of",
        False,
        f"expected one of {shown}, got {actual!r}",
    )


def _strip_json_candidate(output: str) -> str:
    text = output.strip()
    match = _FENCED_JSON.match(text)
    if match:
        return match.group(1).strip()
    return text


def _parse_json(output: str) -> Any:
    candidates = [_strip_json_candidate(output)]
    raw = output.strip()
    if raw not in candidates:
        candidates.append(raw)
    last_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def _is_json(output: str, value: Any) -> AssertionResult:
    should_be_json = bool(value)
    try:
        _parse_json(output)
        is_json = True
        error = ""
    except json.JSONDecodeError as exc:
        is_json = False
        error = str(exc)
    if should_be_json and not is_json:
        return AssertionResult(
            "is_json",
            False,
            f"output is not valid JSON ({error}): {_preview(output)!r}",
        )
    if not should_be_json and is_json:
        return AssertionResult("is_json", False, "expected output not to be valid JSON")
    return AssertionResult("is_json", True, "ok")


def _json_has(output: str, value: Any) -> AssertionResult:
    if not isinstance(value, dict) or not value:
        return AssertionResult(
            "json_has",
            False,
            "json_has expects a mapping of keys to expected values",
        )
    try:
        parsed = _parse_json(output)
    except json.JSONDecodeError as exc:
        return AssertionResult(
            "json_has",
            False,
            f"output is not valid JSON ({exc}): {_preview(output)!r}",
        )
    if not isinstance(parsed, dict):
        return AssertionResult(
            "json_has",
            False,
            f"expected a JSON object, got {type(parsed).__name__}",
        )
    missing = [key for key in value if key not in parsed]
    mismatches = [
        key
        for key, expected in value.items()
        if key in parsed and parsed[key] != expected
    ]
    if missing or mismatches:
        parts: list[str] = []
        if missing:
            parts.append("missing keys: " + ", ".join(repr(k) for k in missing))
        if mismatches:
            detail = ", ".join(
                f"{key!r}: expected {value[key]!r}, got {parsed[key]!r}"
                for key in mismatches
            )
            parts.append(detail)
        return AssertionResult("json_has", False, "; ".join(parts))
    return AssertionResult("json_has", True, "JSON object had the expected values")


_ASSERTIONS: dict[str, Callable[[str, Any], AssertionResult]] = {
    "contains": _contains,
    "not_contains": _not_contains,
    "contains_all": _contains_all,
    "contains_any": _contains_any,
    "regex": _regex,
    "equals": _equals,
    "equals_exact": _equals_exact,
    "equals_ignore_case": _equals_ignore_case,
    "starts_with": _starts_with,
    "ends_with": _ends_with,
    "min_chars": _min_chars,
    "max_chars": _max_chars,
    "min_words": _min_words,
    "max_words": _max_words,
    "not_empty": _not_empty,
    "one_of": _one_of,
    "is_json": _is_json,
    "json_has": _json_has,
}

KNOWN_ASSERTIONS = frozenset(_ASSERTIONS)
