"""Replace {{variable}} placeholders in a prompt template."""

from __future__ import annotations

import re
from typing import Any

from prompttest.errors import InterpolateError

_PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


def find_placeholders(template: str) -> list[str]:
    """Return placeholder names in the order they first appear."""
    seen: set[str] = set()
    names: list[str] = []
    for match in _PLACEHOLDER.finditer(template):
        name = match.group(1)
        if name not in seen:
            seen.add(name)
            names.append(name)
    return names


def interpolate(template: str, variables: dict[str, Any] | None) -> str:
    """Replace ``{{name}}`` with ``str(variables[name])``.

    Missing names raise :class:`InterpolateError`. Values are converted with
    ``str(...)``. Unused variables are ignored.
    """
    variables = variables or {}
    missing: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            missing.append(name)
            return match.group(0)
        return str(variables[name])

    rendered = _PLACEHOLDER.sub(_replace, template)
    if missing:
        # Preserve order, drop duplicates.
        unique = list(dict.fromkeys(missing))
        names = ", ".join(unique)
        raise InterpolateError(
            f"Missing template variable{'s' if len(unique) != 1 else ''}: {names}"
        )
    return rendered


def interpolate_value(value: Any, variables: dict[str, Any]) -> Any:
    """Recursively interpolate placeholders in strings, lists and mappings."""
    if isinstance(value, str):
        return interpolate(value, variables)

    if isinstance(value, list):
        return [interpolate_value(item, variables) for item in value]

    if isinstance(value, dict):
        return {
            key: interpolate_value(item, variables)
            for key, item in value.items()
        }

    return value
