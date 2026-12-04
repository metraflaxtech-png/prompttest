"""Provider protocol."""

from __future__ import annotations

from typing import Protocol

from prompttest.model import Case


class Provider(Protocol):
    name: str

    def complete(self, prompt: str, case: Case) -> str:
        """Return the model (or fixture) output for *prompt* and *case*."""
        ...
