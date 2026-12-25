"""Compare two prompt templates over the same loaded suites."""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from typing import TextIO

from prompttest.model import Suite
from prompttest.runner import Status, run_suites


@dataclass(frozen=True)
class DiffRow:
    suite: str
    case: str
    status_a: Status
    status_b: Status
    output_a: str | None
    output_b: str | None
    error_a: str | None = None
    error_b: str | None = None

    @property
    def changed(self) -> bool:
        return self.status_a != self.status_b

    @property
    def outputs_differ(self) -> bool:
        return self.output_a != self.output_b


def diff_suites(
    suites: list[Suite],
    prompt_a: str,
    prompt_b: str,
) -> list[DiffRow]:
    """Run *suites* twice, once per template, and pair the case results."""
    left = run_suites([replace(suite, prompt_template=prompt_a) for suite in suites])
    right = run_suites([replace(suite, prompt_template=prompt_b) for suite in suites])
    return [
        DiffRow(
            suite=a.suite,
            case=a.case,
            status_a=a.status,
            status_b=b.status,
            output_a=a.output,
            output_b=b.output,
            error_a=a.error,
            error_b=b.error,
        )
        for a, b in zip(left.results, right.results, strict=True)
    ]


def diff_exit_code(rows: list[DiffRow]) -> int:
    """0 when statuses match, 1 when one changed, 2 when either side errored."""
    if any("error" in (row.status_a, row.status_b) for row in rows):
        return 2
    if any(row.changed for row in rows):
        return 1
    return 0


def render_diff(rows: list[DiffRow], *, stream: TextIO | None = None) -> None:
    stream = stream or sys.stdout
    width = max([len("case"), *(len(row.case) for row in rows)])
    stream.write(f"{'case':<{width}}  {'a':<5}  {'b':<5}  output\n")
    for row in rows:
        output_mark = "differs" if row.outputs_differ else "same"
        stream.write(
            f"{row.case:<{width}}  {row.status_a:<5}  {row.status_b:<5}  {output_mark}\n"
        )
        for side, status, error in (
            ("a", row.status_a, row.error_a),
            ("b", row.status_b, row.error_b),
        ):
            if status == "error" and error:
                stream.write(f"  {side}: {error}\n")
    changed = sum(1 for row in rows if row.changed)
    differing = sum(1 for row in rows if row.outputs_differ)
    stream.write(
        f"\n{changed} of {len(rows)} case(s) changed status; "
        f"{differing} output(s) differ\n"
    )
