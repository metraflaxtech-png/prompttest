"""Pretty, JSON, and JUnit reporters."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import TextIO

from prompttest import __version__
from prompttest.runner import CaseResult, RunResult

GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
DIM = "\033[2m"
RESET = "\033[0m"


def _use_color(stream: TextIO) -> bool:
    return hasattr(stream, "isatty") and stream.isatty()


def _resolve_stream(stream: TextIO | None) -> TextIO:
    if stream is not None:
        return stream
    if sys.stdout is not None:
        return sys.stdout
    raise RuntimeError("standard output is unavailable")


def render_pretty(result: RunResult, *, stream: TextIO | None = None, verbose: bool = False) -> None:
    stream = _resolve_stream(stream)
    color = _use_color(stream)

    def _c(code: str, text: str) -> str:
        return f"{code}{text}{RESET}" if color else text

    stream.write(f"prompttest {__version__}\n")
    grouped: dict[str, list[CaseResult]] = defaultdict(list)
    order: list[str] = []
    for item in result.results:
        if item.suite not in grouped:
            order.append(item.suite)
        grouped[item.suite].append(item)

    status_label = {
        "pass": _c(GREEN, "PASS"),
        "fail": _c(RED, "FAIL"),
        "error": _c(RED, "ERROR"),
        "skip": _c(YELLOW, "SKIP"),
    }

    for suite_name in order:
        cases = grouped[suite_name]
        stream.write(f"\n{suite_name}  ({len(cases)} case{'s' if len(cases) != 1 else ''})\n")
        for item in cases:
            stream.write(f"  {status_label[item.status]}  {item.case}\n")
            if item.status == "error" and item.error:
                stream.write(f"        {item.error}\n")
            if item.status == "fail":
                for assertion in item.assertions:
                    if not assertion.passed:
                        stream.write(f"        {assertion.name}: {assertion.message}\n")
            if verbose and item.prompt is not None:
                stream.write(_c(DIM, "        prompt:\n"))
                for line in item.prompt.splitlines() or [""]:
                    stream.write(f"          {line}\n")
            if verbose and item.output is not None:
                stream.write(_c(DIM, "        output:\n"))
                for line in item.output.splitlines() or [""]:
                    stream.write(f"          {line}\n")

    parts = [f"{result.passed} passed"]
    if result.failed:
        parts.append(f"{result.failed} failed")
    if result.errors:
        parts.append(f"{result.errors} error{'s' if result.errors != 1 else ''}")
    if result.skipped:
        parts.append(f"{result.skipped} skipped")
    stream.write(f"\n{', '.join(parts)} in {result.duration_s:.2f}s\n")


def render_json(result: RunResult, *, stream: TextIO | None = None) -> None:
    stream = _resolve_stream(stream)
    payload = {
        "version": __version__,
        "summary": {
            "total": result.total,
            "passed": result.passed,
            "failed": result.failed,
            "errors": result.errors,
            "skipped": result.skipped,
            "duration_s": round(result.duration_s, 6),
            "exit_code": result.exit_code,
        },
        "results": [
            {
                "suite": item.suite,
                "case": item.case,
                "status": item.status,
                "path": item.path,
                "duration_s": round(item.duration_s, 6),
                "output": item.output,
                "error": item.error,
                "assertions": [
                    {
                        "name": assertion.name,
                        "passed": assertion.passed,
                        "message": assertion.message,
                    }
                    for assertion in item.assertions
                ],
            }
            for item in result.results
        ],
    }
    stream.write(json.dumps(payload, indent=2, ensure_ascii=False))
    stream.write("\n")


def render_junit(result: RunResult, *, stream: TextIO | None = None) -> None:
    stream = _resolve_stream(stream)
    testsuites = ET.Element(
        "testsuites",
        {
            "name": "prompttest",
            "tests": str(result.total),
            "failures": str(result.failed),
            "errors": str(result.errors),
            "skipped": str(result.skipped),
            "time": f"{result.duration_s:.6f}",
        },
    )
    grouped: dict[str, list[CaseResult]] = defaultdict(list)
    order: list[str] = []
    for item in result.results:
        if item.suite not in grouped:
            order.append(item.suite)
        grouped[item.suite].append(item)

    for suite_name in order:
        cases = grouped[suite_name]
        suite_el = ET.SubElement(
            testsuites,
            "testsuite",
            {
                "name": suite_name,
                "tests": str(len(cases)),
                "failures": str(sum(1 for c in cases if c.status == "fail")),
                "errors": str(sum(1 for c in cases if c.status == "error")),
                "skipped": str(sum(1 for c in cases if c.status == "skip")),
                "time": f"{sum(c.duration_s for c in cases):.6f}",
            },
        )
        for item in cases:
            case_el = ET.SubElement(
                suite_el,
                "testcase",
                {
                    "name": item.case,
                    "classname": item.suite,
                    "time": f"{item.duration_s:.6f}",
                },
            )
            if item.status == "fail":
                messages = [
                    f"{assertion.name}: {assertion.message}"
                    for assertion in item.assertions
                    if not assertion.passed
                ]
                failure = ET.SubElement(
                    case_el,
                    "failure",
                    {"message": messages[0] if messages else "assertion failed"},
                )
                body = "\n".join(messages)
                if item.output is not None:
                    body += f"\n\noutput:\n{item.output}"
                failure.text = body
            elif item.status == "error":
                error = ET.SubElement(
                    case_el,
                    "error",
                    {"message": item.error or "error"},
                )
                error.text = item.error or "error"
            elif item.status == "skip":
                ET.SubElement(case_el, "skipped")

    tree = ET.ElementTree(testsuites)
    ET.indent(tree, space="  ")
    tree.write(stream, encoding="unicode", xml_declaration=True)

    if not str(getattr(stream, "name", "")).endswith(".xml"):
        # ElementTree.write with unicode does not add a trailing newline.
        stream.write("\n")


def render(result: RunResult, reporter: str, *, stream: TextIO | None = None, verbose: bool = False) -> None:
    if reporter == "pretty":
        render_pretty(result, stream=stream, verbose=verbose)
    elif reporter == "json":
        render_json(result, stream=stream)
    elif reporter == "junit":
        render_junit(result, stream=stream)
    else:
        raise ValueError(f"Unknown reporter: {reporter}")
