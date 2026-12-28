"""Command-line interface for prompttest."""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

from prompttest import __version__
from prompttest.diff import diff_exit_code, diff_suites, render_diff
from prompttest.errors import PromptTestError, SuiteLoadError
from prompttest.interpolate import find_placeholders
from prompttest.loader import discover_suite_files, load_suite, load_suites
from prompttest.report import render, summary_line
from prompttest.runner import CaseResult, RunResult, case_matches_filter, run_suites

_INIT_SUITE = """# prompttest suite
# Docs: https://github.com/metraflaxtech-png/prompttest

name: example
prompt_file: prompt.md

provider:
  name: mock
  responses:
    polite-greeting: "hello"

cases:
  - name: polite-greeting
    vars:
      text: "Hi there, how are you?"
    expect:
      - equals: "hello"
      - max_chars: 20

  - name: empty-input
    vars:
      text: ""
    response: "hello"
    expect:
      - equals: "hello"
"""

_INIT_PROMPT = """Classify the text as a greeting or something else.
Reply with only one word: hello or other.

Text: {{text}}
"""


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except PromptTestError as exc:
        print(f"prompttest: {exc}", file=sys.stderr)
        return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompttest",
        description="Regression-test LLM prompts with YAML suites.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"prompttest {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run prompt test suites")
    _add_path_args(run_cmd)
    run_cmd.add_argument(
        "--provider",
        choices=["mock", "openai", "openai-compatible"],
        help="Override the provider set in each suite",
    )
    run_cmd.add_argument("--model", help="Override provider.model (openai provider)")
    run_cmd.add_argument(
        "--reporter",
        choices=["pretty", "json", "junit", "html", "markdown", "md"],
        default="pretty",
        help="Output format (default: pretty)",
    )
    run_cmd.add_argument(
        "--output",
        type=Path,
        metavar="FILE",
        help="Write the report to FILE instead of stdout, creating parent directories "
        "(the summary line stays on the terminal)",
    )
    run_cmd.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Include the rendered prompt and model output in pretty reports",
    )
    run_cmd.add_argument(
        "--quiet",
        action="store_true",
        help="Show only failures, errors, and the summary in pretty reports (--verbose wins)",
    )
    run_cmd.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first failing case",
    )
    run_cmd.add_argument(
        "--timeout",
        type=_positive_float,
        default=None,
        metavar="SECONDS",
        help="Default timeout in seconds for cases without their own timeout (default: no timeout)",
    )
    run_cmd.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Run cases with this tag (repeat to require all listed tags)",
    )
    run_cmd.add_argument(
        "--filter",
        "-k",
        dest="name_filter",
        metavar="PATTERN",
        help="Run cases whose name contains PATTERN, or matches it as a glob with * and ? "
        "(case-sensitive; other cases are skipped)",
    )
    run_cmd.set_defaults(handler=_cmd_run)

    diff_cmd = sub.add_parser(
        "diff",
        help="Compare two prompt templates on the same cases",
    )
    _add_path_args(diff_cmd)
    diff_cmd.add_argument(
        "--prompt-a",
        required=True,
        metavar="PATH|TEXT",
        help="Baseline prompt: an existing file path, or the template itself",
    )
    diff_cmd.add_argument(
        "--prompt-b",
        required=True,
        metavar="PATH|TEXT",
        help="Candidate prompt: an existing file path, or the template itself",
    )
    diff_cmd.set_defaults(handler=_cmd_diff)

    lint_cmd = sub.add_parser(
        "lint",
        help="Validate suite files without calling a model",
    )
    _add_path_args(lint_cmd)
    lint_cmd.add_argument(
        "--filter",
        "-k",
        dest="name_filter",
        metavar="PATTERN",
        help="Check only cases whose name contains PATTERN, or matches it as a glob "
        "with * and ? (case-sensitive)",
    )
    lint_cmd.add_argument(
        "--format",
        dest="output_format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text)",
    )
    lint_cmd.set_defaults(handler=_cmd_lint)

    list_cmd = sub.add_parser(
        "list",
        help="List discovered suites and cases without running them",
    )
    _add_path_args(list_cmd)
    list_cmd.add_argument(
        "--reporter",
        choices=["pretty", "json"],
        default="pretty",
        help="Output format (default: pretty)",
    )
    list_cmd.set_defaults(handler=_cmd_list)

    init_cmd = sub.add_parser("init", help="Write a starter suite in the current directory")
    init_cmd.add_argument(
        "directory",
        nargs="?",
        default=".",
        help="Directory to write files into (default: current directory)",
    )
    init_cmd.add_argument(
        "--force",
        action="store_true",
        help="Overwrite prompttest.yaml / prompt.md if they already exist",
    )
    init_cmd.set_defaults(handler=_cmd_init)

    return parser


def _positive_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid timeout value: {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("timeout must be positive and finite")
    return value


def _add_path_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Suite files or directories to search (default: current directory)",
    )


def _paths_or_cwd(args: argparse.Namespace) -> list[Path]:
    return list(args.paths) or [Path(".")]


def _cmd_run(args: argparse.Namespace) -> int:
    suites = load_suites(_paths_or_cwd(args))
    result = run_suites(
        suites,
        provider_override=args.provider,
        model_override=args.model,
        fail_fast=args.fail_fast,
        tags=args.tag,
        timeout=args.timeout,
        name_filter=args.name_filter,
    )
    if args.output is None:
        render(result, args.reporter, verbose=args.verbose, quiet=args.quiet)
    else:
        _write_report(result, args)
        print(summary_line(result))
    return result.exit_code


def _load_template(raw: str, option: str) -> str:
    """An existing file wins; anything else is an inline template."""
    path = Path(raw)
    try:
        is_file = path.is_file()
    except OSError:
        is_file = False
    if is_file:
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SuiteLoadError(f"{option}: cannot read {path}: {exc}") from exc
    if not raw.strip():
        raise SuiteLoadError(f"{option} must be a prompt file or a non-empty inline prompt")
    return raw


def _cmd_diff(args: argparse.Namespace) -> int:
    suites = load_suites(_paths_or_cwd(args))
    rows = diff_suites(
        suites,
        _load_template(args.prompt_a, "--prompt-a"),
        _load_template(args.prompt_b, "--prompt-b"),
    )
    render_diff(rows)
    return diff_exit_code(rows)


def _write_report(result: RunResult, args: argparse.Namespace) -> None:
    """Render exactly what stdout would receive, then write it to --output as UTF-8."""
    buffer = io.StringIO()
    render(
        result,
        args.reporter,
        stream=buffer,
        verbose=args.verbose,
        quiet=args.quiet,
    )
    path: Path = args.output
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(buffer.getvalue(), encoding="utf-8", newline="")
    except OSError as exc:
        raise PromptTestError(f"Cannot write {path}: {exc}") from exc


def _cmd_list(args: argparse.Namespace) -> int:
    suites = load_suites(_paths_or_cwd(args))
    if args.reporter == "json":
        payload = [
            {
                "suite": suite.name,
                "path": str(suite.path),
                "cases": [case.name for case in suite.cases],
            }
            for suite in suites
        ]
        print(json.dumps(payload, indent=2))
        return 0
    for suite in suites:
        print(f"{suite.name} ({suite.path})")
        for case in suite.cases:
            print(f"  - {case.name}")
    return 0


class _LintFinding(NamedTuple):
    """One lint problem, kept structured so text and JSON report the same thing.

    ``problem`` never repeats the path or case name; the text renderer puts those
    back in the same places the command has always printed them. A suite that
    fails to load has no case and carries its full message.
    """

    severity: str
    file: str
    case: str | None
    problem: str


def _lint_json_payload(findings: list[_LintFinding]) -> str:
    payload = [
        {
            "file": finding.file,
            "case": finding.case,
            "problem": finding.problem,
            "severity": finding.severity,
        }
        for finding in findings
    ]
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _print_lint_finding(finding: _LintFinding) -> None:
    if finding.case is None:
        print(f"{finding.severity}: {finding.problem}", file=sys.stderr)
        return
    print(
        f"{finding.severity}: {finding.file}: case {finding.case!r} {finding.problem}",
        file=sys.stderr,
    )


def _cmd_lint(args: argparse.Namespace) -> int:
    paths = _paths_or_cwd(args)
    try:
        files = discover_suite_files(paths)
    except SuiteLoadError as exc:
        if args.output_format == "text":
            raise
        file = str(paths[0]) if len(paths) == 1 else ""
        print(_lint_json_payload([_LintFinding("error", file, None, str(exc))]))
        return 2
    pattern = args.name_filter
    errors: list[_LintFinding] = []
    warnings: list[_LintFinding] = []
    case_count = 0
    for path in files:
        try:
            suite = load_suite(path)
        except SuiteLoadError as exc:
            errors.append(_LintFinding("error", str(path), None, str(exc)))
            continue
        placeholders = set(find_placeholders(suite.prompt_template))
        for case in suite.cases:
            if pattern is not None and not case_matches_filter(case.name, pattern):
                continue
            case_count += 1
            missing = sorted(name for name in placeholders if name not in case.vars)
            if missing and not case.skip:
                errors.append(
                    _LintFinding(
                        "error",
                        str(path),
                        case.name,
                        "is missing template "
                        f"variable{'s' if len(missing) != 1 else ''}: {', '.join(missing)}",
                    )
                )
            if suite.provider.name.strip().lower() == "mock" and not case.skip:
                has_response = (
                    case.response is not None
                    or case.name in suite.provider.responses
                    or "*" in suite.provider.responses
                    or suite.provider.default_response is not None
                )
                if not has_response:
                    warnings.append(
                        _LintFinding(
                            "warning",
                            str(path),
                            case.name,
                            "has no mock response "
                            "(set `response`, `provider.responses`, or "
                            "`provider.default_response`)",
                        )
                    )
    if not errors and pattern is not None and case_count == 0:
        problem = f"No cases match filter: {pattern!r}"
        if args.output_format == "text":
            raise PromptTestError(problem)
        # The filter applies across all suites, so no single file or case is at fault.
        errors.append(_LintFinding("error", "", None, problem))
    if errors:
        if args.output_format == "json":
            print(_lint_json_payload([*errors, *warnings]))
            return 2
        for finding in errors:
            _print_lint_finding(finding)
        for finding in warnings:
            _print_lint_finding(finding)
        print(
            f"prompttest lint: {len(files)} file(s), {case_count} case(s), "
            f"{len(errors)} error(s)",
            file=sys.stderr,
        )
        return 2
    if args.output_format == "json":
        print(_lint_json_payload(warnings))
        return 0
    for finding in warnings:
        _print_lint_finding(finding)
    print(f"prompttest lint: {len(files)} file(s), {case_count} case(s) ok")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    directory = Path(args.directory)
    if directory.exists() and not directory.is_dir():
        raise SuiteLoadError(f"{directory}: not a directory")
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SuiteLoadError(f"{directory}: cannot create directory: {exc}") from exc
    suite_path = directory / "prompttest.yaml"
    prompt_path = directory / "prompt.md"
    if not args.force:
        existing = [str(path) for path in (suite_path, prompt_path) if path.exists()]
        if existing:
            raise SuiteLoadError(
                "already exists: " + ", ".join(existing) + " (pass --force to overwrite)"
            )
    for path, content in ((suite_path, _INIT_SUITE), (prompt_path, _INIT_PROMPT)):
        try:
            path.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise SuiteLoadError(f"{path}: cannot write file: {exc}") from exc
    print(f"Wrote {suite_path} and {prompt_path}")
    print("Run: prompttest run " + (str(directory) if str(directory) != "." else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
