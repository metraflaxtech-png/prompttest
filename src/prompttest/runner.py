"""Run loaded suites and collect per-case results."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from prompttest.assertions import AssertionResult, run_assertions
from prompttest.errors import InterpolateError, ProviderError
from prompttest.interpolate import interpolate
from prompttest.model import Suite
from prompttest.providers import Provider, build_provider

Status = Literal["pass", "fail", "error", "skip"]


@dataclass
class CaseResult:
    suite: str
    case: str
    status: Status
    path: str
    output: str | None = None
    prompt: str | None = None
    assertions: list[AssertionResult] = field(default_factory=list)
    error: str | None = None
    duration_s: float = 0.0


@dataclass
class RunResult:
    results: list[CaseResult]

    @property
    def passed(self) -> int:
        return sum(1 for item in self.results if item.status == "pass")

    @property
    def failed(self) -> int:
        return sum(1 for item in self.results if item.status == "fail")

    @property
    def errors(self) -> int:
        return sum(1 for item in self.results if item.status == "error")

    @property
    def skipped(self) -> int:
        return sum(1 for item in self.results if item.status == "skip")

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def duration_s(self) -> float:
        return sum(item.duration_s for item in self.results)

    @property
    def exit_code(self) -> int:
        if self.errors:
            return 2
        if self.failed:
            return 1
        return 0

    def failed_or_errored(self) -> list[CaseResult]:
        return [item for item in self.results if item.status in {"fail", "error"}]


def run_suites(
    suites: list[Suite],
    *,
    provider_override: str | None = None,
    model_override: str | None = None,
    fail_fast: bool = False,
) -> RunResult:
    """Run every case in *suites* and return a structured result."""
    results: list[CaseResult] = []
    for suite in suites:
        provider = build_provider(
            suite.provider,
            override=provider_override,
            model_override=model_override,
        )
        for case in suite.cases:
            case_result = _run_case(suite, case, provider)
            results.append(case_result)
            if fail_fast and case_result.status in {"fail", "error"}:
                return RunResult(results)
    return RunResult(results)


def _run_case(suite: Suite, case, provider: Provider) -> CaseResult:
    started = time.perf_counter()
    path = str(suite.path)
    if case.skip:
        return CaseResult(
            suite=suite.name,
            case=case.name,
            status="skip",
            path=path,
            duration_s=time.perf_counter() - started,
        )

    try:
        prompt = interpolate(suite.prompt_template, case.vars)
    except InterpolateError as exc:
        return CaseResult(
            suite=suite.name,
            case=case.name,
            status="error",
            path=path,
            error=str(exc),
            duration_s=time.perf_counter() - started,
        )

    try:
        output = provider.complete(prompt, case)
    except ProviderError as exc:
        return CaseResult(
            suite=suite.name,
            case=case.name,
            status="error",
            path=path,
            prompt=prompt,
            error=str(exc),
            duration_s=time.perf_counter() - started,
        )
    except Exception as exc:  # noqa: BLE001 - surface unexpected provider bugs
        return CaseResult(
            suite=suite.name,
            case=case.name,
            status="error",
            path=path,
            prompt=prompt,
            error=f"Provider raised {type(exc).__name__}: {exc}",
            duration_s=time.perf_counter() - started,
        )

    assertions = run_assertions(output, case.expect)
    failed = [item for item in assertions if not item.passed]
    return CaseResult(
        suite=suite.name,
        case=case.name,
        status="fail" if failed else "pass",
        path=path,
        output=output,
        prompt=prompt,
        assertions=assertions,
        duration_s=time.perf_counter() - started,
    )
