from io import StringIO

import pytest

from prompttest.assertions import AssertionResult
from prompttest.report import render, render_junit, render_pretty
from prompttest.runner import CaseResult, RunResult


def _mixed_result():
    return RunResult([
        CaseResult(suite="clean", case="passing-only", status="pass", path="x.yaml"),
        CaseResult(suite="mixed", case="skipped-only", status="skip", path="x.yaml"),
        CaseResult(suite="mixed", case="bad-answer", status="fail", path="x.yaml",
                   assertions=[AssertionResult(name="equals", passed=False, message="answer differed")]),
        CaseResult(suite="mixed", case="bad-provider", status="error", path="x.yaml", error="provider unavailable"),
    ])


def test_quiet_pretty_keeps_failures_errors_and_summary():
    stream = StringIO()
    render_pretty(_mixed_result(), stream=stream, quiet=True)
    text = stream.getvalue()
    assert "passing-only" not in text and "skipped-only" not in text
    assert "clean" not in text and "prompttest" not in text
    assert "FAIL  bad-answer" in text and "equals: answer differed" in text
    assert "ERROR  bad-provider" in text and "provider unavailable" in text
    assert "1 passed, 1 failed, 1 error, 1 skipped" in text


def test_quiet_all_passing_run_prints_only_summary():
    result = RunResult([CaseResult(suite="clean", case="passing-only", status="pass", path="x.yaml")])
    stream = StringIO()
    render_pretty(result, stream=stream, quiet=True)
    assert stream.getvalue().strip() == "1 passed in 0.00s"


def test_verbose_wins_over_quiet():
    result = RunResult([CaseResult(suite="clean", case="passing-only", status="pass", path="x.yaml",
                                  prompt="the prompt", output="the output")])
    normal, quiet = StringIO(), StringIO()
    render_pretty(result, stream=normal, verbose=True)
    render_pretty(result, stream=quiet, verbose=True, quiet=True)
    assert quiet.getvalue() == normal.getvalue()
    assert "the prompt" in quiet.getvalue() and "the output" in quiet.getvalue()


@pytest.mark.parametrize("reporter", ["json", "junit", "html", "markdown", "md"])
def test_quiet_does_not_change_other_reporters(reporter):
    normal, quiet = StringIO(), StringIO()
    render(_mixed_result(), reporter, stream=normal)
    render(_mixed_result(), reporter, stream=quiet, quiet=True)
    assert quiet.getvalue() == normal.getvalue()


def test_pretty_and_junit_escape_special_characters():
    result = RunResult(
        [
            CaseResult(
                suite="suite & co",
                case="case <one>",
                status="fail",
                path="x.yaml",
                output="a & b <c>",
                assertions=[
                    AssertionResult(
                        name="contains",
                        passed=False,
                        message="expected 'x' to appear",
                    )
                ],
                duration_s=0.01,
            )
        ]
    )
    pretty = StringIO()
    render_pretty(result, stream=pretty)
    text = pretty.getvalue()
    assert "FAIL" in text
    assert "case <one>" in text
    assert "1 failed" in text

    xml_stream = StringIO()
    render_junit(result, stream=xml_stream)
    xml = xml_stream.getvalue()
    assert "<failure" in xml
    assert "suite &amp; co" in xml or "suite & co" not in xml.split("output", 1)[0]
    assert "case &lt;one&gt;" in xml
    assert "&amp;" in xml
