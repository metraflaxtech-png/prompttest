from io import StringIO

import pytest

from prompttest.assertions import AssertionResult
from prompttest.report import render, render_junit, render_pretty
from prompttest.runner import CaseResult, RunResult


def _mixed_result():
    return RunResult([
        CaseResult(suite="clean", case="passing-only", status="pass", path="x.yaml"),
        CaseResult(
            suite="mixed",
            case="skipped-only",
            status="skip",
            path="x.yaml",
            skip_reason="waiting for provider",
        ),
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


@pytest.mark.parametrize("reporter", ["json", "junit", "html", "markdown"])
def test_skip_reason_is_in_every_report(reporter):
    stream = StringIO()
    render(_mixed_result(), reporter, stream=stream)
    assert "waiting for provider" in stream.getvalue()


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


@pytest.mark.parametrize("status", ["fail", "error"])
@pytest.mark.parametrize(
    ("output", "fence"),
    [
        ("ordinary output", "```"),
        ('```json\n{"ready": true}\n```', "````"),
        ("first ``` run\n`````\n# Still output\n", "``````"),
    ],
)
def test_markdown_preserves_output_inside_one_fence(status, output, fence):
    result = RunResult([
        CaseResult(suite="suite", case="case", status=status, path="x.yaml", output=output)
    ])
    stream = StringIO()
    render(result, "markdown", stream=stream)
    assert stream.getvalue().endswith(f"\n{fence}text\n{output}\n{fence}\n")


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


def test_junit_replaces_only_characters_disallowed_by_xml_10():
    from xml.etree import ElementTree

    fragment = "line\t\n\r café 😀 & < >"
    invalid = "\0\x1b\ud800\ufffe\uffff"
    message = invalid + fragment
    clean = "\ufffd" * len(invalid)
    result = RunResult([
        CaseResult(
            suite=invalid + "suite", case=invalid + "fail", status="fail", path="x.yaml",
            output=message, assertions=[AssertionResult("equals", False, message)],
        ),
        CaseResult(suite=invalid + "suite", case="error", status="error",
                   path="x.yaml", error=message),
        CaseResult(suite=invalid + "suite", case="skip", status="skip",
                   path="x.yaml", skip_reason=message),
    ])
    stream = StringIO()
    render_junit(result, stream=stream)
    suite = ElementTree.fromstring(stream.getvalue()).find("testsuite")
    assert suite.attrib["name"] == clean + "suite"
    fail, error, skipped = suite.findall("testcase")
    assert fail.attrib["name"] == clean + "fail"
    assert fail.attrib["classname"] == clean + "suite"
    assert fail.find("failure").attrib["message"] == "equals: " + clean + fragment
    assert clean + fragment.replace("\r", "\n") in fail.find("failure").text
    assert error.find("error").attrib["message"] == clean + fragment
    assert skipped.find("skipped").attrib["message"] == clean + fragment
