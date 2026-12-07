import json
import threading
import pytest
from pathlib import Path

from prompttest.cli import main
from prompttest.providers.mock import MockProvider


def test_run_examples_passes():
    assert main(["run", "examples"]) == 0


def test_lint_examples_passes(capsys):
    assert main(["lint", "examples"]) == 0
    assert "2 file(s)" in capsys.readouterr().out


def test_quiet_examples_print_summary_only(capsys):
    assert main(["run", "examples", "--quiet"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("5 passed in ")


def test_cli_verbose_wins_over_quiet(capsys):
    assert main(["run", "examples", "--quiet", "--verbose"]) == 0
    text = capsys.readouterr().out
    assert "PASS" in text and "prompt:" in text and "output:" in text


def test_quiet_cli_keeps_failures_and_errors(tmp_path, capsys):
    path = tmp_path / "prompttest.yaml"
    path.write_text("""
name: mixed
prompt: go
provider:
  name: mock
  responses: {passing-only: ok, bad-answer: wrong}
cases:
  - name: passing-only
    expect: [{equals: ok}]
  - name: bad-answer
    expect: [{equals: ok}]
  - name: bad-provider
    expect: [{equals: ok}]
""")
    assert main(["run", str(path), "--quiet"]) == 2
    text = capsys.readouterr().out
    assert "passing-only" not in text
    assert "FAIL  bad-answer" in text and "ERROR  bad-provider" in text
    assert "1 passed, 1 failed, 1 error" in text


def test_lint_rejects_non_positive_case_timeout(tmp_path, capsys):
    path = tmp_path / "prompttest.yaml"
    path.write_text("prompt: go\ncases:\n  - name: one\n    timeout: 0\n    expect: []\n")
    assert main(["lint", str(path)]) == 2
    error = capsys.readouterr().err
    assert "cases[0]" in error and "timeout" in error and "positive" in error


def test_run_json_reporter_examples():
    # Capture via running pretty first to ensure examples stay green, then json to stdout
    # is checked in a more isolated suite below.
    assert main(["run", "examples", "--reporter", "pretty"]) == 0


def test_init_and_run(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    out = capsys.readouterr().out
    assert "prompttest.yaml" in out
    assert (tmp_path / "prompttest.yaml").is_file()
    assert main(["run", str(tmp_path)]) == 0
    assert main(["init"]) == 2
    err = capsys.readouterr().err
    assert "already exists" in err
    assert main(["init", "--force"]) == 0


def test_run_failure_json(tmp_path: Path, capsys):
    suite = tmp_path / "tests.yaml"
    suite.write_text(
        """
name: broken
prompt: "x"
provider:
  name: mock
  default_response: "nope"
cases:
  - name: should-match
    expect:
      - equals: yes
""",
        encoding="utf-8",
    )
    assert main(["run", str(tmp_path), "--reporter", "json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["failed"] == 1
    assert payload["summary"]["exit_code"] == 1
    assert payload["results"][0]["output"] == "nope"


def test_run_junit_contains_failure(tmp_path: Path, capsys):
    suite = tmp_path / "tests.yaml"
    suite.write_text(
        """
name: broken
prompt: "x"
provider:
  name: mock
  default_response: "nope"
cases:
  - name: should-match
    expect:
      - equals: yes
""",
        encoding="utf-8",
    )
    assert main(["run", str(tmp_path), "--reporter", "junit"]) == 1
    xml = capsys.readouterr().out
    assert "<failure" in xml
    assert "should-match" in xml
    assert "broken" in xml


def test_run_html_escapes_failures_and_output(tmp_path: Path, capsys):
    suite = tmp_path / "tests.yaml"
    suite.write_text(
        """
name: "broken & <suite>"
prompt: "x"
provider:
  name: mock
  default_response: "nope & <bad>"
cases:
  - name: "should-match <&>"
    expect:
      - equals: yes
""",
        encoding="utf-8",
    )
    assert main(["run", str(tmp_path), "--reporter", "html"]) == 1
    html = capsys.readouterr().out
    assert "<!doctype html>" in html
    assert "should-match &lt;&amp;&gt;" in html
    assert "broken &amp; &lt;suite&gt;" in html
    assert "nope &amp; &lt;bad&gt;" in html
    assert "equals:" in html
    assert "expected" in html
    assert "<script>" not in html


def test_run_markdown_escapes_failures_and_output(tmp_path: Path, capsys):
    suite = tmp_path / "tests.yaml"
    suite.write_text(
        """
name: "broken | <suite> & `ticks`"
prompt: "x"
provider:
  name: mock
  default_response: "bad | <tag> & ```fence```"
cases:
  - name: "case | <name> & `code`"
    expect:
      - equals: "yes"
""",
        encoding="utf-8",
    )
    assert main(["run", str(tmp_path), "--reporter", "markdown"]) == 1
    md = capsys.readouterr().out
    assert "# prompttest report" in md
    assert "0 passed, 1 failed, 0 errors, 0 skipped" in md
    assert "broken \\| &lt;suite&gt; &amp; \\`ticks\\`" in md
    assert "case \\| &lt;name&gt; &amp; \\`code\\`" in md
    assert "equals:" in md
    assert "```fence```" not in md

    assert main(["run", str(tmp_path), "--reporter", "md"]) == 1
    assert "# prompttest report" in capsys.readouterr().out


def test_lint_catches_missing_vars(tmp_path: Path, capsys):
    (tmp_path / "prompttest.yaml").write_text(
        """
prompt: "Hello {{name}}"
provider:
  name: mock
  default_response: "ok"
cases:
  - name: no-vars
    expect:
      - contains: ok
""",
        encoding="utf-8",
    )
    assert main(["lint", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "missing template variable: name" in err


def test_version(capsys):
    try:
        main(["--version"])
    except SystemExit as exc:
        assert exc.code == 0
    assert "prompttest" in capsys.readouterr().out


def test_list_suites_and_skips_ignored_dirs(tmp_path: Path, capsys):
    alpha = tmp_path / "a.prompttest.yaml"
    alpha.write_text(
        """
name: alpha
prompt: "x"
provider:
  name: mock
cases:
  - name: first-case
    expect:
      - not_empty: true
  - name: second-case
    expect:
      - not_empty: true
""",
        encoding="utf-8",
    )
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "prompttest.yaml").write_text(
        """
name: beta
prompt: "y"
provider:
  name: mock
cases:
  - name: beta-case
    expect:
      - not_empty: true
""",
        encoding="utf-8",
    )
    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir()
    (venv_dir / "prompttest.yaml").write_text(
        """
name: ignored
prompt: "z"
provider:
  name: mock
cases:
  - name: should-not-appear
    expect:
      - not_empty: true
""",
        encoding="utf-8",
    )

    assert main(["list", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "alpha" in out
    assert "first-case" in out
    assert "second-case" in out
    assert "beta" in out
    assert "beta-case" in out
    assert "should-not-appear" not in out

    assert main(["list", str(tmp_path), "--reporter", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [item["suite"] for item in payload] == ["alpha", "beta"]
    assert payload[0]["cases"] == ["first-case", "second-case"]
    assert payload[1]["cases"] == ["beta-case"]
    assert all(item["path"].endswith(".yaml") for item in payload)


def test_list_malformed_suite_exits_2(tmp_path: Path, capsys):
    (tmp_path / "prompttest.yaml").write_text("name: [broken", encoding="utf-8")
    assert main(["list", str(tmp_path)]) == 2
    assert "prompttest:" in capsys.readouterr().err


def test_run_fail_fast_stops_on_first_failure(tmp_path: Path, capsys):
    (tmp_path / "prompttest.yaml").write_text(
        """
name: fail-fast-suite
prompt: "x"
provider:
  name: mock
  responses:
    first-pass: "ok"
    second-fail: "nope"
    third-pass: "ok"
cases:
  - name: first-pass
    expect:
      - equals: "ok"
  - name: second-fail
    expect:
      - equals: "ok"
  - name: third-pass
    expect:
      - equals: "ok"
""",
        encoding="utf-8",
    )
    assert main(["run", str(tmp_path), "--fail-fast", "--reporter", "json"]) == 1
    fast_payload = json.loads(capsys.readouterr().out)
    assert [item["case"] for item in fast_payload["results"]] == [
        "first-pass",
        "second-fail",
    ]
    assert fast_payload["summary"]["passed"] == 1
    assert fast_payload["summary"]["failed"] == 1
    assert fast_payload["summary"]["exit_code"] == 1

    assert main(["run", str(tmp_path), "--reporter", "json"]) == 1
    full_payload = json.loads(capsys.readouterr().out)
    assert [item["case"] for item in full_payload["results"]] == [
        "first-pass",
        "second-fail",
        "third-pass",
    ]
    assert full_payload["summary"]["passed"] == 2
    assert full_payload["summary"]["failed"] == 1

@pytest.mark.parametrize("bad_value", ["0", "-1", "-0.5", "nan", "inf", "abc"])
def test_run_timeout_non_positive_is_usage_error(tmp_path: Path, capsys, bad_value: str):
    with pytest.raises(SystemExit) as exc:
        main(["run", str(tmp_path), "--timeout", bad_value])
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_run_timeout_cli_records_failure_and_continues(tmp_path: Path, capsys, monkeypatch):
    (tmp_path / "prompttest.yaml").write_text(
        """
name: cli-timeout
prompt: "x"
provider:
  name: mock
  responses:
    slow: "late"
    fast: "ok"
cases:
  - name: slow
    expect:
      - equals: late
  - name: fast
    expect:
      - equals: ok
""",
        encoding="utf-8",
    )
    release = threading.Event()
    orig_complete = MockProvider.complete

    def fake_complete(self, prompt: str, case):
        if case.name == "slow":
            release.wait(0.5)
        return orig_complete(self, prompt, case)

    monkeypatch.setattr(MockProvider, "complete", fake_complete)
    try:
        exit_code = main(["run", str(tmp_path), "--timeout", "0.05", "--reporter", "json"])
    finally:
        release.set()

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["failed"] == 1
    assert payload["summary"]["passed"] == 1
    assert payload["results"][0]["status"] == "fail"
    assert "Timed out after 0.05s" in payload["results"][0]["assertions"][0]["message"]
    assert payload["results"][1]["status"] == "pass"
