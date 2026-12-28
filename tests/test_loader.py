from pathlib import Path

import pytest

from prompttest.errors import SuiteLoadError
from prompttest.loader import discover_suite_files, load_suite
from prompttest.runner import run_suites


@pytest.mark.parametrize("value", ["0", "-1", ".nan", ".inf", "true", "null", "'2'", "[]", "{}"])
def test_case_timeout_must_be_a_positive_finite_number(tmp_path, value):
    path = _write(tmp_path / "prompttest.yaml", f"""
prompt: go
cases:
  - name: one
    timeout: {value}
    expect: []
""")
    with pytest.raises(SuiteLoadError, match=r"cases\[0\].*timeout.*positive.*number"):
        load_suite(path)


@pytest.mark.parametrize("value", ["0", "-1", ".inf", "-.inf", ".nan", "true", "false"])
def test_provider_timeout_requires_positive_finite_seconds(tmp_path, value):
    path = _write(tmp_path / "tests.yaml", f"""
prompt: go
provider: {{name: mock, timeout: {value}}}
cases:
  - name: one
    expect: []
""")
    with pytest.raises(SuiteLoadError, match=r"provider.timeout.*positive.*finite"):
        load_suite(path)


@pytest.mark.parametrize(("provider", "expected"), [
    ("{name: mock}", 30.0),
    ("{name: mock, timeout: 2.5}", 2.5),
    ("{name: mock, timeout: '3'}", 3.0),
])
def test_provider_timeout_default_and_positive_values(tmp_path, provider, expected):
    path = _write(tmp_path / "tests.yaml", f"""
prompt: go
provider: {provider}
cases:
  - name: one
    expect: []
""")
    assert load_suite(path).provider.timeout == expected


@pytest.mark.parametrize("value", [".nan", ".inf", "-.inf", "'not-a-number'", "true", "false"])
def test_provider_temperature_requires_finite_number(tmp_path, value):
    path = _write(tmp_path / "tests.yaml", f"""
prompt: go
provider: {{name: mock, temperature: {value}}}
cases:
  - name: one
    expect: []
""")
    with pytest.raises(SuiteLoadError, match=r"provider\.temperature.*finite"):
        load_suite(path)


@pytest.mark.parametrize(("provider", "expected"), [
    ("{name: mock}", 0.0),
    ("{name: mock, temperature: 0.7}", 0.7),
    ("{name: mock, temperature: '0.25'}", 0.25),
    ("{name: mock, temperature: 0}", 0.0),
])
def test_provider_temperature_default_and_finite_values(tmp_path, provider, expected):
    path = _write(tmp_path / "tests.yaml", f"""
prompt: go
provider: {provider}
cases:
  - name: one
    expect: []
""")
    assert load_suite(path).provider.temperature == expected


def test_case_timeout_is_optional_and_inherited_by_expanded_rows(tmp_path):
    _write(tmp_path / "rows.jsonl", '{"id": 1}\n{"id": 2}\n')
    path = _write(tmp_path / "prompttest.yaml", """
prompt: go
cases:
  - name: plain
    expect: []
  - name: row-{id}
    from: rows.jsonl
    timeout: 2.5
    expect: []
""")
    assert [case.timeout for case in load_suite(path).cases] == [None, 2.5, 2.5]


def test_skip_accepts_boolean_and_reason(tmp_path: Path):
    path = _write(
        tmp_path / "prompttest.yaml",
        """
prompt: go
cases:
  - name: reason
    skip: waiting for the provider
    expect: []
  - name: boolean
    skip: true
    expect: []
  - name: disabled
    skip: false
    expect: []
""",
    )
    cases = load_suite(path).cases
    assert [(case.skip, case.skip_reason) for case in cases] == [
        (True, "waiting for the provider"),
        (True, None),
        (False, None),
    ]


@pytest.mark.parametrize("value", ["''", "'   '", "null", "1", "[]"])
def test_skip_rejects_empty_or_non_string_values(tmp_path: Path, value: str):
    path = _write(
        tmp_path / "prompttest.yaml",
        f"prompt: go\ncases:\n  - name: one\n    skip: {value}\n    expect: []\n",
    )
    with pytest.raises(SuiteLoadError, match=r"cases\[0\].*skip.*boolean.*string reason"):
        load_suite(path)


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_loads_prompt_file_and_cases(tmp_path: Path):
    _write(tmp_path / "prompt.md", "Say {{word}}.")
    suite_path = _write(
        tmp_path / "prompttest.yaml",
        """
name: demo
prompt_file: prompt.md
provider:
  name: mock
  default_response: "hi"
cases:
  - name: one
    vars:
      word: hello
    expect:
      - contains: hello
""",
    )
    suite = load_suite(suite_path)
    assert suite.name == "demo"
    assert suite.prompt_template == "Say {{word}}."
    assert suite.provider.name == "mock"
    assert suite.provider.default_response == "hi"
    assert len(suite.cases) == 1
    assert suite.cases[0].name == "one"
    assert suite.cases[0].vars == {"word": "hello"}


@pytest.mark.parametrize("value", ["false", "0", "[]", "''", '""', "3.5", "{a: 1}"])
def test_rejects_explicit_invalid_suite_name(tmp_path: Path, value):
    path = _write(tmp_path / "prompttest.yaml", f"""
name: {value}
prompt: go
cases:
  - name: one
    expect: []
""")
    with pytest.raises(SuiteLoadError, match="`name` must be a non-empty string"):
        load_suite(path)


@pytest.mark.parametrize("yaml_name,expected", [("'  my suite  '", "my suite"), ("demo", "demo")])
def test_trims_valid_custom_suite_name(tmp_path: Path, yaml_name, expected):
    path = _write(tmp_path / "prompttest.yaml", f"""
name: {yaml_name}
prompt: go
cases:
  - name: one
    expect: []
""")
    assert load_suite(path).name == expected


@pytest.mark.parametrize("name_line", ["", "name: null"])
def test_defaults_suite_name_when_omitted_or_null(tmp_path: Path, name_line):
    path = _write(tmp_path / "prompttest.yaml", f"""
{name_line}
prompt: go
cases:
  - name: one
    expect: []
""")
    assert load_suite(path).name == tmp_path.name


def test_rejects_both_prompt_and_prompt_file(tmp_path: Path):
    path = _write(
        tmp_path / "tests.yaml",
        """
prompt: inline
prompt_file: prompt.md
cases:
  - name: a
    expect:
      - contains: x
""",
    )
    with pytest.raises(SuiteLoadError, match="either `prompt` or `prompt_file`"):
        load_suite(path)


def test_rejects_duplicate_case_names(tmp_path: Path):
    path = _write(
        tmp_path / "tests.yaml",
        """
prompt: hi
cases:
  - name: a
    expect:
      - contains: x
  - name: a
    expect:
      - contains: y
""",
    )
    with pytest.raises(SuiteLoadError, match="duplicate case name 'a'"):
        load_suite(path)


def test_discover_skips_venv_and_finds_named_files(tmp_path: Path):
    _write(
        tmp_path / "examples" / "one" / "tests.yaml",
        "prompt: x\ncases:\n  - name: a\n    expect:\n      - contains: x\n",
    )
    _write(
        tmp_path / "custom.prompttest.yaml",
        "prompt: x\ncases:\n  - name: a\n    expect:\n      - contains: x\n",
    )
    _write(
        tmp_path / ".venv" / "tests.yaml",
        "prompt: ignore\ncases:\n  - name: a\n    expect:\n      - contains: x\n",
    )
    found = {path.name for path in discover_suite_files([tmp_path])}
    assert found == {"tests.yaml", "custom.prompttest.yaml"}


def test_discover_only_skips_directories_below_the_search_root(tmp_path: Path):
    project = tmp_path / "build" / "project"
    suite = _write(project / "prompttest.yaml", "")
    nested = _write(project / "build" / "tests.yaml", "")
    _write(project / ".venv" / "tests.yaml", "")
    _write(project / "src" / ".git" / "tests.yaml", "")

    assert discover_suite_files([project]) == [suite]
    assert discover_suite_files([project / "build"]) == [nested]
    assert discover_suite_files([project, suite, nested]) == [suite, nested]


def test_discover_reports_paths_from_one_shot_iterable(tmp_path: Path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    with pytest.raises(SuiteLoadError) as error:
        discover_suite_files(iter((first, second)))

    assert f"No suite files found under {first}, {second}." in str(error.value)


def test_missing_path_raises(tmp_path: Path):
    with pytest.raises(SuiteLoadError, match="does not exist"):
        discover_suite_files([tmp_path / "missing"])


def test_loads_jsonl_rows_relative_to_suite_and_interpolates_expectations(
    tmp_path: Path,
):
    _write(
        tmp_path / "data" / "cases.jsonl",
        '{"word": "welcome", "response": "Welcome, Ada!"}\n'
        '{"word": "goodbye", "response": "Goodbye, Ada!"}\n',
    )
    suite_path = _write(
        tmp_path / "suites" / "tests.yaml",
        """prompt: "Say {{word}} to {{person}}"
cases:
  - from: ../data/cases.jsonl
    name: "greeting-{row}-{word}"
    vars:
      person: Ada
    expect:
      - contains: "{{word}}"
      - json_has:
          greeting: "{{word}}"
      - contains_any:
          - "{{word}}"
          - "{{person}}"
""",
    )

    suite = load_suite(suite_path)

    assert [case.name for case in suite.cases] == [
        "greeting-1-welcome",
        "greeting-2-goodbye",
    ]
    assert suite.cases[0].vars == {
        "word": "welcome",
        "response": "Welcome, Ada!",
        "person": "Ada",
    }
    assert suite.cases[0].response == "Welcome, Ada!"
    assert suite.cases[0].expect == [
        {"contains": "welcome"},
        {"json_has": {"greeting": "welcome"}},
        {"contains_any": ["welcome", "Ada"]},
    ]


def test_loads_csv_rows_and_uses_row_name_and_response(tmp_path: Path):
    _write(
        tmp_path / "cases.csv",
        "name,city,response\nparis,Paris,Hello Paris\nrome,Rome,Hello Rome\n",
    )
    path = _write(
        tmp_path / "tests.yaml",
        """prompt: "Greet {{city}}"
cases:
  - from: cases.csv
    name: "ignored-{row}"
    expect:
      - equals: "Hello {{city}}"
""",
    )

    suite = load_suite(path)

    assert [case.name for case in suite.cases] == ["paris", "rome"]
    assert [case.vars["city"] for case in suite.cases] == ["Paris", "Rome"]
    assert [case.response for case in suite.cases] == ["Hello Paris", "Hello Rome"]
    assert [case.expect for case in suite.cases] == [
        [{"equals": "Hello Paris"}],
        [{"equals": "Hello Rome"}],
    ]


def test_loads_csv_rows_with_utf8_bom(tmp_path: Path):
    (tmp_path / "cases.csv").write_bytes(
        b"\xef\xbb\xbfcity,response\nParis,Hello Paris\n"
    )
    path = _write(
        tmp_path / "tests.yaml",
        """prompt: "Greet {{city}}"
cases:
  - from: cases.csv
    name: "greet-{row}"
    expect:
      - equals: "Hello {{city}}"
""",
    )

    suite = load_suite(path)

    assert list(suite.cases[0].vars) == ["city", "response"]
    assert suite.cases[0].vars["city"] == "Paris"
    assert suite.cases[0].expect == [{"equals": "Hello Paris"}]


def test_external_row_responses_run_as_mock_fixtures(tmp_path: Path):
    _write(tmp_path / "cases.jsonl", '{"value": "alpha", "response": "alpha"}\n')
    path = _write(
        tmp_path / "tests.yaml",
        """prompt: "Return {{value}}"
cases:
  - from: cases.jsonl
    name: "case-{row}"
    expect:
      - equals: "{{value}}"
""",
    )

    result = run_suites([load_suite(path)])

    assert result.exit_code == 0
    assert result.results[0].output == "alpha"


def test_missing_external_cases_file_raises(tmp_path: Path):
    path = _write(
        tmp_path / "tests.yaml",
        """prompt: hi
cases:
  - from: missing.jsonl
    name: case-{row}
    expect:
      - contains: hi
""",
    )

    with pytest.raises(SuiteLoadError, match="external cases file not found"):
        load_suite(path)


def test_malformed_jsonl_raises_with_line_number(tmp_path: Path):
    _write(tmp_path / "cases.jsonl", '{"valid": 1}\nnot-json\n')
    path = _write(
        tmp_path / "tests.yaml",
        """prompt: hi
cases:
  - from: cases.jsonl
    name: case-{row}
    expect:
      - contains: hi
""",
    )

    with pytest.raises(SuiteLoadError, match=r"cases\.jsonl:2: invalid JSON"):
        load_suite(path)


def test_jsonl_rows_must_be_objects(tmp_path: Path):
    _write(tmp_path / "cases.jsonl", '["not", "an", "object"]\n')
    path = _write(
        tmp_path / "tests.yaml",
        """prompt: hi
cases:
  - from: cases.jsonl
    name: case-{row}
    expect:
      - contains: hi
""",
    )

    with pytest.raises(SuiteLoadError, match="each JSONL row must be an object"):
        load_suite(path)


@pytest.mark.parametrize(
    "csv_data, message",
    [
        ("", "valid column headers"),
        ("\\nname,response\\nbeta,yes\\n", "valid column headers"),
        ("name, \\nbeta,yes\\n", "valid column headers"),
        ("value,value\\na,b\\n", "duplicate column headers"),
        ("value,extra\\na\\n", "missing values in CSV row"),
        ("value\\n\"unterminated\\n", "Cannot read external cases file"),
    ],
)
def test_invalid_csv_raises_suite_load_error(
    tmp_path: Path, csv_data: str, message: str
):
    _write(tmp_path / "cases.csv", csv_data.replace("\\n", "\n"))
    path = _write(
        tmp_path / "tests.yaml",
        """prompt: hi
cases:
  - from: cases.csv
    name: case-{row}
    expect:
      - contains: hi
""",
    )

    with pytest.raises(SuiteLoadError, match=message):
        load_suite(path)


@pytest.mark.parametrize(
    "csv_data, line_number, message",
    [
        ('name,response\nalpha,"hello\nworld"\nbeta\n', 4, "missing values"),
        ('name,response\nalpha,"hello\nworld"\nbeta,yes,extra\n', 4, "too many values"),
        ("name,response\nalpha,yes\n\nbeta\n", 4, "missing values"),
        ("name,response\nalpha,yes\n\nbeta,yes,extra\n", 4, "too many values"),
        ("name,response\nbeta\n", 2, "missing values"),
        ("name,response\nbeta,yes,extra\n", 2, "too many values"),
        ('name,response\n"bad\nrow"\n', 2, "missing values"),
        ('name,response\n"bad\nrow",yes,extra\n', 2, "too many values"),
        ('name,response\n\n"bad\nrow"\n', 3, "missing values"),
        ('name,response\n\n"bad\nrow",yes,extra\n', 3, "too many values"),
        ('name,response\nalpha,"hello\n\nworld"\n\nbeta\n', 6, "missing values"),
        ('name,response\r\nalpha,"hello\r\n\r\nworld"\r\n\r\n"bad\r\nrow",yes,extra\r\n', 6, "too many values"),
        ('"display\nname",response\nbeta\n', 3, "missing values"),
        ("name,response\n   \n", 2, "missing values"),
        ('name,response\n""\n', 2, "missing values"),
    ],
)
def test_invalid_csv_reports_physical_line(tmp_path, csv_data, line_number, message):
    source = tmp_path / "cases.csv"
    source.write_bytes(csv_data.encode("utf-8"))
    path = _write(
        tmp_path / "tests.yaml",
        """prompt: hi
cases:
  - from: cases.csv
    name: case-{row}
    expect:
      - not_empty: true
""",
    )

    with pytest.raises(SuiteLoadError) as exc:
        load_suite(path)

    assert str(exc.value) == f"{source}:{line_number}: {message} in CSV row"


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_loads_multiline_csv_rows(tmp_path, newline):
    csv_data = 'name,response\nalpha,"hello,\n\n""world"""\n\nbeta,yes\n\n'
    (tmp_path / "cases.csv").write_bytes(csv_data.replace("\n", newline).encode("utf-8"))
    path = _write(
        tmp_path / "tests.yaml",
        """prompt: hi
provider: mock
cases:
  - from: cases.csv
    name: case-{row}
    expect:
      - not_empty: true
""",
    )

    suite = load_suite(path)

    assert [case.name for case in suite.cases] == ["alpha", "beta"]
    assert [case.response for case in suite.cases] == [
        f'hello,{newline}{newline}"world"',
        "yes",
    ]


@pytest.mark.parametrize(
    "filename, content",
    [
        ("cases.jsonl", "\n  \n"),
        ("cases.csv", "name,value\n"),
        ("cases.csv", "name,value\n\n\n"),
    ],
)
def test_empty_external_dataset_raises(
    tmp_path: Path, filename: str, content: str
):
    _write(tmp_path / filename, content)
    path = _write(
        tmp_path / "tests.yaml",
        f"""prompt: hi
cases:
  - from: {filename}
    name: case-{{row}}
    expect:
      - contains: hi
""",
    )

    with pytest.raises(SuiteLoadError, match="contains no rows"):
        load_suite(path)


def test_expands_environment_variables_in_prompt_vars_and_provider(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PROMPTTEST_TEST_GREETING", "Hello")
    monkeypatch.setenv("PROMPTTEST_TEST_PERSON", "Ada")
    monkeypatch.setenv("PROMPTTEST_TEST_BASE_URL", "https://models.test/v1")
    path = _write(
        tmp_path / "prompttest.yaml",
        """prompt: "${PROMPTTEST_TEST_GREETING} {{person}}"
provider:
  name: openai
  base_url: ${PROMPTTEST_TEST_BASE_URL}
  model: ${PROMPTTEST_TEST_MODEL:-mock-small}
cases:
  - name: one
    vars:
      person: ${PROMPTTEST_TEST_PERSON}
    expect:
      - contains: "{{person}}"
""",
    )

    suite = load_suite(path)

    assert suite.prompt_template == "Hello {{person}}"
    assert suite.provider.base_url == "https://models.test/v1"
    assert suite.provider.model == "mock-small"
    assert suite.cases[0].vars == {"person": "Ada"}


def test_missing_environment_variable_fails_the_load_with_its_name(tmp_path):
    path = _write(
        tmp_path / "prompttest.yaml",
        """prompt: "POST ${PROMPTTEST_TEST_MISSING_URL}"
cases:
  - name: one
    expect: []
""",
    )

    with pytest.raises(
        SuiteLoadError, match="PROMPTTEST_TEST_MISSING_URL"
    ) as excinfo:
        load_suite(path)
    assert "prompt" in str(excinfo.value)


def test_invalid_utf8_suite_reports_its_path(tmp_path: Path):
    path = tmp_path / "tests.yaml"
    path.write_bytes(b"prompt: \xff\n")
    with pytest.raises(SuiteLoadError) as exc_info:
        load_suite(path)
    assert str(path) in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, UnicodeDecodeError)


def test_invalid_utf8_prompt_file_reports_its_path(tmp_path: Path):
    prompt = tmp_path / "prompt.md"
    prompt.write_bytes(b"Say \xff.")
    suite = _write(tmp_path / "tests.yaml", "prompt_file: prompt.md\ncases: []\n")
    with pytest.raises(SuiteLoadError) as exc_info:
        load_suite(suite)
    assert str(suite) in str(exc_info.value)
    assert str(prompt) in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, UnicodeDecodeError)


@pytest.mark.parametrize("value", ["[]", "''", "false", "0", "[one]", "'one'", "true", "1"])
def test_provider_responses_rejects_non_mappings(tmp_path: Path, value: str):
    path = _write(tmp_path / "prompttest.yaml", f"""
prompt: go
provider:
  responses: {value}
cases:
  - name: one
    expect: []
""")
    with pytest.raises(SuiteLoadError, match=r"provider\.responses"):
        load_suite(path)


@pytest.mark.parametrize("responses", ["", "responses: null", "responses: {}"])
def test_provider_responses_allows_empty_mappings(tmp_path: Path, responses: str):
    path = _write(tmp_path / "prompttest.yaml", f"""
prompt: go
provider:
  name: mock
  {responses}
cases:
  - name: one
    expect: []
""")
    assert load_suite(path).provider.responses == {}


@pytest.mark.parametrize("value", ["[]", '""', "false", "0"])
def test_case_vars_rejects_falsy_non_mappings(tmp_path, value):
    path = _write(tmp_path / "prompttest.yaml", f"""
prompt: go
cases:
  - name: one
    vars: {value}
    expect: []
""")
    with pytest.raises(SuiteLoadError, match=r"cases\[0\].*vars must be a mapping"):
        load_suite(path)


@pytest.mark.parametrize("field", ["", "vars: null", "vars: {}"])
def test_case_vars_defaults_to_empty_mapping(tmp_path, field):
    path = _write(tmp_path / "prompttest.yaml", f"""
prompt: go
cases:
  - name: one
    {field}
    expect: []
""")
    assert load_suite(path).cases[0].vars == {}


@pytest.mark.parametrize(
    "csv_data, line",
    [
        ('"unfinished header\n', 1),
        ('name,response\nalpha,"one\ntwo"\n\nbeta,"bad\nfield\n', 5),
        ('name,response\nalpha,"reply"x\n', 2),
    ],
)
def test_csv_parse_error_reports_record_start(tmp_path, csv_data, line):
    source = _write(tmp_path / "cases.csv", csv_data)
    path = _write(
        tmp_path / "tests.yaml",
        "prompt: hi\ncases:\n  - from: cases.csv\n    expect:\n      - contains: hi\n",
    )

    with pytest.raises(SuiteLoadError) as exc:
        load_suite(path)
    assert f"Cannot read external cases file {source}:{line}:" in str(exc.value)
