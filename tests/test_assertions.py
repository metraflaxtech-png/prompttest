import pytest

from prompttest.assertions import run_assertions


def _ok(name, output, value):
    results = run_assertions(output, [{name: value}])
    assert len(results) == 1
    assert results[0].passed, results[0].message


def _fail(name, output, value, match=None):
    results = run_assertions(output, [{name: value}])
    assert len(results) == 1
    assert not results[0].passed
    if match:
        assert match in results[0].message


@pytest.mark.parametrize("name", ["min_chars", "max_chars", "min_words", "max_words"])
@pytest.mark.parametrize("limit", [float("inf"), float("-inf")])
def test_infinite_length_limits_fail_with_integer_diagnostic(name, limit):
    _fail(name, "hello world", limit, match=f"{name} expects an integer")


def test_contains_and_not_contains():
    _ok("contains", "hello world", "world")
    _fail("contains", "hello", "world", match="expected 'world'")
    _ok("not_contains", "hello", "bye")
    _fail("not_contains", "hello", "ell")


def test_contains_rejects_lists():
    _fail("contains", "abc", ["a"], match="contains_all")


def test_contains_ignore_case():
    _ok("contains_ignore_case", "Paris", "paris")
    _ok("contains_ignore_case", "paris", "PARIS")
    _fail("contains_ignore_case", "Paris", "London", match="expected 'London'")
    _fail("contains_ignore_case", "Paris", ["paris"], match="contains_all")


def test_contains_all_and_any():
    _ok("contains_all", "one two three", ["one", "three"])
    _fail("contains_all", "one two", ["one", "four"], match="four")
    _ok("contains_any", "alpha", ["z", "alp"])
    _fail("contains_any", "alpha", ["z", "q"], match="one of")


def test_contains_count():
    _ok("contains_count", "- a\n- b\n- c", {"value": "- ", "min": 3})
    _fail("contains_count", "- a", {"value": "- ", "min": 3}, match="at least 3")
    _ok("contains_count", "all done", {"value": "TODO", "max": 0})
    _fail(
        "contains_count", "TODO TODO", {"value": "TODO", "max": 0}, match="at most 0"
    )
    _ok("contains_count", "one error", {"value": "error", "exactly": 1})
    _fail(
        "contains_count",
        "error error",
        {"value": "error", "exactly": 1},
        match="exactly 1",
    )
    _ok("contains_count", "xx", {"value": "x", "min": 1, "max": 3})
    _fail("contains_count", "xxxx", {"value": "x", "min": 1, "max": 3})
    # Counting is case-sensitive and non-overlapping.
    _ok("contains_count", "aaa", {"value": "aa", "exactly": 1})
    _ok("contains_count", "Error error", {"value": "error", "exactly": 1})


def test_contains_count_rejects_bad_arguments():
    _fail("contains_count", "x", {"min": 1}, match="non-empty 'value'")
    _fail("contains_count", "x", {"value": "", "min": 1}, match="non-empty 'value'")
    _fail("contains_count", "x", {"value": "x"}, match="at least one of")
    _fail(
        "contains_count",
        "x",
        {"value": "x", "exactly": 1, "min": 1},
        match="cannot be combined",
    )
    _fail("contains_count", "x", {"value": "x", "min": True}, match="non-negative")
    _fail("contains_count", "x", {"value": "x", "max": 1.5}, match="non-negative")
    _fail("contains_count", "x", {"value": "x", "exactly": -1}, match="non-negative")
    _fail("contains_count", "x", "x", match="expects a mapping")


def test_regex_and_invalid_regex():
    _ok("regex", "error: boom", r"error:\s+\w+")
    _fail("regex", "ok", r"^error", match="did not match")
    _fail("regex", "ok", "[", match="invalid regex")


def test_not_regex_passes_when_pattern_matches_nothing():
    _ok("not_regex", "all good", r"^error")
    _ok("not_regex", "all good\nstill good", r"error:\s+\w+")


def test_not_regex_fails_when_pattern_matches():
    _fail("not_regex", "error: boom", r"error:\s+\w+", match="matched output")
    # Multiline semantics: ^error matches a later line, same as regex.
    _fail("not_regex", "all good\nerror: boom", r"^error", match="matched output")


def test_not_regex_fail_message_names_pattern_and_value():
    pattern = r"error:\s+\w+"
    result = run_assertions("error: boom", [{"not_regex": pattern}])[0]
    assert not result.passed
    assert repr(pattern) in result.message
    assert "error: boom" in result.message


def test_not_regex_invalid_pattern_uses_regex_error_message():
    regex_result = run_assertions("ok", [{"regex": "["}])[0]
    not_regex_result = run_assertions("ok", [{"not_regex": "["}])[0]
    assert not regex_result.passed
    assert not not_regex_result.passed
    assert "invalid regex" in not_regex_result.message
    assert not_regex_result.message == regex_result.message


def test_equals_variants():
    _ok("equals", "  bug\n", "bug")
    _fail("equals", "bug", "feature")
    _ok("equals_exact", "bug\n", "bug\n")
    _fail("equals_exact", "bug\n", "bug")
    _ok("equals_ignore_case", "Bug", "BUG")


def test_starts_and_ends_with():
    _ok("starts_with", "  hello there", "hello")
    _ok("starts_with", "hello there", "hello")
    _fail("starts_with", "say hello", "hello")
    _ok("ends_with", "hello there  ", "there")
    _fail("ends_with", "there it is", "there")


def test_line_bounds():
    _ok("min_lines", "one\ntwo", 2)
    _fail("min_lines", "one", 2, match="at least 2")
    _ok("max_lines", "one\ntwo", 2)
    _fail("max_lines", "one\ntwo\nthree", 2, match="at most 2")
    _ok("max_lines", "", 0)
    _fail("min_lines", "one", -1, match="non-negative")
    _fail("max_lines", "one", True, match="non-negative")
    _fail("min_lines", "one", 1.5, match="non-negative")


def test_length_and_word_counts():
    _ok("min_chars", "abcd", 4)
    _fail("min_chars", "ab", 4, match="at least 4")
    _ok("max_chars", "ab", 2)
    _fail("max_chars", "abcd", 2, match="at most 2")
    _ok("min_words", "one two", 2)
    _fail("min_words", "one", 2)
    _ok("max_words", "one two", 2)
    _fail("max_words", "one two three", 2)


@pytest.mark.parametrize("value", ["false", "true", None, 0, 1, [], {}])
def test_not_empty_requires_boolean(value):
    _fail("not_empty", "nonempty", value, match="boolean")


def test_not_empty_and_one_of():
    _ok("not_empty", "x", True)
    _fail("not_empty", "  ", True, match="empty")
    _ok("not_empty", "   ", False)
    _fail("not_empty", "nonempty", False)
    _ok("one_of", " bug ", ["bug", "feature"])
    _fail("one_of", "other", ["bug", "feature"], match="one of")


def test_not_one_of():
    _ok("not_one_of", "feature", ["bug", "question"])
    _ok("not_one_of", " other ", ["bug", "feature"])
    _fail("not_one_of", " bug ", ["bug", "feature"], match="not to be one of")
    _fail("not_one_of", "x", "bug", match="non-empty list")
    _fail("not_one_of", "x", [], match="non-empty list")


def test_is_json_and_fenced_json():
    _ok("is_json", '{"a": 1}', True)
    _ok("is_json", "```json\n{\"a\": 1}\n```", True)
    _fail("is_json", "not json", True, match="not valid JSON")
    _fail("is_json", '{"a": 1}', False)


def test_is_boolean():
    for output in ("yes", "NO", " True ", "\tFaLsE\n"):
        _ok("is_boolean", output, True)
        _fail("is_boolean", output, False, match="expected output not to be")
    for output in ("y", "1", "Yes.", "yes please", "yes, it is", "", "   "):
        _fail("is_boolean", output, True, match="expected output to be")
        _ok("is_boolean", output, False)


def test_is_boolean_failure_includes_output_preview():
    _fail("is_boolean", "yes please", True, match="'yes please'")
    _fail("is_boolean", "NO", False, match="'NO'")


def test_is_boolean_rejects_non_boolean_arguments():
    for value in ("true", "false", "", 1, 0, None, [], {}):
        _fail("is_boolean", "yes", value, match="expects a boolean")


def test_is_boolean_in_known_assertions():
    from prompttest.assertions import KNOWN_ASSERTIONS

    assert "is_boolean" in KNOWN_ASSERTIONS


def test_is_number():
    _ok("is_number", "42", True)
    _ok("is_number", "-3.5", True)
    _ok("is_number", "+.5", True)
    _ok("is_number", "5.", True)
    _ok("is_number", "1e3", True)
    _ok("is_number", "  42  ", True)
    _fail("is_number", "forty-two", True, match="finite number")
    _fail("is_number", "NaN", True)
    _fail("is_number", "Infinity", True)
    _fail("is_number", "-Infinity", True)
    _fail("is_number", "1,000", True)
    _fail("is_number", "42 kg", True)
    _fail("is_number", "", True)
    _fail("is_number", "1e999", True)
    _ok("is_number", "hello", False)
    _fail("is_number", "42", False, match="not to be a number")
    _fail("is_number", "42", "yes", match="expects a boolean")


def test_is_number_in_known_assertions():
    from prompttest.assertions import KNOWN_ASSERTIONS

    assert "is_number" in KNOWN_ASSERTIONS


def test_json_has():
    _ok("json_has", '{"title": "Boom", "severity": "high"}', {"severity": "high"})
    _fail(
        "json_has",
        '{"title": "Boom", "severity": "low"}',
        {"severity": "high"},
        match="expected 'high'",
    )
    _fail("json_has", '{"title": "Boom"}', {"severity": "high"}, match="missing keys")
    _fail("json_has", "nope", {"a": 1}, match="not valid JSON")
    _fail("json_has", "[1, 2]", {"a": 1}, match="JSON object")


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize(("assertion", "expected"), [
    ("json_has", {"item": "desk"}),
    ("json_path", {"path": "item", "equals": "desk"}),
])
def test_json_lookup_rejects_nonstandard_constants(constant, assertion, expected):
    output = f'{{"item": "desk", "score": {constant}}}'
    _fail(assertion, output, expected, match=f"nonstandard JSON constant {constant}")
    quoted_output = f'{{"item": "desk", "score": "{constant}"}}'
    _ok(assertion, quoted_output, expected)


def test_unknown_assertion_and_empty_expect():
    results = run_assertions("x", [{"nope": 1}])
    assert not results[0].passed
    assert "unknown assertion" in results[0].message
    results = run_assertions("x", [])
    assert not results[0].passed
    assert "at least one" in results[0].message


def test_multiple_assertions_in_one_item():
    results = run_assertions("bug", [{"contains": "bug", "max_chars": 3}])
    assert [item.passed for item in results] == [True, True]


def test_json_schema_objects_and_strings():
    import json

    schema = {'type': 'object', 'required': ['status'], 'properties': {'status': {'type': 'string', 'enum': ['ok', 'error']}}}
    for value in (schema, json.dumps(schema)):
        _ok('json_schema', '{"status":"ok","extra":1}', value)
        _ok('json_schema', '```json\n{"status":"ok"}\n```', value)
        _fail('json_schema', '{}', value, 'missing required')
        _fail('json_schema', '{"status":1}', value, '$.status')
        _fail('json_schema', '{"status":"unknown"}', value, 'enum')
    _ok('json_schema', 'null', {})


def test_json_schema_types_and_nested_properties():
    rows = [
        ('{}', 'object', True), ('[]', 'array', True), ('"s"', 'string', True),
        ('true', 'boolean', True), ('null', 'null', True), ('1.5', 'number', True),
        ('1', 'integer', True), ('1.0', 'integer', True), ('true', 'integer', False),
        ('false', 'number', False), ('1', 'boolean', False), ('1.5', 'integer', False),
        ('[]', 'object', False), ('null', 'object', False),
    ]
    for output, kind, passed in rows:
        result, = run_assertions(output, [{'json_schema': {'type': kind}}])
        assert result.passed is passed, (output, kind, result.message)
    schema = {'type': 'object', 'properties': {'user': {'type': 'object', 'required': ['id'], 'properties': {'id': {'type': 'integer'}}}}}
    _ok('json_schema', '{"user":{"id":3}}', schema)
    _fail('json_schema', '{"user":{}}', schema, '$.user')
    _ok('json_schema', '{}', schema)  # Properties do not implicitly require keys.
    _ok('json_schema', 'null', {'type': ['string', 'null']})


def test_json_schema_enum_uses_json_equality_not_python_boolean_equality():
    _fail('json_schema', 'true', {'enum': [1]}, 'enum')
    _fail('json_schema', '{"a":[true]}', {'enum': [{'a': [1]}]}, 'enum')
    _ok('json_schema', '1.0', {'enum': [1]})
    _ok('json_schema', '{"a":[1.0]}', {'enum': [{'a': [1]}]})


def test_json_schema_bad_output_and_schema_fail_without_raising():
    for output in ('not json', '{"a":', 'NaN', '{"a":Infinity}', '[' * 2000):
        _fail('json_schema', output, {}, 'output is not valid JSON')
    for schema in (None, [], True, 'not json', '[]', {'type': 'unknown'}, {'type': []}, {'required': 'id'}, {'required': [1]}, {'properties': []}, {'properties': {'unused': {'type': 'unknown'}}}, {'enum': []}, {'enum': float('nan')}, {'items': {'type': 'string'}}):
        _fail('json_schema', '{}', schema, 'invalid schema')


def test_json_path_resolves_dotted_and_indexed_paths():
    _ok('json_path', '{"user": {"roles": ["admin", "dev"]}}', {'path': 'user.roles[0]', 'equals': 'admin'})
    _ok('json_path', '{"user": {"roles": ["admin", "dev"]}}', {'path': 'user.roles[1]', 'equals': 'dev'})
    _ok('json_path', '```json\n{"user": {"id": 3}}\n```', {'path': 'user.id', 'equals': 3})
    _ok('json_path', '[{"id": 7}, {"id": 8}]', {'path': '[1].id', 'equals': 8})
    _ok('json_path', '{"a": [{"b": [true]}]}', {'path': 'a[0].b[0]', 'equals': True})
    _ok('json_path', '{"a": {"b": null}}', {'path': 'a.b', 'equals': None})


def test_json_path_failure_names_path_expected_and_actual():
    result = run_assertions('{"user": {"roles": ["dev"]}}', [{'json_path': {'path': 'user.roles[0]', 'equals': 'admin'}}])[0]
    assert not result.passed
    assert 'user.roles[0]' in result.message
    assert repr('admin') in result.message
    assert repr('dev') in result.message
    _fail('json_path', '{"count": 2}', {'path': 'count', 'equals': 3}, match="'count'")


def test_json_path_missing_path_fails():
    rows = [
        ('{"user": {}}', 'user.roles[0]'),            # key absent
        ('{"user": "api"}', 'user.roles'),            # walks into a scalar
        ('{"user": {"roles": []}}', 'user.roles[0]'),  # index past the end
        ('[]', 'user'),                               # string segment on a list
        ('{"a": 1}', 'a.b'),
    ]
    for output, path in rows:
        result = run_assertions(output, [{'json_path': {'path': path, 'equals': 'admin'}}])[0]
        assert not result.passed, (output, path)
        assert 'not found' in result.message
        assert path in result.message


def test_json_path_malformed_path_fails():
    for path in ('', 'user.', '.user', 'user..id', 'user[', 'user[0', 'user[]', 'user[a]', 'user[0]x', 'user[0][', 'user]0'):
        result = run_assertions('{"user": {"id": 1}}', [{'json_path': {'path': path, 'equals': 1}}])[0]
        assert not result.passed, path
        assert 'invalid json_path' in result.message


def test_json_path_rejects_bad_value_and_non_json_output():
    for value in ('user.id', {}, {'path': 'user.id'}, {'equals': 1}, None):
        _fail('json_path', '{}', value, match='json_path expects a mapping with `path` and `equals`')
    for output in ('not json', '{"a":', '[' * 2000):
        _fail('json_path', output, {'path': 'a', 'equals': 1}, match='not valid JSON')


def test_json_path_uses_json_equality_not_python_boolean_equality():
    _fail('json_path', '{"flag": true}', {'path': 'flag', 'equals': 1}, match='expected 1, got True')
    _ok('json_path', '{"flag": 1.0}', {'path': 'flag', 'equals': 1})
    _ok('json_path', '{"user": {"id": 3}}', {'path': 'user', 'equals': {'id': 3}})


def test_similar_to_pass_and_default_threshold():
    _ok('similar_to', '  hello world!  ', {'text': 'hello world'})
    _ok('similar_to', 'hello there', {'text': 'hello world', 'min_ratio': 0.5})


def test_similar_to_fail_shows_ratio_and_preview():
    _fail('similar_to', 'completely different', {'text': 'hello world'}, match='similarity ')
    _fail('similar_to', 'completely different', {'text': 'hello world'}, match='completely different')


def test_similar_to_invalid_input_and_min_ratio():
    _fail('similar_to', 'hello', 'hello', match='similar_to expects a mapping')
    _fail('similar_to', 'hello', {}, match='similar_to expects a mapping')
    for bad_ratio in (-0.1, 1.1, 10**400, -(10**400), '0.8', True, None):
        _fail('similar_to', 'hello', {'text': 'hello', 'min_ratio': bad_ratio}, match='min_ratio must be a number between 0 and 1')


def test_max_line_length():
    _ok("max_line_length", "short\nlines", 72)
    _ok("max_line_length", "exactly\n72", 7)
    _fail(
        "max_line_length",
        "ok\ntoo long here",
        5,
        match="line 2 has 13 characters; expected at most 5",
    )
    _fail("max_line_length", "one", -1, match="non-negative")
    _fail("max_line_length", "one", True, match="non-negative")
    _fail("max_line_length", "one", 1.5, match="non-negative")
    _fail("max_line_length", "one", "72", match="non-negative")


def test_is_yaml_accepts_plain_and_fenced_yaml():
    _ok("is_yaml", "name: build\nsteps:\n  - run\n", True)
    _ok("is_yaml", "```yaml\nname: build\nsteps:\n  - run\n```\n", True)
    _ok("is_yaml", "```yml\nname: build\n```\n", True)


def test_is_yaml_rejects_broken_yaml():
    _fail("is_yaml", "name: build\n  bad: [unclosed\n", True)


def test_is_yaml_false_rejects_yaml_and_accepts_broken_yaml():
    _fail("is_yaml", "name: build\n", False)
    _ok("is_yaml", "name: [unclosed\n", False)


def test_is_yaml_treats_a_loader_error_as_not_yaml():
    _fail("is_yaml", "date: 2026-13-01\n", True)
    _ok("is_yaml", "date: 2026-13-01\n", False)
    _fail("is_yaml", "[" * 5000, True)
    _ok("is_yaml", "[" * 5000, False)


def test_is_yaml_keeps_leading_indentation_when_unfenced():
    _fail("is_yaml", "  name: build\nsteps:\n  - run\n", True)
    _ok("is_yaml", "  name: build\nsteps:\n  - run\n", False)


@pytest.mark.parametrize("name", ["is_json", "is_yaml"])
@pytest.mark.parametrize("value", ["false", 1, 0, None, [], {}])
def test_structured_output_requires_boolean_setting(name, value):
    _fail(name, "{}", value, match="expects a boolean")
