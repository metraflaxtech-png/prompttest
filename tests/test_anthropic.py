import json

import pytest

from prompttest.errors import ProviderError
from prompttest.loader import load_suite
from prompttest.model import Case, ProviderConfig
from prompttest.providers import build_provider
from prompttest.providers.anthropic import AnthropicProvider
from prompttest.runner import run_suites


class _FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status = status

    def read(self):
        if isinstance(self._payload, bytes):
            return self._payload
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_reads_first_text_block(monkeypatch):
    captured = {}

    def opener(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["api_key"] = request.get_header("X-api-key") or request.get_header("X-Api-Key")
        captured["version"] = request.get_header("Anthropic-version") or request.get_header(
            "Anthropic-Version"
        )
        return _FakeResponse(
            {"content": [{"type": "text", "text": "  bug  "}, {"type": "text", "text": "no"}]}
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    provider = AnthropicProvider(
        ProviderConfig(
            name="anthropic",
            model="claude-sonnet-4-5",
            temperature=0.0,
            timeout=11,
            api_key_env="ANTHROPIC_API_KEY",
        ),
        opener=opener,
    )
    output = provider.complete("hello", Case(name="x", expect=[{"equals": "bug"}]))
    assert output == "  bug  "
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["timeout"] == 11
    assert captured["body"]["model"] == "claude-sonnet-4-5"
    assert captured["body"]["messages"][0]["content"] == "hello"
    assert captured["body"]["max_tokens"] == 1024
    assert captured["api_key"] == "sk-ant-test"
    assert captured["version"] == "2023-06-01"


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    provider = AnthropicProvider(
        ProviderConfig(name="anthropic", model="claude-sonnet-4-5", api_key_env="ANTHROPIC_API_KEY")
    )
    with pytest.raises(ProviderError, match="No API key"):
        provider.complete("x", Case(name="x", expect=[{"contains": "x"}]))


def test_missing_model_raises(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    provider = AnthropicProvider(
        ProviderConfig(name="anthropic", api_key_env="ANTHROPIC_API_KEY")
    )
    with pytest.raises(ProviderError, match="requires provider.model"):
        provider.complete("x", Case(name="x", expect=[{"contains": "x"}]))


def test_unexpected_shape_raises(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    provider = AnthropicProvider(
        ProviderConfig(name="anthropic", model="claude-sonnet-4-5", api_key_env="ANTHROPIC_API_KEY"),
        opener=lambda request, timeout: _FakeResponse({"error": "nope"}),
    )
    with pytest.raises(ProviderError, match="Unexpected API response shape"):
        provider.complete("x", Case(name="x", expect=[{"contains": "x"}]))


def test_build_provider_defaults_anthropic_key_env(tmp_path, monkeypatch):
    path = tmp_path / "tests.yaml"
    path.write_text(
        """
prompt: "Hi"
provider:
  name: anthropic
  model: claude-sonnet-4-5
cases:
  - name: one
    expect:
      - equals: ok
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = run_suites([load_suite(path)])
    assert result.errors == 1
    assert "No API key" in (result.results[0].error or "")
    provider = build_provider(load_suite(path).provider)
    assert provider.name == "anthropic"
    assert provider._config.api_key_env == "ANTHROPIC_API_KEY"
