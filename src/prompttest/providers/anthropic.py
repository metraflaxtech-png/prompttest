"""Anthropic Messages API provider (stdlib HTTP only)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from prompttest.errors import ProviderError
from prompttest.model import Case, ProviderConfig

DEFAULT_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 1024


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        config: ProviderConfig,
        *,
        opener: Any | None = None,
    ) -> None:
        self._config = config
        self._opener = opener or urllib.request.urlopen

    def complete(self, prompt: str, case: Case) -> str:
        del case
        env_name = self._config.api_key_env or "ANTHROPIC_API_KEY"
        api_key = os.environ.get(env_name, "").strip()
        if not api_key and env_name != "ANTHROPIC_API_KEY":
            api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise ProviderError(
                f"No API key found. Set the {env_name} environment variable."
            )

        model = (self._config.model or "").strip()
        if not model:
            raise ProviderError(
                "Anthropic provider requires provider.model (for example claude-sonnet-4-5)."
            )

        base_url = (self._config.base_url or DEFAULT_BASE_URL).rstrip("/")
        url = f"{base_url}/v1/messages"
        payload = {
            "model": model,
            "max_tokens": DEFAULT_MAX_TOKENS,
            "temperature": self._config.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "x-api-key": api_key,
                "anthropic-version": ANTHROPIC_VERSION,
                "Content-Type": "application/json",
            },
        )
        try:
            with self._opener(request, timeout=self._config.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(
                f"Anthropic API returned HTTP {exc.code}: {detail[:500]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"Anthropic API request failed: {exc.reason}") from exc
        except TimeoutError as exc:
            raise ProviderError(
                f"Anthropic API timed out after {self._config.timeout}s"
            ) from exc

        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(f"API returned a non-JSON body: {exc}") from exc

        text = _first_text_block(data)
        if text is None:
            raise ProviderError(f"Unexpected API response shape: {data!r}")
        return text


def _first_text_block(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    content = data.get("content")
    if not isinstance(content, list) or not content:
        return None
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            if text is None:
                return None
            return text if isinstance(text, str) else str(text)
    first = content[0]
    if isinstance(first, dict) and "text" in first:
        text = first["text"]
        if text is None:
            return None
        return text if isinstance(text, str) else str(text)
    return None
