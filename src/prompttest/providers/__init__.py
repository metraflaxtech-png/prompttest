"""Completion providers."""

from __future__ import annotations

from prompttest.errors import ProviderError
from prompttest.model import ProviderConfig
from prompttest.providers.base import Provider
from prompttest.providers.mock import MockProvider
from prompttest.providers.openai_compat import OpenAICompatProvider

_ALIASES = {
    "mock": "mock",
    "openai": "openai",
    "openai-compatible": "openai",
    "openai_compat": "openai",
    "openai-compat": "openai",
}


def build_provider(
    config: ProviderConfig,
    *,
    override: str | None = None,
    model_override: str | None = None,
) -> Provider:
    """Construct a provider from suite config, with optional CLI overrides."""
    name = (override or config.name or "mock").strip().lower()
    resolved = _ALIASES.get(name)
    if resolved is None:
        raise ProviderError(
            f"Unknown provider '{name}' (known: mock, openai, openai-compatible)"
        )

    if model_override:
        config = ProviderConfig(
            name=config.name,
            responses=config.responses,
            default_response=config.default_response,
            model=model_override,
            base_url=config.base_url,
            temperature=config.temperature,
            timeout=config.timeout,
            api_key_env=config.api_key_env,
        )

    if resolved == "mock":
        return MockProvider(config)
    return OpenAICompatProvider(config)


__all__ = ["MockProvider", "OpenAICompatProvider", "Provider", "build_provider"]
