"""Provider registry.

``provider`` and ``model`` are resolved independently: the provider decides the
wire protocol and endpoint, the model decides the window, the output cap and
the tokenizer.  That separation is what allows the same session to switch from
``claude-sonnet-4-5`` to ``deepseek-chat`` without touching the loop.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from vela.config.models import LlmConfig, ProviderConfig
from vela.errors import ConfigError, UnknownModelError, UnknownProviderError
from vela.llm.anthropic_provider import AnthropicProvider
from vela.llm.base import LlmProvider
from vela.llm.mock_provider import MockProvider
from vela.llm.openai_provider import OpenAICompatibleProvider
from vela.models import ModelSpec, resolve_model
from vela.tokens.base import BaseTokenCounter
from vela.tokens.registry import TokenCounterRegistry

_DEFAULT_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


@dataclass(slots=True)
class ProviderContext:
    """Everything a provider factory needs, already resolved."""

    spec: ModelSpec
    config: ProviderConfig
    api_key: str
    counter: BaseTokenCounter
    timeout_s: float
    transport: httpx.AsyncBaseTransport | None
    env: Mapping[str, str]


ProviderBuilder = Callable[[ProviderContext], LlmProvider]
_BUILDERS: dict[str, ProviderBuilder] = {}


def register_provider_kind(kind: str, builder: ProviderBuilder) -> None:
    """Register a wire protocol implementation (plugin point)."""
    _BUILDERS[kind] = builder


def _build_anthropic(ctx: ProviderContext) -> LlmProvider:
    return AnthropicProvider(
        ctx.spec,
        api_key=ctx.api_key,
        counter=ctx.counter,
        base_url=ctx.config.base_url,
        timeout_s=ctx.timeout_s,
        transport=ctx.transport,
        extra_headers=ctx.config.headers or None,
    )


def _build_openai(ctx: ProviderContext) -> LlmProvider:
    return OpenAICompatibleProvider(
        ctx.spec,
        api_key=ctx.api_key,
        counter=ctx.counter,
        base_url=ctx.config.base_url or "https://api.openai.com/v1",
        timeout_s=ctx.timeout_s,
        transport=ctx.transport,
        extra_headers=ctx.config.headers or None,
    )


def _build_mock(ctx: ProviderContext) -> LlmProvider:
    """Build the scripted provider, optionally from a JSON script."""
    script_path = ctx.env.get("VELA_MOCK_SCRIPT")
    turns = None
    if script_path:
        path = Path(script_path).expanduser()
        if not path.exists():
            raise ConfigError(f"VELA_MOCK_SCRIPT not found: {path}", key="VELA_MOCK_SCRIPT")
        return MockProvider.from_file(path, ctx.spec, counter=ctx.counter)
    return MockProvider(ctx.spec, counter=ctx.counter, turns=turns)


register_provider_kind("anthropic", _build_anthropic)
register_provider_kind("openai", _build_openai)
register_provider_kind("mock", _build_mock)


class ProviderRegistry:
    """Creates providers from configuration, with model metadata resolution."""

    def __init__(
        self,
        llm_config: LlmConfig,
        counters: TokenCounterRegistry,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._llm = llm_config
        self._counters = counters
        self._transport = transport
        self._env = dict(os.environ if env is None else env)

    # -- introspection -----------------------------------------------------

    def available_providers(self) -> list[str]:
        return sorted(self._llm.providers)

    def describe(self) -> list[dict[str, Any]]:
        """Summarise configured providers for ``vela doctor``."""
        rows: list[dict[str, Any]] = []
        for name, provider in sorted(self._llm.providers.items()):
            key_env = provider.api_key_env or _DEFAULT_KEY_ENV.get(provider.kind, "")
            rows.append(
                {
                    "provider": name,
                    "kind": provider.kind,
                    "base_url": provider.base_url,
                    "api_key_env": key_env,
                    "credential_present": bool(self._env.get(key_env)) if key_env else True,
                    "default_model": provider.default_model,
                }
            )
        return rows

    # -- resolution --------------------------------------------------------

    def resolve(
        self, *, provider: str | None = None, model: str | None = None
    ) -> LlmProvider:
        """Resolve provider and model independently, then build the provider."""
        provider_name = (provider or self._llm.provider).strip()
        provider_config = self._llm.providers.get(provider_name)
        if provider_config is None:
            raise UnknownProviderError(
                f"provider {provider_name!r} is not configured; "
                f"known providers: {', '.join(self.available_providers()) or '<none>'}"
            )

        model_id = (model or provider_config.default_model or self._llm.default_model).strip()
        spec = self._spec_for(model_id, provider_config)
        counter = self._counters.for_spec(spec)

        api_key = ""
        if provider_config.kind != "mock":
            key_env = provider_config.api_key_env or _DEFAULT_KEY_ENV.get(
                provider_config.kind, f"{provider_config.kind.upper()}_API_KEY"
            )
            api_key = self._env.get(key_env, "").strip()
            if not api_key:
                raise ConfigError(
                    f"provider {provider_name!r} requires {key_env} to be set",
                    key=key_env,
                )

        builder = _BUILDERS.get(provider_config.kind)
        if builder is None:
            raise UnknownProviderError(
                f"no implementation for provider kind {provider_config.kind!r}; "
                f"available kinds: {', '.join(sorted(_BUILDERS))}"
            )

        return builder(
            ProviderContext(
                spec=spec,
                config=provider_config,
                api_key=api_key,
                counter=counter,
                timeout_s=provider_config.timeout_s,
                transport=self._transport,
                env=self._env,
            )
        )

    def _spec_for(self, model_id: str, provider_config: ProviderConfig) -> ModelSpec:
        """Resolve the model spec, applying any declared override."""
        bare = model_id.rpartition(":")[2] or model_id
        override = self._llm.models.get(bare) or self._llm.models.get(model_id)

        try:
            spec = resolve_model(model_id, provider_hint=provider_config.kind)
        except UnknownModelError:
            if override is None or override.context_window is None:
                raise
            return ModelSpec(
                id=bare,
                provider=override.provider or provider_config.kind,
                context_window=override.context_window,
                max_output_tokens=override.max_output_tokens or 4096,
                encoding=override.encoding or "cl100k_base",
                input_price_per_mtok=override.input_price_per_mtok,
                output_price_per_mtok=override.output_price_per_mtok,
            )

        if override is None:
            return spec

        return dataclasses.replace(
            spec,
            context_window=override.context_window or spec.context_window,
            max_output_tokens=override.max_output_tokens or spec.max_output_tokens,
            encoding=override.encoding or spec.encoding,
            input_price_per_mtok=(
                override.input_price_per_mtok
                if override.input_price_per_mtok is not None
                else spec.input_price_per_mtok
            ),
            output_price_per_mtok=(
                override.output_price_per_mtok
                if override.output_price_per_mtok is not None
                else spec.output_price_per_mtok
            ),
        )


__all__ = [
    "ProviderContext",
    "ProviderRegistry",
    "register_provider_kind",
]
