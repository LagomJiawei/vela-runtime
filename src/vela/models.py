"""Model catalog.

Every model carries explicit metadata — window, output cap, encoding, price.
A single global default would make compaction fire too late for small-window
models and too early for large ones, so an unknown model id is an error rather
than a guess.

The catalog is a *snapshot*, not a source of truth: deployments override or add
entries through ``[llm.models.<id>]`` in configuration (see
:class:`vela.config.models.ModelOverride`).

Prices are USD per million tokens, and are approximate — they are used for
reporting only, never for admission control.
"""

from __future__ import annotations

from dataclasses import dataclass

from vela.errors import UnknownModelError


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Everything known about one model: window, output cap, encoding, price."""
    id: str
    provider: str
    context_window: int
    max_output_tokens: int
    encoding: str = "cl100k_base"
    #: True when ``encoding`` is a proxy for a closed tokenizer (Anthropic).
    approximate_tokens: bool = False
    input_price_per_mtok: float | None = None
    output_price_per_mtok: float | None = None
    supports_tools: bool = True


_CATALOG: dict[str, ModelSpec] = {
    # ---- Anthropic -------------------------------------------------------
    "claude-sonnet-4-5": ModelSpec(
        id="claude-sonnet-4-5",
        provider="anthropic",
        context_window=200_000,
        max_output_tokens=64_000,
        encoding="cl100k_base",
        approximate_tokens=True,
        input_price_per_mtok=3.0,
        output_price_per_mtok=15.0,
    ),
    "claude-opus-4-1": ModelSpec(
        id="claude-opus-4-1",
        provider="anthropic",
        context_window=200_000,
        max_output_tokens=32_000,
        encoding="cl100k_base",
        approximate_tokens=True,
        input_price_per_mtok=15.0,
        output_price_per_mtok=75.0,
    ),
    "claude-haiku-4-5": ModelSpec(
        id="claude-haiku-4-5",
        provider="anthropic",
        context_window=200_000,
        max_output_tokens=64_000,
        encoding="cl100k_base",
        approximate_tokens=True,
        input_price_per_mtok=1.0,
        output_price_per_mtok=5.0,
    ),
    # ---- OpenAI ----------------------------------------------------------
    "gpt-4o": ModelSpec(
        id="gpt-4o",
        provider="openai",
        context_window=128_000,
        max_output_tokens=16_384,
        encoding="o200k_base",
        input_price_per_mtok=2.5,
        output_price_per_mtok=10.0,
    ),
    "gpt-4o-mini": ModelSpec(
        id="gpt-4o-mini",
        provider="openai",
        context_window=128_000,
        max_output_tokens=16_384,
        encoding="o200k_base",
        input_price_per_mtok=0.15,
        output_price_per_mtok=0.6,
    ),
    "gpt-4.1": ModelSpec(
        id="gpt-4.1",
        provider="openai",
        context_window=1_047_576,
        max_output_tokens=32_768,
        encoding="o200k_base",
        input_price_per_mtok=2.0,
        output_price_per_mtok=8.0,
    ),
    "o4-mini": ModelSpec(
        id="o4-mini",
        provider="openai",
        context_window=200_000,
        max_output_tokens=100_000,
        encoding="o200k_base",
        input_price_per_mtok=1.1,
        output_price_per_mtok=4.4,
    ),
    # ---- OpenAI-compatible gateways -------------------------------------
    "deepseek-chat": ModelSpec(
        id="deepseek-chat",
        provider="deepseek",
        context_window=64_000,
        max_output_tokens=8_192,
        input_price_per_mtok=0.27,
        output_price_per_mtok=1.1,
    ),
    "deepseek-reasoner": ModelSpec(
        id="deepseek-reasoner",
        provider="deepseek",
        context_window=64_000,
        max_output_tokens=8_192,
        input_price_per_mtok=0.55,
        output_price_per_mtok=2.19,
    ),
    "qwen-plus": ModelSpec(
        id="qwen-plus",
        provider="dashscope",
        context_window=131_072,
        max_output_tokens=8_192,
        input_price_per_mtok=0.4,
        output_price_per_mtok=1.2,
    ),
    "glm-4-plus": ModelSpec(
        id="glm-4-plus",
        provider="zhipu",
        context_window=128_000,
        max_output_tokens=4_096,
        input_price_per_mtok=0.7,
        output_price_per_mtok=0.7,
    ),
    "moonshot-v1-128k": ModelSpec(
        id="moonshot-v1-128k",
        provider="moonshot",
        context_window=128_000,
        max_output_tokens=4_096,
        input_price_per_mtok=0.84,
        output_price_per_mtok=0.84,
    ),
    # ---- Local / offline -------------------------------------------------
    "mock-1": ModelSpec(
        id="mock-1",
        provider="mock",
        context_window=32_000,
        max_output_tokens=4_096,
        encoding="cl100k_base",
    ),
}


class ModelCatalog:
    """Resolves model ids (with provider prefixes) against the snapshot."""

    def __init__(self, specs: dict[str, ModelSpec] | None = None) -> None:
        self._specs = dict(_CATALOG if specs is None else specs)

    def ids(self) -> list[str]:
        return sorted(self._specs)

    def __contains__(self, model_id: str) -> bool:
        try:
            self.resolve(model_id)
        except UnknownModelError:
            return False
        return True

    def register(self, spec: ModelSpec) -> None:
        self._specs[spec.id] = spec

    def resolve(self, model_id: str, *, provider_hint: str | None = None) -> ModelSpec:
        """Resolve ``model_id``, tolerating ``provider:model`` and dated suffixes.

        Resolution order: exact id, provider-prefixed id, unique longest prefix
        (e.g. ``gpt-4o-2024-11-20`` -> ``gpt-4o``).  Prefix matching is limited
        to ids that are followed by a separator so ``gpt-4`` cannot match
        ``gpt-4o``.
        """
        raw = model_id.strip()
        if not raw:
            raise UnknownModelError("model id is empty")

        provider, _, bare = raw.rpartition(":")
        if not provider:
            bare = raw

        if bare in self._specs:
            return self._specs[bare]

        candidates = [
            spec
            for key, spec in self._specs.items()
            if bare.startswith(key) and bare[len(key) :][:1] in ("-", "@", ".")
        ]
        if candidates:
            return max(candidates, key=lambda spec: len(spec.id))

        hint = provider or provider_hint
        available = ", ".join(self.ids())
        raise UnknownModelError(
            f"unknown model id {model_id!r}"
            + (f" for provider {hint!r}" if hint else "")
            + f". Declare it with [llm.models.{bare}] context_window = <tokens>, "
            f"or use one of: {available}"
        )


_DEFAULT_CATALOG = ModelCatalog()


def resolve_model(model_id: str, *, provider_hint: str | None = None) -> ModelSpec:
    """Resolve against the shared catalog."""
    return _DEFAULT_CATALOG.resolve(model_id, provider_hint=provider_hint)


def known_models() -> list[str]:
    return _DEFAULT_CATALOG.ids()


def register_model(spec: ModelSpec) -> None:
    """Register a model at runtime (used by configuration overrides)."""
    _DEFAULT_CATALOG.register(spec)


__all__ = [
    "ModelCatalog",
    "ModelSpec",
    "known_models",
    "register_model",
    "resolve_model",
]
