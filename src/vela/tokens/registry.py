"""Tokenizer registry.

One place decides *which* tokenizer backs a model, so that a reported token
count can always be traced back to a concrete implementation.  The registry
never invents a model's context window — that comes from
:mod:`vela.models`, and an unknown model raises.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

from vela.config.models import TokensConfig
from vela.models import ModelCatalog, ModelSpec, resolve_model
from vela.tokens.base import BaseTokenCounter, TokenizerUnavailable
from vela.tokens.heuristic import CalibratedCounter
from vela.tokens.tiktoken_backend import TiktokenCounter, configure_cache

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TokenizerDiagnostics:
    """What the registry actually did — surfaced by ``vela doctor``."""

    backend: str
    encoding: str
    degraded: bool = False
    reasons: list[str] = field(default_factory=list)


class TokenCounterRegistry:
    """Resolves and caches counters keyed by encoding."""

    def __init__(
        self,
        *,
        backend: str = "auto",
        encoding: str | None = None,
        cache_dir: Path | None = None,
        cjk_tokens_per_char: float = 1.05,
        ascii_chars_per_token: float = 4.6,
        catalog: ModelCatalog | None = None,
    ) -> None:
        if backend not in ("auto", "tiktoken", "heuristic"):
            raise ValueError(f"unknown tokenizer backend: {backend}")
        self._backend = backend
        self._encoding_override = encoding
        self._cache_dir = cache_dir
        self._cjk = cjk_tokens_per_char
        self._ascii = ascii_chars_per_token
        self._catalog = catalog
        self._counters: dict[str, BaseTokenCounter] = {}
        self._lock = threading.Lock()
        self._diagnostics = TokenizerDiagnostics(backend=backend, encoding=encoding or "auto")
        if backend != "heuristic":
            configure_cache(cache_dir)

    # -- construction ------------------------------------------------------

    @classmethod
    def from_config(
        cls, config: TokensConfig, *, catalog: ModelCatalog | None = None
    ) -> TokenCounterRegistry:
        return cls(
            backend=config.backend,
            encoding=config.encoding,
            cache_dir=config.cache_dir,
            cjk_tokens_per_char=config.fallback_cjk_tokens_per_char,
            ascii_chars_per_token=config.fallback_ascii_chars_per_token,
            catalog=catalog,
        )

    @property
    def diagnostics(self) -> TokenizerDiagnostics:
        return self._diagnostics

    def _spec(self, model_id: str, provider_hint: str | None) -> ModelSpec:
        if self._catalog is None:
            return resolve_model(model_id, provider_hint=provider_hint)
        return self._catalog.resolve(model_id, provider_hint=provider_hint)

    def for_model(
        self, model_id: str, *, provider_hint: str | None = None
    ) -> BaseTokenCounter:
        """Return the counter for ``model_id``, loading it at most once."""
        return self.for_spec(self._spec(model_id, provider_hint))

    def for_spec(self, spec: ModelSpec) -> BaseTokenCounter:
        """Return the counter for an already-resolved model spec.

        Used by the provider registry, which may synthesise a spec from a
        configuration override for a model the catalog does not know.
        """
        encoding = self._encoding_override or spec.encoding
        with self._lock:
            cached = self._counters.get(encoding)
            if cached is not None:
                return cached

        counter = self._build(encoding, spec)
        with self._lock:
            self._counters[encoding] = counter
            self._diagnostics.encoding = encoding
            if isinstance(counter, CalibratedCounter) and self._backend != "heuristic":
                self._diagnostics.degraded = True
            else:
                self._diagnostics.backend = (
                    "tiktoken" if isinstance(counter, TiktokenCounter) else "heuristic"
                )
        return counter

    def _build(self, encoding: str, spec: ModelSpec) -> BaseTokenCounter:
        if self._backend == "heuristic":
            return self._heuristic()

        try:
            return TiktokenCounter(encoding, model=spec.id)
        except TokenizerUnavailable as exc:
            if self._backend == "tiktoken":
                raise
            message = f"tiktoken unavailable for {encoding!r} ({exc}); using calibrated fallback"
            if message not in self._diagnostics.reasons:
                logger.warning(message)
                self._diagnostics.reasons.append(message)
            self._diagnostics.degraded = True
            return self._heuristic()

    def _heuristic(self) -> CalibratedCounter:
        return CalibratedCounter(
            cjk_tokens_per_char=self._cjk, ascii_chars_per_token=self._ascii
        )

    def count_all(self, model_id: str, text: str) -> dict[str, int]:
        """Compare backends for a single string — used by ``vela tokens``."""
        spec = self._spec(model_id, None)
        encoding = self._encoding_override or spec.encoding
        heuristic = self._heuristic().count_text(text)
        try:
            exact = TiktokenCounter(encoding, model=spec.id).count_text(text)
        except TokenizerUnavailable:
            exact = -1
        return {"heuristic": heuristic, "tiktoken": exact, "chars": len(text)}


__all__ = ["TokenCounterRegistry", "TokenizerDiagnostics"]
