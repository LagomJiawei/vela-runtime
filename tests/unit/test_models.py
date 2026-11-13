"""Model catalog: window resolution, overrides and unknown-model errors."""

from __future__ import annotations

import pytest

from vela.errors import UnknownModelError
from vela.models import ModelCatalog, ModelSpec, known_models, resolve_model


def test_known_model_has_real_window() -> None:
    spec = resolve_model("gpt-4.1")
    assert spec.context_window == 1_047_576
    assert spec.encoding == "o200k_base"


def test_chinese_provider_models_are_present() -> None:
    for model_id in ("deepseek-chat", "qwen-plus", "glm-4-plus"):
        assert model_id in known_models()
        assert resolve_model(model_id).context_window > 0


def test_provider_prefixed_id_resolves() -> None:
    spec = resolve_model("anthropic:claude-sonnet-4-5")
    assert spec.provider == "anthropic"


def test_dated_suffix_matches_longest_prefix() -> None:
    spec = resolve_model("gpt-4o-2024-11-20")
    assert spec.id == "gpt-4o"
    spec = resolve_model("claude-sonnet-4-5-20250929")
    assert spec.id == "claude-sonnet-4-5"


def test_prefix_requires_separator() -> None:
    with pytest.raises(UnknownModelError):
        resolve_model("gpt-4onward")


def test_unknown_model_raises_with_actionable_message() -> None:
    with pytest.raises(UnknownModelError) as exc_info:
        resolve_model("totally-unknown-model")
    message = str(exc_info.value)
    assert "llm.models" in message
    assert "context_window" in message


def test_unknown_model_never_falls_back_to_200k() -> None:
    """An unknown model must raise, not be assigned a default window."""
    with pytest.raises(UnknownModelError):
        resolve_model("some-model-that-does-not-exist")


def test_catalog_register_and_contains() -> None:
    catalog = ModelCatalog({"tiny": ModelSpec(id="tiny", provider="mock", context_window=1024,
                                              max_output_tokens=128)})
    assert "tiny" in catalog
    assert "gpt-4o" not in catalog
    catalog.register(ModelSpec(id="tiny-2", provider="mock", context_window=2048,
                               max_output_tokens=256))
    assert catalog.resolve("tiny-2").context_window == 2048


def test_empty_model_id_rejected() -> None:
    with pytest.raises(UnknownModelError):
        resolve_model("   ")
