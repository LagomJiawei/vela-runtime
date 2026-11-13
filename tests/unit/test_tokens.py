"""Token counting: tiktoken backend, calibrated fallback, request accounting."""

from __future__ import annotations

import pytest

from vela.tokens import CalibratedCounter, TiktokenCounter, TokenCounterRegistry
from vela.tokens.base import TokenizerUnavailable


def _tiktoken_or_skip(encoding: str = "cl100k_base") -> TiktokenCounter:
    try:
        return TiktokenCounter(encoding)
    except TokenizerUnavailable as exc:  # pragma: no cover - offline CI
        pytest.skip(f"tiktoken encoding unavailable: {exc}")


def test_heuristic_counts_chinese_far_above_len_div_4() -> None:
    text = "这是一个用来测试中文分词准确率的句子，包含标点符号。"
    counter = CalibratedCounter()
    estimate = counter.count_text(text)
    naive = len(text) // 4
    assert estimate > naive * 3, (estimate, naive)


def test_heuristic_english_close_to_four_chars_per_token() -> None:
    text = "The quick brown fox jumps over the lazy dog and keeps running."
    counter = CalibratedCounter()
    estimate = counter.count_text(text)
    assert 0.6 <= estimate / (len(text) / 4) <= 1.6


def test_heuristic_empty_text_is_zero() -> None:
    assert CalibratedCounter().count_text("") == 0


def test_cjk_punctuation_costs_less_than_ideograph() -> None:
    counter = CalibratedCounter()
    assert counter.count_text("，，，，，，，，，，") < counter.count_text("中中中中中中中中中中")


def test_message_counting_includes_tool_blocks() -> None:
    counter = CalibratedCounter()
    plain = counter.count_messages([{"role": "user", "content": "hello"}])
    with_tool = counter.count_messages(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "let me look"},
                    {"type": "tool_use", "id": "t1", "name": "read_file",
                     "input": {"path": "a.txt"}},
                ],
            }
        ]
    )
    assert with_tool > plain


def test_tool_result_string_and_block_content_agree() -> None:
    counter = CalibratedCounter()
    as_string = counter.count_block(
        {"type": "tool_result", "tool_use_id": "t1", "content": "abcdef"}
    )
    as_blocks = counter.count_block(
        {"type": "tool_result", "tool_use_id": "t1",
         "content": [{"type": "text", "text": "abcdef"}]}
    )
    assert as_string == as_blocks


def test_truncate_respects_token_budget_for_chinese() -> None:
    counter = CalibratedCounter()
    text = "中文内容重复出现。" * 200
    truncated = counter.truncate(text, 100)
    assert counter.count_text(truncated) <= 100
    assert truncated.endswith("[truncated]")


def test_truncate_is_noop_below_budget() -> None:
    counter = CalibratedCounter()
    assert counter.truncate("short", 100) == "short"


def test_registry_is_deterministic_per_model() -> None:
    registry = TokenCounterRegistry(backend="heuristic")
    first = registry.for_model("claude-sonnet-4-5")
    second = registry.for_model("claude-haiku-4-5")
    assert first is second  # both use cl100k_base -> same cached counter
    assert registry.diagnostics.backend == "heuristic"


def test_registry_raises_for_unknown_model() -> None:
    registry = TokenCounterRegistry(backend="heuristic")
    with pytest.raises(Exception, match="unknown model id"):
        registry.for_model("mystery-model")


def test_registry_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError):
        TokenCounterRegistry(backend="magic")


def test_registry_falls_back_when_tiktoken_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vela.tokens import registry as registry_module

    def boom(*args: object, **kwargs: object) -> TiktokenCounter:
        raise TokenizerUnavailable("no network")

    monkeypatch.setattr(registry_module, "TiktokenCounter", boom)
    registry = TokenCounterRegistry(backend="auto")
    counter = registry.for_model("gpt-4o")
    assert isinstance(counter, CalibratedCounter)
    assert registry.diagnostics.degraded is True


def test_registry_tiktoken_backend_propagates_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vela.tokens import registry as registry_module

    def boom(*args: object, **kwargs: object) -> TiktokenCounter:
        raise TokenizerUnavailable("no network")

    monkeypatch.setattr(registry_module, "TiktokenCounter", boom)
    registry = TokenCounterRegistry(backend="tiktoken")
    with pytest.raises(TokenizerUnavailable):
        registry.for_model("gpt-4o")


def test_chinese_error_versus_naive_estimate() -> None:
    text = "上下文压缩需要准确的 token 计数，否则会在错误的时机触发摘要，导致信息丢失。"
    counter = _tiktoken_or_skip()
    exact = counter.count_text(text)
    naive = len(text) // 4
    assert exact > naive * 2.5
