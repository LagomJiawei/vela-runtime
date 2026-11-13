"""Usage accounting: pricing formula and unknown-price behaviour."""

from __future__ import annotations

import pytest

from vela.llm.types import Usage


def test_cost_uses_per_million_prices() -> None:
    usage = Usage(input_tokens=200_000, output_tokens=40_000)
    # 0.2 Mtok * 3.0 + 0.04 Mtok * 15.0 = 0.6 + 0.6
    assert usage.cost_usd(3.0, 15.0) == pytest.approx(1.2)


def test_cost_is_unknown_when_any_price_is_missing() -> None:
    usage = Usage(input_tokens=1_000, output_tokens=1_000)
    assert usage.cost_usd(None, 15.0) is None
    assert usage.cost_usd(3.0, None) is None
    assert usage.cost_usd(None, None) is None


def test_cost_of_an_empty_usage_is_zero_when_priced() -> None:
    assert Usage().cost_usd(3.0, 15.0) == 0.0


def test_context_pct_never_divides_by_zero() -> None:
    assert Usage(input_tokens=10, context_window=0).context_pct == 0.0
    assert Usage(input_tokens=50, context_window=200).context_pct == 0.25
