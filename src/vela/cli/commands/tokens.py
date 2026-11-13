"""``vela tokens`` — compare tokenizer backends on real text.

This command exists because the difference is the point: ``len(text) // 4``
under-counts Chinese by ~4x, which makes context compaction fire at the wrong
moment.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vela.cli import render
from vela.config.loader import load_config
from vela.errors import VelaError
from vela.tokens import TiktokenCounter, TokenCounterRegistry
from vela.tokens.base import TokenizerUnavailable


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``vela tokens`` and its options."""
    parser = subparsers.add_parser("tokens", help="count tokens for a text or file")
    parser.add_argument("--text", help="text to count")
    parser.add_argument("--file", help="file to read")
    parser.add_argument("--model", help="model whose tokenizer to use")
    parser.add_argument("--config", help="explicit config TOML path")
    parser.add_argument("--json", action="store_true")
    parser.set_defaults(handler=handle)


def handle(args: argparse.Namespace) -> int:
    """Print token counts from every backend for the given text."""
    text = _read_text(args)
    if not text:
        render.print_error("nothing to count: pass --text, --file, or stdin")
        return 2

    config = load_config(explicit=args.config)
    model = args.model or config.llm.default_model
    registry = TokenCounterRegistry.from_config(config.tokens)
    try:
        exact_counter = registry.for_model(model)
    except VelaError as exc:
        render.print_error(str(exc))
        return 1

    heuristic = TokenCounterRegistry(backend="heuristic").for_model(model)
    naive = max(1, len(text) // 4) if text else 0
    heuristic_count = heuristic.count_text(text)
    try:
        exact = TiktokenCounter(
            getattr(exact_counter, "encoding_name", None) or "cl100k_base"
        ).count_text(text)
        exact_error = abs(exact - heuristic_count) / exact if exact else 0.0
        naive_error = abs(naive - exact) / exact if exact else 0.0
        backend = getattr(exact_counter, "name", "unknown")
    except TokenizerUnavailable:
        exact = -1
        exact_error = 0.0
        naive_error = 0.0
        backend = "unavailable (offline)"

    payload = {
        "model": model,
        "characters": len(text),
        "exact_tokens": exact,
        "heuristic_tokens": heuristic_count,
        "naive_len_div_4": naive,
        "heuristic_error": round(exact_error, 4),
        "naive_error": round(naive_error, 4),
        "backend": backend,
    }
    if args.json:
        render.print_json(payload)
        return 0

    print(render.format_kv([
        ("model", model),
        ("characters", len(text)),
        ("tiktoken", exact if exact >= 0 else "unavailable"),
        ("calibrated heuristic", heuristic_count),
        ("len(text) // 4", naive),
    ]))
    if exact > 0:
        print()
        print(f"  heuristic error  {exact_error:6.1%}")
        print(
            render.style(f"  len//4 error     {naive_error:6.1%}", "yellow")
            + render.style("  ← naive baseline", "dim")
        )
    return 0


def _read_text(args: argparse.Namespace) -> str:
    """Read the comparison text from --text, --file or stdin."""
    if args.text:
        return str(args.text)
    if args.file:
        path = Path(args.file).expanduser()
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            render.print_error(f"cannot read {path}: {exc}")
            return ""
    if not sys.stdin.isatty():
        return str(sys.stdin.read())
    return ""
