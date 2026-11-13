"""CLI subcommands.

Each module exposes ``register(subparsers)``; the handler is stored on the parsed
namespace so ``main`` stays a dispatcher with no command knowledge.
"""

from __future__ import annotations

__all__ = ["chat", "doctor", "resume", "run", "sessions", "tokens", "trace"]
