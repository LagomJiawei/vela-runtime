"""vela — a dependency-aware, hookable agent runtime.

The public surface is intentionally small.  Most applications only need
:class:`vela.agent.runner.AgentRunner`, :func:`vela.config.loader.load_config`
and :func:`vela.session.manager.SessionManager` (or the ``vela`` CLI).

Design invariants worth knowing before reading the source:

* Every side effect happens inside :mod:`vela.agent.executor`, so hooks,
  permissions and tracing observe exactly one code path.
* Tool calls returned in a single assistant turn are executed by
  :mod:`vela.agent.scheduler`, which derives a dependency graph from each
  tool's declared read/write set.
* Nothing in the runtime assumes a specific LLM vendor: providers are
  resolved through :mod:`vela.llm.registry`, and token accounting goes
  through :mod:`vela.tokens`.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
