"""Exception hierarchy shared by the runtime.

The rule: user-facing entry points (CLI, server adapters) catch :class:`VelaError`
only.  Anything else is a bug and should surface with a traceback.
"""

from __future__ import annotations


class VelaError(Exception):
    """Base class for all errors intentionally raised by the runtime."""


class ConfigError(VelaError):
    """Configuration is invalid.  Carries the offending key when known."""

    def __init__(self, message: str, *, key: str | None = None) -> None:
        super().__init__(message)
        self.key = key


class UnknownModelError(VelaError):
    """A model id could not be resolved and no metadata was declared for it.

    An unknown model is a configuration error, not a guessing opportunity:
    silently assuming a window is how compaction ends up firing at the wrong
    moment.
    """


class UnknownProviderError(VelaError):
    """No provider factory is registered under the requested name."""


class ToolNotFoundError(VelaError):
    """The model asked for a tool that is not registered for this run."""


class ToolExecutionError(VelaError):
    """A tool failed in a way the caller must decide about."""


class PermissionDeniedError(VelaError):
    """A capability check rejected the operation."""


class SessionNotFoundError(VelaError):
    """The requested session id does not exist in the index or on disk."""


class SessionBusyError(VelaError):
    """The session already has an in-flight turn."""


class HookError(VelaError):
    """A hook raised or violated its contract."""
