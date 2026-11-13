"""Tool contract.

A tool declares three things: its schema (what the model sees), its parameter
model (what gets validated), and its access set (what the scheduler may assume).
Validation happens once, in the executor, so individual tools can trust their
arguments.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel

from vela.tools.access import ToolAccess
from vela.util.paths import normalize_path


@dataclass(slots=True)
class ToolResult:
    """What a tool returns: model-facing text plus structured data."""
    content: str
    is_error: bool = False
    error_type: str | None = None
    #: Structured payload for callers that need more than the model-facing text.
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def ok(cls, content: str, **data: Any) -> ToolResult:
        return cls(content=content, data=data)

    @classmethod
    def error(cls, content: str, error_type: str = "runtime_error") -> ToolResult:
        return cls(content=content, is_error=True, error_type=error_type)


@dataclass(slots=True)
class ToolContext:
    """Per-call execution context."""

    workspace: Path
    session_id: str = ""
    run_id: str = ""
    env: Mapping[str, str] = field(default_factory=dict)
    cancel: asyncio.Event | None = None

    def resolve(self, raw: str) -> Path:
        """Resolve a model-supplied path against the workspace root."""
        return normalize_path(raw, base=self.workspace, env=self.env)


class BaseTool(ABC):
    """Base class for tools the runtime can execute."""

    name: ClassVar[str]
    description: ClassVar[str]
    input_schema: ClassVar[dict[str, Any]]
    params_model: ClassVar[type[BaseModel] | None] = None
    #: Capability identifiers checked by the permission layer (``fs.read`` …).
    capabilities: ClassVar[frozenset[str]] = frozenset()

    def schema(self) -> dict[str, Any]:
        """Model-facing tool schema (Anthropic shape; converted per provider)."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def validate(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and normalise parameters; raises ``pydantic.ValidationError``."""
        if self.params_model is None:
            return dict(params)
        model = self.params_model.model_validate(dict(params))
        return model.model_dump(exclude_none=True)

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        """Resources this call touches.  Default: nothing known -> opaque."""
        return ToolAccess.serialize(self.name)

    @abstractmethod
    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Execute the call.  Implementations return errors instead of raising."""


__all__ = ["BaseTool", "ToolContext", "ToolResult"]
