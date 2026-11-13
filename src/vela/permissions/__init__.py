"""Permissions: shell parsing, path scoping, capabilities and approval."""

from __future__ import annotations

from vela.permissions.capabilities import (
    Capability,
    CapabilityKind,
    CapabilitySet,
    Decision,
    Verdict,
)
from vela.permissions.manager import (
    GrantStore,
    PermissionAsker,
    PermissionManager,
    PermissionRequest,
)
from vela.permissions.paths import WorkspaceScope
from vela.permissions.policy import PermissionPolicy
from vela.permissions.shell_parser import CommandFacts, Redirect, ShellAnalysis, parse_command

__all__ = [
    "Capability",
    "CapabilityKind",
    "CapabilitySet",
    "CommandFacts",
    "Decision",
    "GrantStore",
    "PermissionAsker",
    "PermissionManager",
    "PermissionPolicy",
    "PermissionRequest",
    "Redirect",
    "ShellAnalysis",
    "Verdict",
    "WorkspaceScope",
    "parse_command",
]
