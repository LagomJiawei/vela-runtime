"""Hook pipeline and the builtin hooks."""

from __future__ import annotations

from pathlib import Path

from vela.config.models import HooksConfig
from vela.events.bus import EventBus
from vela.hooks.audit import AuditHook, verify_audit_log
from vela.hooks.guard import CommandGuardHook, WorkspaceWriteGuardHook
from vela.hooks.manager import HookManager
from vela.hooks.types import BaseHook, Hook, HookContext, HookEvent, HookOutcome


def build_default_hooks(config: HooksConfig, workspace: Path) -> list[Hook]:
    """Hooks every run gets: audit first (so it observes attempts), then guards."""
    hooks: list[Hook] = []
    if config.audit_enabled:
        hooks.append(AuditHook(config.audit_path))
    if config.guard_enabled:
        hooks.append(CommandGuardHook())
        hooks.append(WorkspaceWriteGuardHook(workspace, enabled=False))
    return hooks


def build_manager(
    config: HooksConfig, workspace: Path, *, bus: EventBus | None = None
) -> HookManager:
    manager = HookManager(
        build_default_hooks(config, workspace),
        bus=bus,
        timeout_s=config.timeout_s,
        fail_closed=config.fail_closed,
    )
    return manager


__all__ = [
    "AuditHook",
    "BaseHook",
    "CommandGuardHook",
    "Hook",
    "HookContext",
    "HookEvent",
    "HookManager",
    "HookOutcome",
    "WorkspaceWriteGuardHook",
    "build_default_hooks",
    "build_manager",
    "verify_audit_log",
]
