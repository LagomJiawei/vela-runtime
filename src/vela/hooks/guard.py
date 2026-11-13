"""Command guard hook.

Defence in depth: even when permissions are configured permissively
(``mode=allow``, or a cached grant), these commands are refused by a hook.  The
guard is intentionally narrow — it blocks unambiguous catastrophes, not
"anything the user might regret".
"""

from __future__ import annotations

from vela.hooks.types import BaseHook, HookContext, HookEvent, HookOutcome
from vela.permissions.policy import scan_dangerous


class CommandGuardHook(BaseHook):
    """Blocks catastrophic shell commands regardless of permission mode."""
    name = "command_guard"
    events = frozenset({HookEvent.PRE_TOOL_USE})
    priority = 20

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled

    async def __call__(self, context: HookContext) -> HookOutcome | None:
        if context.tool != "shell":
            return None
        command = context.params.get("command")
        if not isinstance(command, str) or not command.strip():
            return None
        reasons = scan_dangerous(command)
        if reasons:
            return HookOutcome.block(
                "command blocked by guard hook: " + "; ".join(reasons[:3])
            )
        return None


class WorkspaceWriteGuardHook(BaseHook):
    """Block writes outside the workspace at the hook layer as well as policy.

    Useful for embeddings where the permission layer is bypassed by a custom
    tool; the hook sees every ``write_file``/``edit_file`` call.
    """

    name = "workspace_write_guard"
    events = frozenset({HookEvent.PRE_TOOL_USE})
    priority = 30

    def __init__(self, workspace: object, *, enabled: bool = False) -> None:
        from pathlib import Path

        self._workspace = Path(str(workspace))
        self.enabled = enabled

    async def __call__(self, context: HookContext) -> HookOutcome | None:
        from vela.util.paths import is_within, normalize_path

        if context.tool not in ("write_file", "edit_file"):
            return None
        raw = context.params.get("path")
        if not isinstance(raw, str):
            return None
        target = normalize_path(raw, base=self._workspace)
        if not is_within(self._workspace, target):
            return HookOutcome.block(f"refusing to write outside the workspace: {target}")
        return None


__all__ = ["CommandGuardHook", "WorkspaceWriteGuardHook"]
