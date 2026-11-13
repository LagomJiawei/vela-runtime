"""Approval bridge between the permission layer and the TUI.

The permission manager awaits ``asker.ask()``; the TUI needs that await to
surface a modal without blocking the event loop.  A future plus a screen
callback does exactly that, and keeps the runtime ignorant of Textual.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static

from vela.permissions.manager import PermissionRequest

if TYPE_CHECKING:  # pragma: no cover - typing only
    from vela.tui.app import VelaApp

_BUTTON_DECISIONS = {
    "allow": "allow_once",
    "always": "always_allow",
    "deny": "deny_once",
    "never": "always_deny",
}


class ApprovalScreen(ModalScreen[str]):
    """Modal asking the operator to allow or deny one capability set."""

    BINDINGS = [("escape", "deny", "deny")]

    def __init__(self, request: PermissionRequest) -> None:
        super().__init__()
        self._request = request

    def compose(self) -> ComposeResult:
        """Render the approval dialog with the capability summary."""
        request = self._request
        capabilities = ", ".join(str(cap) for cap in request.verdict.capabilities)
        with Vertical(id="approval-dialog"):
            yield Label("Approval required", id="approval-title")
            yield Static(f"tool        {request.tool}", classes="approval-row")
            yield Static(f"arguments   {request.preview}", classes="approval-row")
            yield Static(f"capability  {capabilities}", classes="approval-row")
            yield Static(f"reason      {request.verdict.reason}", classes="approval-row")
            with Vertical(id="approval-buttons"):
                yield Button("Allow once", id="allow", variant="success")
                yield Button("Always allow", id="always")
                yield Button("Deny", id="deny", variant="error")
                yield Button("Never allow", id="never")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(_BUTTON_DECISIONS.get(event.button.id or "", "deny_once"))

    def action_deny(self) -> None:
        self.dismiss("deny_once")


class TuiAsker:
    """``PermissionAsker`` implementation backed by the app's modal."""

    def __init__(self, app: VelaApp) -> None:
        self._app = app

    async def ask(self, request: PermissionRequest) -> str:
        """Show the modal and await the operator's decision."""
        future: asyncio.Future[str] = asyncio.get_running_loop().create_future()

        def _resolved(decision: str | None) -> None:
            if not future.done():
                future.set_result(decision or "deny_once")

        try:
            self._app.push_screen(ApprovalScreen(request), _resolved)
        except Exception:  # pragma: no cover - app shutting down
            return "deny_once"
        return await future


__all__ = ["ApprovalScreen", "TuiAsker"]
