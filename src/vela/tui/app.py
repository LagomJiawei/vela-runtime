"""Textual terminal UI.

The app is a thin shell over ``AgentRunner``: it forwards a submitted line to the
runner, streams tokens into a live pane, and routes approval requests to a modal.
All runtime behaviour — scheduling, tools, permissions, sessions — is the same
code the CLI uses, so there is nothing to keep in sync.

Textual is an optional dependency: importing this module without it raises a
message that names the extra to install.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from textual.app import App, ComposeResult
from textual.widgets import Footer, Header, Input, RichLog, Static

from vela.agent.runner import AgentRunner, RunResult
from vela.errors import VelaError
from vela.permissions.manager import PermissionAsker
from vela.tui.asker import TuiAsker

_STREAM_TAIL = 4000
_FLUSH_INTERVAL = 0.05

RunnerFactory = Callable[[PermissionAsker], AgentRunner]


class VelaApp(App[None]):
    """Terminal shell over AgentRunner: submit, stream, approve, report."""
    CSS = """
    Screen { layout: vertical; }
    #transcript { height: 1fr; padding: 0 1; }
    #stream { height: auto; max-height: 12; padding: 0 1; color: $text-muted; }
    #status { height: 1; padding: 0 1; background: $boost; color: $text; }
    #prompt { dock: bottom; }
    """

    BINDINGS = [
        ("ctrl+c", "quit", "quit"),
        ("ctrl+l", "clear", "clear"),
    ]

    def __init__(
        self,
        runner_factory: RunnerFactory,
        *,
        session_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        title: str = "vela",
    ) -> None:
        super().__init__()
        self.title = title
        self._factory = runner_factory
        self._asker: TuiAsker = TuiAsker(self)
        self._runner: AgentRunner | None = None
        self._session_id = session_id
        self._provider = provider
        self._model = model
        self._buffer: list[str] = []
        self._streaming = False
        self._busy = False
        self._idle = asyncio.Event()
        self._idle.set()
        #: Plain-text transcript, also used by tests and "/history".
        self.transcript: list[str] = []
        self.last_result: RunResult | None = None

    # -- composition -------------------------------------------------------

    def compose(self) -> ComposeResult:
        """Lay out transcript, live stream, status and prompt."""
        yield Header(show_clock=True)
        yield RichLog(id="transcript", markup=False, wrap=True, highlight=False)
        yield Static("", id="stream")
        yield Static("ready — type a task, ctrl+c to quit", id="status")
        yield Input(placeholder="ask vela…", id="prompt")
        yield Footer()

    async def on_mount(self) -> None:
        self._runner = self._factory(self._asker)
        self._set_interval()

    def _set_interval(self) -> None:
        self.set_interval(_FLUSH_INTERVAL, self._flush_stream)
        self.query_one("#prompt", Input).focus()

    # -- interaction -------------------------------------------------------

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        """Route one submitted line to the runner."""
        text = event.value.strip()
        self.query_one("#prompt", Input).value = ""
        if not text:
            return
        if self._busy:
            self._append("system  still working on the previous task")
            return
        if text in ("/quit", "/exit"):
            self.exit()
            return
        if text == "/clear":
            self.action_clear()
            return
        if text == "/history":
            self._append("system  " + (" | ".join(self.transcript[-6:]) or "empty"))
            return
        await self.submit(text)

    def action_clear(self) -> None:
        self.transcript.clear()
        self.query_one(RichLog).clear()

    async def submit(self, text: str) -> RunResult | None:
        """Run one turn.  Exposed separately so tests need no keystrokes."""
        if self._runner is None:  # pragma: no cover - before mount
            return None
        self._busy = True
        self._idle.clear()
        self._streaming = True
        self._buffer.clear()
        self._append(f"you  {text}")
        self._status("working…")
        try:
            result = await self._runner.run(
                text,
                session_id=self._session_id,
                provider=self._provider,
                model=self._model,
                on_token=self._on_token,
            )
        except VelaError as exc:
            self._append(f"error  {exc}")
            self._status(f"error: {exc}")
            return None
        finally:
            self._busy = False
            self._streaming = False
            self._flush_stream()
            self._idle.set()

        self._session_id = result.session_id
        answer = result.result or "(no final message)"
        self._append(f"assistant  {answer}")
        self.query_one("#stream", Static).update("")
        summary = (
            f"{result.status} · {result.steps} step(s) · "
            f"in {result.input_tokens} / out {result.output_tokens}"
        )
        cost = result.metadata.get("cost_usd")
        if isinstance(cost, (int, float)):
            summary += f" · ${cost:.4f}"
        if result.reason:
            summary += f" · {result.reason}"
        self._status(summary)
        self.last_result = result
        return result

    # -- streaming ---------------------------------------------------------

    def _on_token(self, text: str) -> None:
        self._buffer.append(text)

    def _flush_stream(self) -> None:
        if not self._streaming:
            return
        self.query_one("#stream", Static).update("".join(self._buffer)[-_STREAM_TAIL:])

    # -- helpers -----------------------------------------------------------

    def _append(self, line: str) -> None:
        self.transcript.append(line)
        self.query_one(RichLog).write(line)

    def _status(self, text: str) -> None:
        self.query_one("#status", Static).update(text)

    async def wait_idle(self, timeout_s: float = 15.0) -> None:
        """Test helper: wait until no run is in flight."""
        await asyncio.wait_for(self._idle.wait(), timeout=timeout_s)


def build_app(
    runner_factory: RunnerFactory,
    *,
    session_id: str | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> VelaApp:
    return VelaApp(
        runner_factory,
        session_id=session_id,
        provider=provider,
        model=model,
    )


__all__ = ["RunnerFactory", "VelaApp", "build_app"]
