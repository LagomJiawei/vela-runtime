"""``shell`` — run a non-interactive shell command.

Security note: this tool does **not** decide whether a command is safe.  It
declares itself opaque so the scheduler never overlaps it with anything, and the
permission layer inspects the command before it is called at all.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from vela.tools.access import ToolAccess
from vela.tools.base import BaseTool, ToolContext, ToolResult

_MAX_OUTPUT_BYTES = 64 * 1024


class ShellParams(BaseModel):
    """Arguments for ``shell``."""
    model_config = ConfigDict(extra="ignore")
    command: str
    timeout_s: int = Field(default=60, ge=1, le=600)


class ShellTool(BaseTool):
    """Runs one command in the workspace; declared opaque by design."""
    name: ClassVar[str] = "shell"
    description: ClassVar[str] = (
        "Execute a non-interactive shell command in the workspace and return combined "
        "stdout/stderr. Output is truncated at 64 KB; a non-zero exit code is reported "
        "as an error together with the output."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute."},
            "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 60)."},
        },
        "required": ["command"],
    }
    params_model = ShellParams
    capabilities = frozenset({"proc.exec"})

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        # A shell command can touch anything; refusing to guess keeps the
        # scheduler honest.  Command-level narrowing is the policy layer's job.
        return ToolAccess.serialize("shell")

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Run the command with a timeout, capturing both streams."""
        command = str(params["command"]).strip()
        if not command:
            return ToolResult.error("command is empty", "invalid_argument")
        timeout_s = int(params.get("timeout_s", 60))
        environment = dict(os.environ)
        if ctx.env:
            environment.update(dict(ctx.env))

        try:
            process = await asyncio.create_subprocess_shell(
                command,
                cwd=str(ctx.workspace),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=environment,
            )
        except OSError as exc:
            return ToolResult.error(f"cannot start command: {exc}", "runtime_error")

        try:
            output_bytes, _ = await asyncio.wait_for(process.communicate(), timeout=timeout_s)
        except TimeoutError:
            await _terminate(process)
            return ToolResult.error(f"command timed out after {timeout_s}s", "timeout")
        except asyncio.CancelledError:
            await _terminate(process)
            raise

        truncated = len(output_bytes) > _MAX_OUTPUT_BYTES
        text = output_bytes[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        if truncated:
            text += "\n[output truncated at 64 KB]"

        exit_code = process.returncode or 0
        if exit_code != 0:
            return ToolResult(
                content=f"[exit {exit_code}]\n{text or '[no output]'}",
                is_error=True,
                error_type="nonzero_exit",
                data={"exit_code": exit_code},
            )
        return ToolResult.ok(text or "[no output]", exit_code=0)


async def _terminate(process: asyncio.subprocess.Process) -> None:
    """Kill the process and, on Windows, its child tree."""
    if process.returncode is not None:
        return
    if sys.platform == "win32":
        with contextlib.suppress(OSError):
            killer = await asyncio.create_subprocess_exec(
                "taskkill", "/F", "/T", "/PID", str(process.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
    with contextlib.suppress(ProcessLookupError):
        process.kill()
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(process.wait(), timeout=5)


__all__ = ["ShellTool"]
