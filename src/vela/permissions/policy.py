"""Permission policy.

Evaluation order (first match wins):

1. **Hard deny** — destructive operations on OS locations, credential reads,
   fork bombs, download-pipe-to-shell.  Not approvable in this runtime.
2. **Capability deny list** — deployment-specific exclusions.
3. **Dynamic command** — ``eval``, substitution, an unknown interpreter, or a
   program whose effect cannot be derived.  Always ``ASK``: the runtime refuses
   to claim it understands a command it does not.
4. **Capability allow list** — paths inside the workspace, allow-listed
   binaries, allow-listed hosts.  ``ALLOW``.
5. **Default** — ``ASK`` in interactive mode, ``DENY`` in deny mode.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from vela.config.models import PermissionsConfig
from vela.permissions.capabilities import (
    Capability,
    CapabilityKind,
    CapabilitySet,
    Decision,
    Verdict,
)
from vela.permissions.paths import WorkspaceScope
from vela.permissions.shell_parser import CommandFacts, ShellAnalysis, parse_command
from vela.util.paths import normalize_path

#: Programs whose arguments are paths they only read.
_READ_PROGRAMS = frozenset(
    {
        "cat", "head", "tail", "less", "more", "grep", "egrep", "fgrep", "rg", "ag",
        "awk", "wc", "sort", "uniq", "diff", "file", "stat", "ls", "dir", "xxd", "od",
        "cut", "tr", "strings", "du", "tree", "jq", "md5sum", "sha1sum", "sha256sum",
        "type", "which", "readlink", "realpath", "basename", "dirname",
    }
)

#: Programs whose arguments are paths they modify.
_WRITE_PROGRAMS = frozenset(
    {"rm", "rmdir", "del", "erase", "mkdir", "touch", "tee", "truncate", "chmod", "chown",
     "chgrp", "install", "rsync", "mv", "cp", "ln", "dd"}
)

#: Programs that can do anything with their arguments.
_OPAQUE_PROGRAMS = frozenset(
    {"python", "python3", "python.exe", "node", "perl", "ruby", "php", "java", "git",
     "npm", "npx", "yarn", "pnpm", "make", "docker", "kubectl", "terraform", "curl", "wget",
     "scp", "ssh", "tar", "unzip", "zip", "7z"}
)

_DANGEROUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fork-bomb", re.compile(r":\s*\(\s*\)\s*\{[^}]*\}\s*;\s*:")),
    (
        "download-pipe-to-shell",
        re.compile(
            r"(?i)\b(curl|wget|fetch)\b[^|]*\|\s*(?:sudo\s+)?"
            r"(?:sh|bash|zsh|dash|ksh|python[0-9.]*|perl|ruby|node)\b"
        ),
    ),
    (
        "base64-pipe-to-shell",
        re.compile(r"(?i)\bbase64\s+(?:-d|--decode|-D)\b[^|]*\|\s*(?:sh|bash|zsh|python)\b"),
    ),
    ("eval-download", re.compile(r"(?i)\beval\b[^\n]*\$\s*\(\s*(?:curl|wget)\b")),
    (
        "sh-command-substitution-download",
        re.compile(r"(?i)\b(?:sh|bash|zsh)\b[^\n]*\$\(\s*(?:curl|wget)\b"),
    ),
    (
        "python-root-destruction",
        re.compile(r"(?i)\b(?:shutil\.rmtree|os\.removedirs)\s*\(\s*['\"]/(?:['\"])"),
    ),
)

_SYSTEM_WRITE_HINT = "system-file-write"

#: Windows-style switches (/s, /q, /c) — but a POSIX absolute path also starts
#: with "/", so the pattern is deliberately narrow.
_WINDOWS_SWITCH = re.compile(r"^/[A-Za-z]{1,3}$")

_CWD_PROGRAMS = frozenset({"cd", "chdir", "pushd"})

_ROOT_TARGETS = frozenset({"/", "/*", "~", "~/", "$HOME", "${HOME}", "*", ".", ".."})
_DRIVE_ROOT = re.compile(r"^[A-Za-z]:[\\/]?\*?$")


def scan_dangerous(command: str) -> list[str]:
    """Filesystem-independent danger scan.

    Used both by policy evaluation and by the ``CommandGuardHook``, so a
    deployment running with ``mode=allow`` still cannot execute these commands.
    """
    reasons: list[str] = []
    for rule_id, pattern in _DANGEROUS_PATTERNS:
        if pattern.search(command):
            reasons.append(f"blocked by rule {rule_id}")

    analysis = parse_command(command)
    for facts in analysis.commands:
        program = facts.basename
        if not program:
            continue
        if program.startswith("mkfs"):
            reasons.append(f"filesystem format ({program})")
        elif program in ("shutdown", "reboot", "halt", "poweroff", "format", "diskpart"):
            reasons.append(f"host destructive tool ({program})")
        elif program in ("rm", "rmdir", "del", "erase", "rd", "remove-item"):
            for arg in facts.argv[1:]:
                if arg.startswith("-") or _WINDOWS_SWITCH.match(arg):
                    continue
                if arg in _ROOT_TARGETS or _DRIVE_ROOT.match(arg):
                    reasons.append(f"recursive delete of a root path ({arg})")
    return reasons


@dataclass(slots=True)
class Derivation:
    """Capabilities and findings derived from one tool call."""

    capabilities: list[Capability] = field(default_factory=list)
    deny_reasons: list[str] = field(default_factory=list)
    dynamic: bool = False
    notes: list[str] = field(default_factory=list)


class PermissionPolicy:
    """Static, side-effect-free policy evaluation."""

    def __init__(self, config: PermissionsConfig, workspace: Path) -> None:
        self._config = config
        self.scope = WorkspaceScope.build(config, workspace)
        self._mode = config.mode
        self.capabilities = self._build_capability_set()

    def _build_capability_set(self) -> CapabilitySet:
        """Expand configured roots and binaries into the allow set."""
        allow: list[str] = []
        for root in self.scope.read_roots:
            allow.append(f"{CapabilityKind.FS_READ}:{_as_pattern(root)}")
        for root in self.scope.write_roots:
            allow.append(f"{CapabilityKind.FS_WRITE}:{_as_pattern(root)}")
        for binary in self._config.allowed_binaries:
            allow.append(f"{CapabilityKind.PROC_EXEC}:{binary}")
        for host in self._config.network_hosts:
            allow.append(f"{CapabilityKind.NET_HTTP}:{host}")
        allow.append("session.notes:*")
        return CapabilitySet(allow=tuple(allow), deny=())

    # -- public API --------------------------------------------------------

    def evaluate(
        self, tool_name: str, params: dict[str, object], workspace: Path | None = None
    ) -> Verdict:
        """Map a tool call to capabilities and decide allow, ask or deny."""
        base = workspace or self.scope.workspace
        derivation = self._derive(tool_name, params, base)

        if derivation.deny_reasons:
            return Verdict(
                Decision.DENY,
                derivation.deny_reasons[0],
                tuple(derivation.capabilities),
                rule="hard-deny",
            )

        if self._mode == "allow":
            return Verdict(
                Decision.ALLOW, "policy mode is 'allow'", tuple(derivation.capabilities), "mode"
            )

        # A payload we cannot inspect (eval, an unknown binary) must never be
        # guessed at: ask a human, or deny when there is no human to ask.
        if derivation.dynamic:
            if self._mode == "deny":
                return Verdict(
                    Decision.DENY,
                    "command cannot be analysed statically and approvals are disabled",
                    tuple(derivation.capabilities),
                    rule="dynamic-deny",
                )
            return Verdict(
                Decision.ASK,
                "command cannot be analysed statically (dynamic evaluation or unknown program)",
                tuple(derivation.capabilities),
                rule="dynamic",
            )

        # Hard denials (system directories, credential stores, destructive
        # programs) are checked before allow-lists and are not overridable.
        for capability in derivation.capabilities:
            if self.capabilities.denied(capability):
                return Verdict(
                    Decision.DENY,
                    f"{capability} {self.capabilities.explain(capability)}",
                    tuple(derivation.capabilities),
                    rule="capability-deny",
                )

        unmet = [cap for cap in derivation.capabilities if not self.capabilities.permits(cap)]
        if not unmet:
            return Verdict(
                Decision.ALLOW,
                "all required capabilities are allow-listed",
                tuple(derivation.capabilities),
                rule="capability-allow",
            )

        if self._mode == "deny":
            return Verdict(
                Decision.DENY,
                f"not allow-listed and approvals are disabled: {unmet[0]}",
                tuple(derivation.capabilities),
                rule="mode-deny",
            )

        return Verdict(
            Decision.ASK,
            f"requires approval: {unmet[0]} ({self.capabilities.explain(unmet[0])})",
            tuple(derivation.capabilities),
            rule="needs-approval",
        )

    # -- derivation --------------------------------------------------------

    def _derive(
        self, tool_name: str, params: dict[str, object], workspace: Path
    ) -> Derivation:
        """Dispatch capability derivation on the tool name."""
        if tool_name == "shell":
            return self._derive_shell(str(params.get("command", "")), workspace)
        if tool_name in ("read_file", "list_dir", "glob_files", "grep_files"):
            return self._derive_read(tool_name, params, workspace)
        if tool_name == "write_file":
            return self._derive_write(tool_name, params, workspace)
        if tool_name == "edit_file":
            return self._derive_edit(tool_name, params, workspace)
        if tool_name == "note_save":
            return Derivation(capabilities=[Capability(CapabilityKind.SESSION_NOTES, "*")])
        # Unknown tools are not "safe by default": give them their own
        # capability and let the decision layer require approval.
        return Derivation(
            capabilities=[Capability(CapabilityKind.TOOL, tool_name)], dynamic=True,
            notes=["unrecognised tool: approval required"],
        )

    def _resolve(self, raw: object, workspace: Path) -> Path | None:
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            return normalize_path(raw, base=workspace)
        except (ValueError, OSError):
            return None

    def _derive_read(self, tool: str, params: dict[str, object], workspace: Path) -> Derivation:
        """Capabilities for reading one path."""
        path = self._resolve(params.get("path", "."), workspace)
        if path is None:
            return Derivation(
                capabilities=[Capability(CapabilityKind.TOOL, tool)], dynamic=True
            )
        derivation = Derivation(capabilities=[Capability(CapabilityKind.FS_READ, _cap_path(path))])
        if self.scope.is_sensitive(path):
            derivation.deny_reasons.append(f"refusing to read a credential store: {path}")
        return derivation

    def _derive_write(self, tool: str, params: dict[str, object], workspace: Path) -> Derivation:
        """Capabilities for writing one path."""
        raw = params.get("path")
        path = self._resolve(raw, workspace)
        if path is None:
            return Derivation(
                capabilities=[Capability(CapabilityKind.TOOL, tool)], dynamic=True
            )
        derivation = Derivation(
            capabilities=[Capability(CapabilityKind.FS_WRITE, _cap_path(path))]
        )
        posix_reference = _posix_system_reference(raw if isinstance(raw, str) else None)
        if self.scope.is_system(path) or posix_reference:
            derivation.deny_reasons.append(f"refusing to write an operating-system path: {raw}")
        elif self.scope.is_sensitive(path):
            derivation.deny_reasons.append(f"refusing to write a credential store: {path}")
        return derivation

    def _derive_edit(self, tool: str, params: dict[str, object], workspace: Path) -> Derivation:
        """Capabilities for editing: read plus write of the same path."""
        derivation = self._derive_write(tool, params, workspace)
        path = self._resolve(params.get("path"), workspace)
        if path is not None:
            derivation.capabilities.append(Capability(CapabilityKind.FS_READ, _cap_path(path)))
        return derivation

    def _derive_shell(self, command: str, workspace: Path) -> Derivation:
        """Capabilities for a shell command, parsed structurally."""
        analysis = parse_command(command)
        derivation = Derivation(dynamic=analysis.dynamic or bool(analysis.notes))
        derivation.notes.extend(analysis.notes)

        for reason in scan_dangerous(command):
            if reason not in derivation.deny_reasons:
                derivation.deny_reasons.append(reason)

        for facts in analysis.commands:
            self._derive_command(facts, workspace, derivation)

        return derivation

    def _derive_command(
        self, facts: CommandFacts, workspace: Path, derivation: Derivation
    ) -> None:
        """Capabilities for one parsed command segment."""
        program = facts.basename
        args = list(facts.argv[1:])
        if program:
            derivation.capabilities.append(Capability(CapabilityKind.PROC_EXEC, program))
        if facts.dynamic:
            derivation.dynamic = True

        for redirect in facts.redirects:
            target = self._resolve(redirect.target, workspace)
            if target is None:
                derivation.dynamic = True
                continue
            if redirect.writes:
                self._add_write(target, derivation, redirect.target)
            elif redirect.reads:
                self._add_read(target, derivation, redirect.target)

        if program.startswith("mkfs"):
            derivation.deny_reasons.append(f"refusing to format a filesystem ({program})")
            return
        if program in ("shutdown", "reboot", "halt", "poweroff"):
            derivation.deny_reasons.append(f"refusing to power-manage the host ({program})")
            return
        if program == "systemctl" and any(arg in ("reboot", "poweroff", "halt", "suspend")
                                          for arg in args):
            derivation.deny_reasons.append("refusing to power-manage the host via systemctl")
            return
        if program in ("format", "diskpart"):
            derivation.deny_reasons.append(f"refusing to run disk tooling ({program})")
            return
        if program == "history" and "-c" in args:
            derivation.notes.append("history clearing requested")

        self._check_destructive_program(program, args, facts, workspace, derivation)
        self._collect_paths(program, args, facts, workspace, derivation)

    def _check_destructive_program(
        self,
        program: str,
        args: list[str],
        facts: CommandFacts,
        workspace: Path,
        derivation: Derivation,
    ) -> None:
        """Hard-deny programs that destroy data or devices."""
        lowered = [arg.lower() for arg in args]

        if program in _CWD_PROGRAMS:
            target_arg = next((arg for arg in args if not arg.startswith("-")), None)
            if target_arg:
                target = self._resolve(target_arg, workspace)
                if target is not None:
                    if target.parent == target:
                        derivation.deny_reasons.append(
                            f"refusing to change directory to a filesystem root: {target}"
                        )
                    elif not self.scope.can_read(target):
                        # A later `rm -rf *` in the same line would then run
                        # outside the workspace; require explicit approval.
                        derivation.dynamic = True
            return

        if program == "dd":
            for arg in args:
                if arg.startswith("of="):
                    raw_target = arg[3:]
                    if raw_target.startswith("/dev/") or "physicaldrive" in raw_target.lower():
                        derivation.deny_reasons.append(f"refusing raw device write: {raw_target}")
                        continue
                    target = self._resolve(raw_target, workspace)
                    if target is not None and self.scope.is_system(target):
                        derivation.deny_reasons.append(f"refusing raw device write: {target}")
            return

        destructive_flags = {"-r", "-rf", "-fr", "-recursive", "--recursive", "/s", "/q"}
        if program in ("rm", "rmdir", "del", "erase", "rd"):
            recursive = any(
                arg in destructive_flags or (arg.startswith("-") and "r" in arg.lower())
                for arg in lowered
            )
            for arg in args:
                if arg.startswith("-") or _WINDOWS_SWITCH.match(arg):
                    continue
                target = self._resolve(arg, workspace)
                if target is None:
                    continue
                if target.parent == target or target == Path.home():
                    derivation.deny_reasons.append(
                        f"refusing recursive delete of {target}" if recursive
                        else f"refusing delete of {target}"
                    )
                elif recursive and self.scope.is_system(target):
                    derivation.deny_reasons.append(f"refusing recursive delete in {target}")
            return

        if program in ("chmod", "chown", "chgrp", "attrib", "icacls"):
            recursive = any(arg in destructive_flags for arg in lowered)
            for arg in args[1:]:
                target = self._resolve(arg, workspace)
                if target is not None and recursive and self.scope.is_system(target):
                    derivation.deny_reasons.append(
                        f"refusing recursive permission change on {target}"
                    )

        if program == "powershell" or program == "pwsh" or program == "remove-item":
            joined = " ".join(lowered)
            recursive = "-recurse" in joined or program == "remove-item"
            if ("remove-item" in joined or program == "remove-item") and recursive:
                for arg in args:
                    candidate = arg.strip("'\"")
                    if candidate.startswith("-"):
                        continue
                    target = self._resolve(candidate, workspace)
                    if target is not None and target.parent == target:
                        derivation.deny_reasons.append(
                            f"refusing recursive delete of {target}"
                        )

    def _collect_paths(
        self,
        program: str,
        args: list[str],
        facts: CommandFacts,
        workspace: Path,
        derivation: Derivation,
    ) -> None:
        """Collect path-like arguments, including redirection targets."""
        positional = [
            arg for arg in args if not arg.startswith("-") and not _WINDOWS_SWITCH.match(arg)
        ]
        if not positional or program in _CWD_PROGRAMS:
            return

        if program in _READ_PROGRAMS:
            for arg in positional:
                path = self._resolve_if_pathlike(arg, workspace, program)
                if path is not None:
                    self._add_read(path, derivation, arg)
            return

        if program == "sed":
            in_place = any(arg.startswith("-i") for arg in args)
            candidates = positional[1:] if in_place else positional
            for arg in candidates:
                path = self._resolve_if_pathlike(arg, workspace, program)
                if path is None:
                    continue
                if in_place:
                    self._add_write(path, derivation, arg)
                else:
                    self._add_read(path, derivation, arg)
            return

        if program == "find":
            if any(arg in ("-delete", "-exec", "-execdir", "-ok") for arg in args):
                derivation.dynamic = True
                for arg in positional:
                    path = self._resolve_if_pathlike(arg, workspace, program)
                    if path is not None:
                        self._add_write(path, derivation, arg)
            else:
                for arg in positional:
                    path = self._resolve_if_pathlike(arg, workspace, program)
                    if path is not None:
                        self._add_read(path, derivation, arg)
            return

        if program in ("mv", "cp", "ln", "install", "rsync"):
            targets = [arg for arg in positional if self._looks_like_path(arg)]
            for arg in targets[:-1]:
                path = self._resolve(arg, workspace)
                if path is not None:
                    self._add_read(path, derivation, arg)
            if targets:
                destination = self._resolve(targets[-1], workspace)
                if destination is not None:
                    self._add_write(destination, derivation)
            return

        if program in ("chmod", "chown", "chgrp"):
            for arg in positional[1:]:
                path = self._resolve_if_pathlike(arg, workspace, program)
                if path is not None:
                    self._add_write(path, derivation, arg)
            return

        if program in _WRITE_PROGRAMS:
            for arg in positional:
                path = self._resolve_if_pathlike(arg, workspace, program)
                if path is not None:
                    self._add_write(path, derivation, arg)
            return

        if program in _OPAQUE_PROGRAMS:
            # Semantics unknown: require approval rather than guess.
            derivation.dynamic = True
            return

        # Unknown program: if it references paths, we cannot tell read from write.
        if any(self._looks_like_path(arg) for arg in positional):
            derivation.dynamic = True

    def _add_read(self, path: Path, derivation: Derivation, raw: str | None = None) -> None:
        derivation.capabilities.append(Capability(CapabilityKind.FS_READ, _cap_path(path)))
        if self.scope.is_sensitive(path):
            derivation.deny_reasons.append(f"refusing to read a credential store: {path}")

    def _add_write(self, path: Path, derivation: Derivation, raw: str | None = None) -> None:
        derivation.capabilities.append(Capability(CapabilityKind.FS_WRITE, _cap_path(path)))
        if self.scope.is_system(path) or _posix_system_reference(raw):
            derivation.deny_reasons.append(
                f"refusing to write an operating-system path: {raw or path} ({_SYSTEM_WRITE_HINT})"
            )
        elif self.scope.is_sensitive(path):
            derivation.deny_reasons.append(f"refusing to write a credential store: {path}")

    @staticmethod
    def _looks_like_path(arg: str) -> bool:
        """Heuristic: does this argument denote a filesystem path?"""
        if not arg or arg.startswith("-"):
            return False
        if arg in (".", ".."):
            return True
        if arg.startswith(("~", "/", "./", "../", ".\\", "..\\")):
            return True
        if "\\" in arg or "/" in arg:
            return True
        if os.name == "nt" and len(arg) > 1 and arg[1] == ":":
            return True
        return False

    def _resolve_if_pathlike(self, arg: str, workspace: Path, program: str) -> Path | None:
        """Resolve a path argument, or return None when it is not one."""
        if self._looks_like_path(arg):
            return self._resolve(arg, workspace)
        # For read/write programs, bare names are still files relative to the CWD.
        if program in _READ_PROGRAMS or program in _WRITE_PROGRAMS:
            if re.fullmatch(r"[\w.\-]+", arg):
                return self._resolve(arg, workspace)
        return None


def _as_pattern(root: Path) -> str:
    text = root.as_posix()
    return text if text.endswith("/") else text + "/"


def _cap_path(path: Path) -> str:
    """Canonical capability target: forward slashes on every platform."""
    return path.as_posix()


def _posix_system_reference(raw: str | None) -> bool:
    """True for POSIX absolute paths when running on Windows.

    On Windows ``/etc/passwd`` resolves to ``<drive>:\\etc\\passwd``, which looks
    like an ordinary file outside the workspace.  A command written that way is
    still addressing an OS location, so writes to it are refused.
    """
    if os.name != "nt" or not raw:
        return False
    if not raw.startswith("/") or raw.startswith("//"):
        return False
    return not (len(raw) > 2 and raw[2] == ":")


__all__ = ["Derivation", "PermissionPolicy", "ShellAnalysis", "scan_dangerous"]
