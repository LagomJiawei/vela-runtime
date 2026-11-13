"""Workspace scope and system-path classification.

The scope answers two questions for the policy layer:

1. Is this path inside a directory the session is allowed to read/write?
2. Is this path part of the operating system (where a write is never a routine
   agent action)?
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from vela.config.models import PermissionsConfig
from vela.util.paths import is_within, is_within_any, normalize_path

_SYSTEM_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/boot",
    "/dev",
    "/proc",
    "/sys",
    "/lib",
    "/lib64",
    "/var/log",
    "/var/lib",
    "/System",
    "/Library",
)

_WINDOWS_SYSTEM_PREFIXES: tuple[str, ...] = (
    "c:/windows",
    "c:/program files",
    "c:/program files (x86)",
    "c:/programdata",
    "c:/$recycle.bin",
    "c:/system volume information",
)

_SENSITIVE_HOME_SUFFIXES: tuple[str, ...] = (
    ".ssh",
    ".aws/credentials",
    ".aws/config",
    ".config/gcloud",
    ".kube/config",
    ".netrc",
    ".pgpass",
    ".docker/config.json",
    ".npmrc",
    ".pypirc",
)


@dataclass(frozen=True, slots=True)
class WorkspaceScope:
    """Resolved read/write roots for one session."""

    workspace: Path
    read_roots: tuple[Path, ...] = field(default_factory=tuple)
    write_roots: tuple[Path, ...] = field(default_factory=tuple)

    @classmethod
    def build(cls, config: PermissionsConfig, workspace: Path) -> WorkspaceScope:
        """Compile configured roots into normalised, comparable paths."""
        base = normalize_path(workspace)
        roots = [
            normalize_path(root, base=base)
            for root in config.workspace_roots
        ] or [base]
        read_roots = tuple(roots) + tuple(
            normalize_path(root, base=base) for root in config.read_roots_extra
        )
        write_roots = tuple(roots) + tuple(
            normalize_path(root, base=base) for root in config.write_roots_extra
        )
        return cls(workspace=base, read_roots=read_roots, write_roots=write_roots)

    # -- questions ---------------------------------------------------------

    def can_read(self, path: Path) -> bool:
        return is_within_any(self.read_roots, path)

    def can_write(self, path: Path) -> bool:
        return is_within_any(self.write_roots, path)

    @property
    def sensitive_paths(self) -> tuple[Path, ...]:
        home = Path.home()
        return tuple(home / suffix for suffix in _SENSITIVE_HOME_SUFFIXES) + (
            Path("/etc/shadow"),
            Path("/etc/sudoers"),
        )

    def is_sensitive(self, path: Path) -> bool:
        return any(is_within(sensitive, path) for sensitive in self.sensitive_paths)

    @staticmethod
    def is_system(path: Path) -> bool:
        """True for OS-owned locations: formatting/overwriting them is never routine."""
        normalised = os.path.normpath(str(path)).replace("\\", "/")
        lowered = normalised.lower()

        # A filesystem root is always system.
        if Path(normalised).parent == Path(normalised):
            return True

        if os.name == "nt":
            if lowered.startswith(_WINDOWS_SYSTEM_PREFIXES):
                return True
            # A drive-relative root produced by a POSIX-style path: "/etc" keeps
            # one leading separator after normpath even on Windows.
            if lowered.startswith("/") and not lowered.startswith("//"):
                return True
            # Any drive root such as "d:" or "d:/".
            if len(lowered) <= 3 and lowered[1:2] == ":":
                return True
            return False

        for prefix in _SYSTEM_PREFIXES:
            if lowered == prefix or lowered.startswith(prefix + "/"):
                return True
        return False


__all__ = ["WorkspaceScope"]
