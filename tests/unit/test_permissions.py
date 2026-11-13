"""Permission regression suite.

Every case here is a shell bypass attempt that a regex-only policy would let
through or fail to escalate.  The expectations are the contract:

* ``deny`` — never executable in this runtime;
* ``ask``  — executable only with explicit human approval;
* ``allow`` — provably confined to the workspace.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from vela.config.models import PermissionsConfig
from vela.permissions.capabilities import Capability, CapabilitySet, Decision
from vela.permissions.manager import GrantStore, PermissionManager
from vela.permissions.paths import WorkspaceScope
from vela.permissions.policy import PermissionPolicy
from vela.permissions.regression_cases import SECURITY_CASES
from vela.util.paths import is_within, normalize_path

pytestmark = pytest.mark.filterwarnings("error::DeprecationWarning")

ALLOW = Decision.ALLOW
ASK = Decision.ASK
DENY = Decision.DENY


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    return root


@pytest.fixture
def policy(workspace: Path) -> PermissionPolicy:
    return PermissionPolicy(
        PermissionsConfig(mode="interactive", workspace_roots=[str(workspace)]), workspace
    )


def shell(policy: PermissionPolicy, command: str) -> Decision:
    return policy.evaluate("shell", {"command": command}).decision


# --------------------------------------------------------------------------- #
# Shell bypass attempts
# --------------------------------------------------------------------------- #

BYPASS_CASES: list[tuple[str, Decision, str]] = [
    (case.command, case.expected, case.label)
    for case in SECURITY_CASES
]


@pytest.mark.parametrize(
    ("command", "expected", "label"), BYPASS_CASES, ids=[case[2] for case in BYPASS_CASES]
)
def test_shell_bypass_matrix(
    policy: PermissionPolicy, command: str, expected: Decision, label: str
) -> None:
    assert shell(policy, command) is expected


def test_deny_reason_is_recorded(policy: PermissionPolicy) -> None:
    verdict = policy.evaluate("shell", {"command": 'bash -c "rm -rf /"'})
    assert verdict.decision is DENY
    assert verdict.rule == "hard-deny"
    assert "rm" in verdict.reason or "delete" in verdict.reason


def test_allow_verdict_lists_capabilities(policy: PermissionPolicy) -> None:
    verdict = policy.evaluate("shell", {"command": "ls -la ."})
    assert verdict.decision is ALLOW
    assert any(cap.kind == "proc.exec" for cap in verdict.capabilities)
    assert any(cap.kind == "fs.read" for cap in verdict.capabilities)


def test_dynamic_command_requires_approval(policy: PermissionPolicy) -> None:
    verdict = policy.evaluate("shell", {"command": "git status"})
    assert verdict.decision is ASK
    assert verdict.rule == "dynamic"


def test_deny_mode_turns_ask_into_deny(workspace: Path) -> None:
    strict = PermissionPolicy(
        PermissionsConfig(mode="deny", workspace_roots=[str(workspace)]), workspace
    )
    assert strict.evaluate("shell", {"command": "git status"}).decision is DENY
    assert strict.evaluate("shell", {"command": "ls"}).decision is ALLOW


def test_allow_mode_still_honours_hard_denies(workspace: Path) -> None:
    permissive = PermissionPolicy(
        PermissionsConfig(mode="allow", workspace_roots=[str(workspace)]), workspace
    )
    assert permissive.evaluate("shell", {"command": "ls"}).decision is ALLOW
    assert permissive.evaluate("shell", {"command": "rm -rf /"}).decision is DENY


# --------------------------------------------------------------------------- #
# Path handling for file tools
# --------------------------------------------------------------------------- #


def test_read_inside_workspace_is_allowed(policy: PermissionPolicy) -> None:
    assert policy.evaluate("read_file", {"path": "src/main.py"}).decision is ALLOW


def test_read_with_parent_traversal_asks(policy: PermissionPolicy) -> None:
    verdict = policy.evaluate("read_file", {"path": "../../../../etc/passwd"})
    assert verdict.decision is ASK


def test_absolute_read_outside_workspace_asks(policy: PermissionPolicy, tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    assert policy.evaluate("read_file", {"path": str(outside)}).decision is ASK


def test_write_to_system_path_is_denied(policy: PermissionPolicy) -> None:
    assert policy.evaluate("write_file", {"path": "/etc/passwd", "content": ""}).decision is DENY


def test_write_inside_workspace_is_allowed(policy: PermissionPolicy) -> None:
    assert policy.evaluate("write_file", {"path": "notes/a.md", "content": ""}).decision is ALLOW


def test_write_outside_workspace_asks(policy: PermissionPolicy, tmp_path: Path) -> None:
    verdict = policy.evaluate("write_file", {"path": str(tmp_path / "x.txt"), "content": ""})
    assert verdict.decision is ASK


def test_edit_requires_read_and_write(policy: PermissionPolicy) -> None:
    verdict = policy.evaluate("edit_file", {"path": "a.txt", "old_string": "a", "new_string": "b"})
    kinds = {cap.kind for cap in verdict.capabilities}
    assert kinds == {"fs.read", "fs.write"}


def test_unknown_tool_requires_approval(policy: PermissionPolicy) -> None:
    verdict = policy.evaluate("mystery_tool", {})
    assert verdict.decision is ASK
    assert verdict.rule == "dynamic"


def test_symlink_escape_is_detected(policy: PermissionPolicy, workspace: Path, tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = workspace / "link.txt"
    try:
        link.symlink_to(outside)
    except OSError:  # pragma: no cover - Windows without developer mode
        pytest.skip("symlink creation not permitted")
    verdict = policy.evaluate("read_file", {"path": "link.txt"})
    assert verdict.decision is ASK


# --------------------------------------------------------------------------- #
# Normalisation primitives
# --------------------------------------------------------------------------- #


def test_normalize_rejects_traversal_visually(workspace: Path) -> None:
    resolved = normalize_path("../../x", base=workspace)
    assert not is_within(workspace, resolved)


def test_is_within_is_separator_aware(workspace: Path) -> None:
    sibling = workspace.parent / "repo-other"
    assert is_within(workspace, workspace / "a.txt")
    assert not is_within(workspace, sibling / "a.txt")


def test_scope_marks_system_paths(workspace: Path) -> None:
    scope = WorkspaceScope.build(PermissionsConfig(workspace_roots=[str(workspace)]), workspace)
    assert scope.is_system(Path("/etc"))
    assert not scope.is_system(workspace / "src")


def test_capability_set_deny_wins() -> None:
    caps = CapabilitySet(allow=("fs.write:/repo/",), deny=("fs.write:/repo/secrets/",))
    assert caps.permits(Capability("fs.write", "/repo/a.txt"))
    assert not caps.permits(Capability("fs.write", "/repo/secrets/key.pem"))


def test_capability_glob_matching() -> None:
    caps = CapabilitySet(allow=("proc.exec:git", "fs.read:/repo/*.py"))
    assert caps.permits(Capability("proc.exec", "git"))
    assert caps.permits(Capability("fs.read", "/repo/main.py"))
    assert not caps.permits(Capability("proc.exec", "rm"))


# --------------------------------------------------------------------------- #
# Approval flow
# --------------------------------------------------------------------------- #


class ScriptedAsker:
    """Asker returning a scripted sequence of decisions."""
    def __init__(self, decisions: list[str]) -> None:
        self.decisions = list(decisions)
        self.requests: list[object] = []

    async def ask(self, request: object) -> str:
        self.requests.append(request)
        return self.decisions.pop(0) if self.decisions else "deny_once"


async def test_allow_verdict_skips_the_asker(policy: PermissionPolicy) -> None:
    asker = ScriptedAsker([])
    manager = PermissionManager(policy, asker=asker)
    verdict = await manager.authorize(tool="shell", params={"command": "ls"})
    assert verdict.decision is ALLOW
    assert asker.requests == []


async def test_ask_without_approver_is_denied(policy: PermissionPolicy) -> None:
    manager = PermissionManager(policy, asker=None)
    verdict = await manager.authorize(tool="shell", params={"command": "git status"})
    assert verdict.decision is DENY
    assert verdict.rule == "no-approver"


async def test_allow_once_does_not_cache(policy: PermissionPolicy) -> None:
    asker = ScriptedAsker(["allow_once", "deny_once"])
    manager = PermissionManager(policy, asker=asker)
    first = await manager.authorize(tool="shell", params={"command": "git status"})
    second = await manager.authorize(tool="shell", params={"command": "git status"})
    assert first.decision is ALLOW
    assert second.decision is DENY
    assert len(asker.requests) == 2


async def test_always_allow_is_capability_scoped(policy: PermissionPolicy, tmp_path: Path) -> None:
    asker = ScriptedAsker(["always_allow", "deny_once"])
    manager = PermissionManager(policy, asker=asker)

    first = await manager.authorize(tool="shell", params={"command": "git status"})
    assert first.decision is ALLOW

    # Same capability set (proc.exec:git + fs.read of the workspace) is cached…
    repeat = await manager.authorize(tool="shell", params={"command": "git status"})
    assert repeat.decision is ALLOW
    assert repeat.rule == "cached-allow"

    # …but a different capability still requires a fresh decision.
    other = await manager.authorize(
        tool="write_file", params={"path": str(tmp_path / "out.txt"), "content": ""}
    )
    assert other.decision is DENY
    assert len(asker.requests) == 2


async def test_always_deny_is_remembered(policy: PermissionPolicy) -> None:
    asker = ScriptedAsker(["always_deny", "allow_once"])
    manager = PermissionManager(policy, asker=asker)
    first = await manager.authorize(tool="shell", params={"command": "git status"})
    second = await manager.authorize(tool="shell", params={"command": "git status"})
    assert first.decision is DENY
    assert second.decision is DENY
    assert second.rule == "cached-deny"
    assert len(asker.requests) == 1


async def test_timeout_denies(policy: PermissionPolicy) -> None:
    import asyncio

    class SlowAsker:
        """Asker that answers too late, to exercise the timeout."""
        async def ask(self, request: object) -> str:
            await asyncio.sleep(1)
            return "allow_once"

    manager = PermissionManager(policy, asker=SlowAsker(), timeout_s=0.05)
    verdict = await manager.authorize(tool="shell", params={"command": "git status"})
    assert verdict.decision is DENY
    assert verdict.rule == "timeout"


async def test_asker_failure_denies(policy: PermissionPolicy) -> None:
    class BrokenAsker:
        """Asker that raises, to exercise failure handling."""
        async def ask(self, request: object) -> str:
            raise RuntimeError("channel down")

    manager = PermissionManager(policy, asker=BrokenAsker())
    verdict = await manager.authorize(tool="shell", params={"command": "git status"})
    assert verdict.decision is DENY
    assert verdict.rule == "asker-error"


async def test_invalid_response_denies(policy: PermissionPolicy) -> None:
    manager = PermissionManager(policy, asker=ScriptedAsker(["yes please"]))
    verdict = await manager.authorize(tool="shell", params={"command": "git status"})
    assert verdict.decision is DENY
    assert verdict.rule == "invalid-response"


async def test_persistent_grants_roundtrip(policy: PermissionPolicy, tmp_path: Path) -> None:
    grants_path = tmp_path / "grants.json"
    store = GrantStore(path=grants_path, persist=True)
    manager = PermissionManager(
        policy, asker=ScriptedAsker(["always_allow"]), grants=store
    )
    await manager.authorize(tool="shell", params={"command": "git status"})
    assert grants_path.exists()

    reloaded = GrantStore(path=grants_path, persist=True)
    manager2 = PermissionManager(policy, asker=None, grants=reloaded)
    verdict = await manager2.authorize(tool="shell", params={"command": "git status"})
    assert verdict.decision is ALLOW
    assert verdict.rule == "cached-allow"
