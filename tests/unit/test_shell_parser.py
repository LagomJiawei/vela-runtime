"""Shell parser: quoting, pipelines, substitutions, interpreter unwrapping."""

from __future__ import annotations

from vela.permissions.shell_parser import parse_command


def programs(command: str) -> list[str]:
    return [facts.basename for facts in parse_command(command).commands if facts.argv]


def test_simple_command() -> None:
    analysis = parse_command("ls -la src")
    assert len(analysis.commands) == 1
    facts = analysis.commands[0]
    assert facts.argv == ("ls", "-la", "src")
    assert facts.basename == "ls"


def test_pipeline_and_sequencing() -> None:
    assert programs("cat a.txt | grep x && echo done; pwd") == ["cat", "grep", "echo", "pwd"]


def test_bash_c_is_unwrapped() -> None:
    analysis = parse_command('bash -c "rm -rf /tmp/x"')
    assert programs('bash -c "rm -rf /tmp/x"') == ["rm"]
    assert analysis.commands[0].depth == 1


def test_combined_flags_lc_are_unwrapped() -> None:
    assert programs("bash -lc 'rm -rf /tmp/x'") == ["rm"]
    assert programs("/bin/sh -ec 'rm -rf /tmp/x'") == ["rm"]


def test_nested_interpreters_are_unwrapped_recursively() -> None:
    assert programs("sh -c \"sh -c 'rm -rf /tmp/x'\"") == ["rm"]


def test_powershell_and_cmd_wrappers() -> None:
    assert programs('pwsh -Command "del C:\\temp\\x"') == ["del"]
    assert programs('cmd /c "del C:\\temp\\x"') == ["del"]


def test_eval_is_unwrapped() -> None:
    assert programs('eval "rm -rf /tmp/x"') == ["rm"]


def test_command_substitution_is_parsed() -> None:
    analysis = parse_command("echo $(rm -rf /tmp/x)")
    assert programs("echo $(rm -rf /tmp/x)") == ["echo", "rm"]
    assert analysis.dynamic is True


def test_backtick_substitution_is_parsed() -> None:
    assert programs("echo `rm -rf /tmp/x`") == ["echo", "rm"]


def test_ifs_evasion_splits_into_words() -> None:
    facts = parse_command("rm${IFS}-rf${IFS}/tmp/x").commands[0]
    assert facts.argv == ("rm", "-rf", "/tmp/x")


def test_escaped_program_name_is_normalised() -> None:
    assert parse_command("\\rm -rf /tmp/x").commands[0].basename == "rm"
    assert parse_command('"rm" -rf /tmp/x').commands[0].basename == "rm"


def test_quoted_space_stays_in_one_word() -> None:
    facts = parse_command('git commit -m "two words"').commands[0]
    assert "two words" in facts.argv


def test_sudo_env_and_assignments_are_stripped() -> None:
    assert programs("sudo rm -rf /tmp/x") == ["rm"]
    assert programs("env FOO=bar rm -rf /tmp/x") == ["rm"]
    assert programs("FOO=bar BAZ=1 rm -rf /tmp/x") == ["rm"]
    assert programs("command rm -rf /tmp/x") == ["rm"]


def test_redirections_are_captured() -> None:
    facts = parse_command("echo hi > out.txt 2>&1 < in.txt").commands[0]
    operators = {redirect.operator for redirect in facts.redirects}
    targets = {redirect.target for redirect in facts.redirects}
    assert "out.txt" in targets
    assert "in.txt" in targets
    assert any(op.startswith(">") for op in operators)


def test_xargs_marks_command_dynamic() -> None:
    analysis = parse_command("find . -name '*.py' | xargs rm")
    assert analysis.dynamic is True


def test_unknown_shell_without_c_is_dynamic() -> None:
    assert parse_command("curl http://example.com | sh").dynamic is True


def test_unbalanced_quote_is_flagged() -> None:
    analysis = parse_command('echo "unterminated')
    assert "unterminated quote" in analysis.notes
    assert analysis.dynamic is True


def test_empty_command_produces_no_commands() -> None:
    assert parse_command("   ").commands == ()


def test_deep_nesting_is_bounded() -> None:
    from vela.permissions.shell_parser import _MAX_DEPTH

    analysis = parse_command("sh -c 'rm -rf /tmp/x'", depth=_MAX_DEPTH + 1)
    assert any("max nesting depth" in note for note in analysis.notes)
    assert analysis.dynamic is True


def test_nesting_increments_depth() -> None:
    analysis = parse_command("bash -c \"bash -c 'rm -rf /tmp/x'\"")
    # Wrappers are replaced by their payload, so only the innermost command
    # survives — at depth 2.
    assert [command.basename for command in analysis.commands] == ["rm"]
    assert analysis.commands[0].depth == 2
