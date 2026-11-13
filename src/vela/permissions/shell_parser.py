"""Shell command parser.

Matching regexes against the raw command string is easy to evade:
``bash -c "rm -rf /"`` looks like a call to ``bash`` with an opaque quoted
argument, because the payload is one level of parsing deeper.  This parser turns
a command line into structured commands, unwrapping the layers that hide it:

* quoting and escaping (``\\rm``, ``"rm"``, ``r\\m``);
* command separators and pipelines (``;``, ``&&``, ``||``, ``|``, ``&``);
* command substitution (``$(…)``, backticks) — parsed recursively;
* interpreter wrappers (``sh|bash|zsh|dash -c``, ``pwsh|powershell -Command``,
  ``cmd /c``) — parsed recursively;
* ``eval``, ``env``, ``sudo``, ``command``, ``nohup``, ``time``;
* ``${IFS}`` expansion, a classic token-splitting evasion.

It is a *syntax* layer: it does not decide whether a command is safe.  Policy
lives in :mod:`vela.permissions.policy`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_MAX_DEPTH = 6

#: Sentinel used internally so that ``${IFS}`` splits a word while real spaces
#: inside quotes do not.
_IFS_SENTINEL = "\x00"
_VARIABLE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")

_SEPARATORS = frozenset({";", ";;", "&&", "||", "&", "\n"})
_PIPES = frozenset({"|", "|&"})
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "ash", "fish"})
_POWERSHELLS = frozenset({"powershell", "powershell.exe", "pwsh", "pwsh.exe"})
_CMD = frozenset({"cmd", "cmd.exe"})
_PREFIX_WRAPPERS = frozenset(
    {"sudo", "doas", "env", "command", "builtin", "nohup", "time", "exec", "nice"}
)
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


@dataclass(frozen=True, slots=True)
class Redirect:
    """A redirection target and whether it is opened for read or write."""
    operator: str
    target: str

    @property
    def writes(self) -> bool:
        return ">" in self.operator and not self.operator.endswith("&")

    @property
    def reads(self) -> bool:
        return "<" in self.operator and not self.operator.endswith("&")


@dataclass(frozen=True, slots=True)
class CommandFacts:
    """One simple command after unwrapping."""

    argv: tuple[str, ...]
    redirects: tuple[Redirect, ...] = ()
    dynamic: bool = False
    depth: int = 0
    source: str = ""

    @property
    def program(self) -> str:
        return self.argv[0] if self.argv else ""

    @property
    def basename(self) -> str:
        program = self.program.replace("\\", "/")
        return program.rsplit("/", 1)[-1].lower()


@dataclass(frozen=True, slots=True)
class ShellAnalysis:
    """Structured view of a command line: commands, redirects, dynamics."""
    raw: str
    commands: tuple[CommandFacts, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)
    #: True when the line contained ``$(…)``, backticks or an unterminated quote.
    substituted: bool = False

    @property
    def dynamic(self) -> bool:
        return (
            self.substituted
            or any(command.dynamic for command in self.commands)
            or any("unterminated" in note or "unbalanced" in note for note in self.notes)
        )


# --------------------------------------------------------------------------- #
# Lexing
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class _Token:
    """One lexical token with its quoting and escaping state."""
    kind: str  # "word" | "op" | "redirect"
    value: str = ""
    operator: str = ""
    target: str = ""


class _Lexer:
    """Stateful lexer for a single command line."""
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.tokens: list[_Token] = []
        self.nested: list[str] = []
        self.notes: list[str] = []
        self._dynamic = False
        self._buffer: list[str] = []

    # -- helpers -----------------------------------------------------------

    def _flush_word(self) -> None:
        """Commit the pending word as a token."""
        if not self._buffer:
            return
        word = "".join(self._buffer)
        self._buffer.clear()
        if not word:
            return
        # `${IFS}` expands to whitespace that splits one lexical word into many;
        # a sentinel keeps quoted spaces (which must NOT split) intact.
        for part in word.split(_IFS_SENTINEL):
            if part:
                self.tokens.append(_Token(kind="word", value=part))

    def _read_balanced(self, open_index: int) -> tuple[str, int]:
        """Read ``$( … )`` starting at ``open_index``; return inner text and end."""
        depth = 0
        index = open_index
        quote: str | None = None
        while index < len(self.text):
            char = self.text[index]
            if quote:
                if char == quote and self.text[index - 1] != "\\":
                    quote = None
                index += 1
                continue
            if char in ("'", '"'):
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    return self.text[open_index + 1 : index], index + 1
            index += 1
        self.notes.append("unbalanced command substitution")
        return self.text[open_index + 1 :], len(self.text)

    def _read_quoted(self, quote: str) -> None:
        """Read a quoted run, honouring escapes inside double quotes."""
        self.pos += 1
        while self.pos < len(self.text):
            char = self.text[self.pos]
            if char == quote:
                self.pos += 1
                return
            if quote == '"' and char == "\\" and self.pos + 1 < len(self.text):
                # POSIX: inside double quotes only these characters are escaped,
                # so a Windows path ending in "\" keeps its backslash.
                following = self.text[self.pos + 1]
                if following in ('"', "\\", "$", "`", "\n"):
                    self._buffer.append(following)
                    self.pos += 2
                    continue
                self._buffer.append(char)
                self.pos += 1
                continue
            if quote == '"' and char == "$" and self.text[self.pos : self.pos + 2] == "$(":
                inner, end = self._read_balanced(self.pos + 1)
                self.nested.append(inner)
                self._dynamic = True
                self.pos = end
                continue
            if quote == '"' and char == "$":
                match = _VARIABLE.match(self.text[self.pos :])
                if match:
                    name = match.group(1) or match.group(2)
                    self._buffer.append(_IFS_SENTINEL if name == "IFS" else match.group(0))
                    self.pos += len(match.group(0))
                    continue
            if quote == '"' and char == "`":
                inner, end = self._read_backtick(self.pos)
                self.nested.append(inner)
                self._dynamic = True
                self.pos = end
                continue
            self._buffer.append(char)
            self.pos += 1
        self.notes.append("unterminated quote")
        self._dynamic = True

    def _read_backtick(self, start: int) -> tuple[str, int]:
        """Read a backtick substitution and parse it recursively."""
        index = start + 1
        collected: list[str] = []
        while index < len(self.text):
            if self.text[index] == "`":
                return "".join(collected), index + 1
            collected.append(self.text[index])
            index += 1
        self.notes.append("unterminated backtick substitution")
        return "".join(collected), len(self.text)

    def _read_redirect(self) -> None:
        """Read ``>``/``>>``/``<`` and its target."""
        operator = ""
        if self._buffer and "".join(self._buffer).isdigit():
            operator = "".join(self._buffer)
            self._buffer.clear()
        else:
            self._flush_word()

        # &> and >& variants are handled by the control-operator branch, so here
        # the operator starts with < or >.
        operator += self.text[self.pos]
        self.pos += 1
        while self.pos < len(self.text) and self.text[self.pos] in ("<", ">", "&", "|"):
            operator += self.text[self.pos]
            self.pos += 1

        while self.pos < len(self.text) and self.text[self.pos] in " \t":
            self.pos += 1
        target = self._read_target()
        self.tokens.append(_Token(kind="redirect", operator=operator, target=target))

    def _read_target(self) -> str:
        """Read the target word of a redirection."""
        collected: list[str] = []
        while self.pos < len(self.text):
            char = self.text[self.pos]
            if char in " \t\n;&|":
                break
            if char in ("'", '"'):
                quote = char
                self.pos += 1
                while self.pos < len(self.text) and self.text[self.pos] != quote:
                    collected.append(self.text[self.pos])
                    self.pos += 1
                self.pos += 1
                continue
            if char == "\\" and self.pos + 1 < len(self.text):
                collected.append(self.text[self.pos + 1])
                self.pos += 2
                continue
            collected.append(char)
            self.pos += 1
        return _normalise_word("".join(collected))

    # -- main loop ---------------------------------------------------------

    def run(self) -> None:
        """Parse a command line into structured commands and redirects."""
        text = self.text
        while self.pos < len(text):
            char = text[self.pos]

            if char in " \t":
                self._flush_word()
                self.pos += 1
                continue

            if char == "\n":
                self._flush_word()
                self.tokens.append(_Token(kind="op", value="\n"))
                self.pos += 1
                continue

            if char in ("'", '"'):
                self._read_quoted(char)
                continue

            if char == "\\":
                if self.pos + 1 < len(text):
                    self._buffer.append(text[self.pos + 1])
                    self.pos += 2
                else:
                    # A trailing backslash is a literal character (e.g. "C:\").
                    self._buffer.append(char)
                    self.pos += 1
                continue

            if char == "$" and text[self.pos : self.pos + 2] == "$(":
                inner, end = self._read_balanced(self.pos + 1)
                self.nested.append(inner)
                self._dynamic = True
                self.pos = end
                continue

            if char == "`":
                inner, end = self._read_backtick(self.pos)
                self.nested.append(inner)
                self._dynamic = True
                self.pos = end
                continue

            if char == "$":
                match = _VARIABLE.match(text[self.pos :])
                if match:
                    name = match.group(1) or match.group(2)
                    self._buffer.append(_IFS_SENTINEL if name == "IFS" else match.group(0))
                    self.pos += len(match.group(0))
                    continue
                self._buffer.append(char)
                self.pos += 1
                continue

            if char in "<>":
                self._read_redirect()
                continue

            if char in ";&|":
                if char == "&" and text[self.pos : self.pos + 2] == "&>":
                    self._flush_word()
                    self.pos += 2
                    self.tokens.append(
                        _Token(kind="redirect", operator="&>", target=self._read_target())
                    )
                    continue
                self._flush_word()
                two = text[self.pos : self.pos + 2]
                if two in ("&&", "||", "|&", ";;"):
                    self.tokens.append(_Token(kind="op", value=two))
                    self.pos += 2
                else:
                    self.tokens.append(_Token(kind="op", value=char))
                    self.pos += 1
                continue

            self._buffer.append(char)
            self.pos += 1

        self._flush_word()


_IFS_PATTERN = re.compile(r"\$(?:\{IFS\}|IFS)")


def _normalise_word(word: str) -> str:
    """Collapse the IFS sentinel for redirect targets (no word splitting there)."""
    if not word:
        return ""
    return word.replace(_IFS_SENTINEL, " ").strip()


# --------------------------------------------------------------------------- #
# Segmentation and unwrapping
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class _Segment:
    """A simple-command segment between separators, before unwrapping."""
    words: list[str] = field(default_factory=list)
    redirects: list[Redirect] = field(default_factory=list)
    dynamic: bool = False


def _segments(tokens: list[_Token]) -> list[_Segment]:
    """Split the token stream on control operators."""
    segments: list[_Segment] = []
    current = _Segment()
    for token in tokens:
        if token.kind == "word":
            current.words.append(token.value)
            continue
        if token.kind == "redirect":
            current.redirects.append(Redirect(operator=token.operator, target=token.target))
            continue
        if token.value in _SEPARATORS or token.value in _PIPES:
            if current.words or current.redirects:
                segments.append(current)
            current = _Segment()
    if current.words or current.redirects:
        segments.append(current)
    return segments


def _unwrap(
    argv: list[str], redirects: list[Redirect], *, depth: int, source: str
) -> tuple[list[CommandFacts], list[str]]:
    """Strip wrappers and recursively parse embedded interpreters.

    Returns the flattened commands plus any parser notes produced while
    unwrapping (depth limits, syntax problems), so callers can escalate.
    """
    commands: list[CommandFacts] = []
    notes: list[str] = []
    index = 0
    dynamic = False

    # Leading VAR=value assignments.
    while index < len(argv) and _ASSIGNMENT.match(argv[index]):
        index += 1

    while index < len(argv):
        head = argv[index].replace("\\", "/").rsplit("/", 1)[-1].lower()

        if head in _PREFIX_WRAPPERS:
            index += 1
            while index < len(argv) and argv[index].startswith("-"):
                consumes_value = argv[index] in ("-u", "-g", "-p", "-C", "-n") and head in (
                    "sudo",
                    "doas",
                    "nice",
                )
                index += 2 if consumes_value else 1
            # `env FOO=bar cmd`
            while index < len(argv) and _ASSIGNMENT.match(argv[index]):
                index += 1
            continue
        break

    if index >= len(argv):
        if redirects:
            commands.append(
                CommandFacts(argv=(), redirects=tuple(redirects), dynamic=True, depth=depth,
                             source=source)
            )
        return commands, notes

    argv = argv[index:]
    head = argv[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
    rest = argv[1:]

    if head in _SHELLS:
        script = _flag_value(rest, "-c", "--command")
        if script is not None:
            nested = parse_command(script, depth=depth + 1)
            return list(nested.commands) or [
                CommandFacts(argv=tuple(argv), redirects=tuple(redirects), dynamic=True,
                             depth=depth, source=source)
            ], list(nested.notes)
        # `sh` reading from stdin (e.g. `curl … | sh`) has no visible payload.
        dynamic = True
    elif head in _POWERSHELLS:
        script = _flag_value(rest, "-command", "-c")
        if script is not None:
            nested = parse_command(script, depth=depth + 1)
            return list(nested.commands), list(nested.notes)
        dynamic = True
    elif head in _CMD:
        script = _flag_value(rest, "/c", "/k")
        if script is not None:
            nested = parse_command(script, depth=depth + 1)
            return list(nested.commands), list(nested.notes)
        dynamic = True
    elif head == "eval":
        nested = parse_command(" ".join(rest), depth=depth + 1)
        return list(nested.commands) or [
            CommandFacts(argv=tuple(argv), redirects=tuple(redirects), dynamic=True, depth=depth,
                         source=source)
        ], list(nested.notes)
    elif head in ("xargs", "parallel"):
        dynamic = True

    commands.append(
        CommandFacts(
            argv=tuple(argv),
            redirects=tuple(redirects),
            dynamic=dynamic,
            depth=depth,
            source=source,
        )
    )
    return commands, notes


def _flag_value(args: list[str], *flags: str) -> str | None:
    """Return the argument after ``-c`` (also matching ``-lc``, ``/c``)."""
    for index, arg in enumerate(args):
        lowered = arg.lower()
        if lowered in flags:
            return args[index + 1] if index + 1 < len(args) else ""
        if lowered.startswith("-") and not lowered.startswith("--") and "c" in lowered[1:]:
            # -lc, -ec, -ic …
            if lowered.lstrip("-").endswith("c"):
                return args[index + 1] if index + 1 < len(args) else ""
    return None


def parse_command(text: str, *, depth: int = 0) -> ShellAnalysis:
    """Parse a shell command line into flattened, unwrapped commands."""
    if depth > _MAX_DEPTH:
        return ShellAnalysis(
            raw=text,
            commands=(CommandFacts(argv=(), dynamic=True, depth=depth, source=text),),
            notes=("max nesting depth exceeded",),
        )

    lexer = _Lexer(text)
    lexer.run()

    commands: list[CommandFacts] = []
    notes: list[str] = list(lexer.notes)
    for segment in _segments(lexer.tokens):
        if not segment.words and not segment.redirects:
            continue
        source = " ".join(segment.words)
        unwrapped, unwrap_notes = _unwrap(
            list(segment.words), list(segment.redirects), depth=depth, source=source
        )
        commands.extend(unwrapped)
        notes.extend(unwrap_notes)

    for inner in lexer.nested:
        if not inner.strip():
            continue
        nested = parse_command(inner, depth=depth + 1)
        notes.extend(nested.notes)
        commands.extend(nested.commands)

    return ShellAnalysis(
        raw=text,
        commands=tuple(commands),
        notes=tuple(notes),
        substituted=bool(lexer.nested),
    )


__all__ = [
    "CommandFacts",
    "Redirect",
    "ShellAnalysis",
    "parse_command",
]
