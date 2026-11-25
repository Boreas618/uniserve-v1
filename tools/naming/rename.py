"""Renames identifiers, files and vocabulary of a tree by naming decisions.

Usage:
    rename.py [--root DIR] [--mapping FILE] [--area AREA ...] [--check]
              [--format] [--no-git] [--report FILE]

Renaming a tree, from its root with a clean working tree:

    PATH=$HOME/.cargo/bin:$PATH python3 tools/naming/rename.py --format
    cargo check --workspace --all-targets
    python3 tools/naming/rename.py --check --format   # 0 files: idempotent

The run is deterministic: the same tree and mapping give the same result,
and a second run changes nothing. A build error after the run names a use of
a renamed item outside its entry's `paths` (code that moved or appeared since
the entry was written): widen that entry's `paths` and run it again on the
tree before the rename. `cargo check` does not build the packages under
`packages/`, which the engine compiles to WebAssembly: `cargo test -p engine
--lib process::` builds the built-in packages and the registry's test
deployment from the renamed tree, under a cache of its own
(`XDG_CACHE_HOME`). An untracked file named in `settings.extra` is renamed
when it is present.

The mapping (`tools/naming/names.toml` by default) holds the decisions as
entries, all applied in one deterministic pass over every tracked text file of
the tree and the untracked files named in `settings.extra`:

  [[move]]     moves a tracked file or directory with `git mv`, file by file
               (so a directory merges into one that exists), and rewrites
               every textual reference to the old path;
  [[vocab]]    renames a word wherever it is a segment of an identifier
               (`Ledger`, `LedgerView`, `spec_ledger_wf`, `LEDGER_X`) and, with
               `prose = true`, wherever it is a word of English prose in a
               comment, a string or Markdown, inflections included (`words`),
               keeping its case and the agreement of `a`/`an`;
  [[rename]]   renames one whole token where it names the decided item
               (`when`, below);
  [[literal]]  rewrites a regular expression in the files of `paths`, after
               the token renames: the edits a rename implies that are not
               renames (a qualified path where a name would clash);
  [[keep]]     protects text that a format outside the tree reads;
  [[kept]]     records a decision that keeps its name;
  [[alias]]    records a decision another entry already applies.

A `[[rename]]` entry's `when` names where its token stands for the item:

  any        everywhere in scope;
  member     after `.` or `::`, or declared (`fn`, `struct`, `const`, ...);
  call       declared, or followed by `(` or `::<`;
  path       next to `::`, or declared by `mod`;
  qualified  after `Owner::` for an owner in `owners` (or `Self::`), or at a
             declaration or an enum variant's line in a file of `def`.

A declaration of an entry with `impl` counts only inside an `impl` block of
that type; a call of an entry with `receivers` counts only after one of those
receivers (`spawn.refused(...)`), after `Owner::`, or as `self.` inside the
type's own `impl` block. A position after `Name::`, or inside an `impl`, `trait`
or `enum` block of a `Name` in `except`, is another item.

Text is split by language into code, comments, string literals and Markdown
prose. Renames apply in code, in code spans (backticks, quoted names, Rust
format captures, string literals without whitespace, fenced examples in doc
comments) and, in prose, to identifier-shaped tokens (with `_`, an inner
capital, a digit, or all capitals) and to names capitalised mid-sentence; a
plain English word of prose changes only by a `[[vocab]]` entry with
`prose = true`. A comment or docstring paragraph that a rename lengthens past
`settings.line_length` is filled again. A token is rewritten
at most once per run, and a mapping whose result of one entry is the source
of another entry in a file both cover is rejected, so a second run changes
nothing. Comment lines `NAME-PENDING: <names>` whose names are all decided are
removed.

`--format` passes each rewritten Rust and Python file through rustfmt and
ruff (`RUFF`, else `.venv/bin/ruff`, else `ruff`) when the file was formatted
before. `--check` changes nothing and exits 1 when a run would change a file.
`--report` writes, per entry, the replacements and files, and every string
literal edited.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# The segments of an identifier: an acronym before a capitalised word, a
# capitalised or lower-case word, an acronym, or digits.
SEGMENT = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")

# The keywords after which a token is being declared, in Rust, TLA+ and
# Python (`pub open spec fn x`, `CONSTANT x`, `def x`).
DECLARATION = re.compile(
    r"(?:\bfn|\bstruct|\benum|\btype|\bconst|\bmod|\btrait|\bstatic|\bunion"
    r"|\bVARIABLES?|\bCONSTANTS?|\bMODULE|\bdef|\bclass)\s+$"
)

PENDING = re.compile(
    r"^[ \t]*(?://|#|\\\*)[ \t]*NAME-PENDING:[ \t]*(?P<names>.*)\n", re.M
)

VOWELS = "aeiouAEIOU"

# A code span of prose, and of a Rust format string, which also captures names.
# A quoted single name (`"Scoped"`) in prose is code too.
SPAN = r"`[^`\n]+`|(?<=\")[A-Za-z_][A-Za-z0-9_]*(?=\")"
FORMAT_SPAN = SPAN + r"|(?<=\{)[A-Za-z_][A-Za-z0-9_]*(?=[:}])"

LANGUAGES = {
    ".rs": "c",
    ".proto": "c",
    ".cu": "c",
    ".cuh": "c",
    ".c": "c",
    ".h": "c",
    ".cc": "c",
    ".cpp": "c",
    ".hpp": "c",
    ".js": "c",
    ".ts": "c",
    ".py": "py",
    ".pyi": "py",
    ".toml": "hash",
    ".sh": "hash",
    ".bash": "hash",
    ".yaml": "hash",
    ".yml": "hash",
    ".tla": "tla",
    ".cfg": "tla",
    ".md": "md",
}

HASH_NAMES = {"justfile", "Justfile", "Dockerfile", "Makefile", ".gitignore"}


# Mapping


def glob_regex(pattern: str) -> re.Pattern:
    """A glob over `/`-separated paths: `**` spans directories, `*` does not."""
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


@dataclass
class Scope:
    """The files an entry covers: `paths` less `exclude`, as globs."""

    paths: list[re.Pattern]
    exclude: list[re.Pattern]

    @classmethod
    def of(cls, entry: dict) -> Scope:
        return cls(
            [glob_regex(g) for g in entry.get("paths", ["**"])],
            [glob_regex(g) for g in entry.get("exclude", [])],
        )

    def covers(self, path: str) -> bool:
        return any(p.match(path) for p in self.paths) and not any(
            p.match(path) for p in self.exclude
        )


@dataclass
class Vocab:
    """A word and its inflections, each mapped to its replacement words."""

    id: str
    words: dict[str, list[str]]
    prose: bool
    scope: Scope
    protect: list[re.Pattern]
    hits: int = 0
    files: set = field(default_factory=set)


@dataclass
class Rename:
    """A token renamed in a scope where it stands in the position `when`."""

    id: str
    source: str
    target: str
    when: str
    owners: list[str]
    defs: list[re.Pattern]
    impl: list[str]
    receivers: list[str]
    scope: Scope
    excepted: list[str] = field(default_factory=list)
    hits: int = 0
    files: set = field(default_factory=set)


@dataclass
class Literal:
    """A regular expression rewritten in a scope after the renames."""

    id: str
    pattern: re.Pattern
    replace: str
    scope: Scope
    hits: int = 0
    files: set = field(default_factory=set)


@dataclass
class Move:
    id: str
    source: str
    target: str
    moved: list = field(default_factory=list)


@dataclass
class Mapping:
    exclude: list[re.Pattern]
    extra: list[str]
    moves: list[Move]
    vocab: list[Vocab]
    renames: list[Rename]
    literals: list[Literal]
    keeps: list[tuple[Scope, re.Pattern]]
    decided: set[str]
    limits: dict[str, int]


def load(path: Path, areas: set[str]) -> Mapping:
    """Reads the mapping at `path`, only the entries of `areas` when given."""
    data = tomllib.loads(path.read_text())
    settings = data.get("settings", {})

    def chosen(entry: dict) -> bool:
        return not areas or entry.get("area") in areas

    # The names whose `NAME-PENDING` markers this run resolves: those its
    # entries rename, and those a decision keeps.
    decided = {entry["name"] for entry in data.get("kept", [])}
    for entry in data.get("rename", []):
        if chosen(entry):
            # A marker an earlier area's run already renamed names the target.
            decided.update((entry["from"], entry["to"]))
    for entry in data.get("vocab", []):
        if chosen(entry):
            decided.update(w[:1].upper() + w[1:] for w in entry["words"])
            decided.update(entry["words"])

    return Mapping(
        exclude=[glob_regex(g) for g in settings.get("exclude", [])],
        extra=settings.get("extra", []),
        moves=[
            Move(m["id"], m["from"], m["to"])
            for m in data.get("move", [])
            if chosen(m)
        ],
        vocab=[
            Vocab(
                v["id"],
                {k: w.split() for k, w in v["words"].items()},
                v.get("prose", False),
                Scope.of(v),
                [re.compile(p) for p in v.get("protect", [])],
            )
            for v in data.get("vocab", [])
            if chosen(v)
        ],
        renames=sorted_renames(
            [
                Rename(
                    r["id"],
                    r["from"],
                    r["to"],
                    r.get("when", "any"),
                    r.get("owners", []),
                    [glob_regex(g) for g in r.get("def", [])],
                    r.get("impl", []),
                    r.get("receivers", []),
                    Scope.of(r),
                    r.get("except", []),
                )
                for r in data.get("rename", [])
                if chosen(r) and r["from"] != r["to"]
            ]
        ),
        literals=[
            Literal(
                lit["id"],
                re.compile(lit["pattern"], re.M),
                lit["replace"],
                Scope.of(lit),
            )
            for lit in data.get("literal", [])
            if chosen(lit)
        ],
        keeps=[
            (Scope.of(k), re.compile(k["pattern"], re.M))
            for k in data.get("keep", [])
        ],
        decided=decided,
        limits=settings.get("line_length", {}),
    )


SPECIFICITY = {"qualified": 0, "call": 1, "member": 2, "path": 3, "any": 4}


def sorted_renames(renames: list[Rename]) -> list[Rename]:
    """The entries of a token in the order they are tried: narrowest first."""
    return sorted(
        renames,
        key=lambda r: (
            SPECIFICITY[r.when] - (0.5 if r.receivers or r.impl else 0)
        ),
    )


def validate(mapping: Mapping, files: list[str]) -> None:
    """Rejects a mapping whose second run would change its first run's text.

    That is the case when an entry's result is another entry's source in a
    file both cover, or when a word becomes a word of the vocabulary.
    """
    errors = []
    sources: dict[str, list[Rename]] = {}
    for r in mapping.renames:
        sources.setdefault(r.source, []).append(r)
    for r in mapping.renames:
        for other in sources.get(r.target, []):
            shared = [f for f in files if r.scope.covers(f)]
            if any(other.scope.covers(f) for f in shared):
                errors.append(
                    f"{r.id}: its result `{r.target}` is the source of"
                    f" {other.id} in a file both cover"
                )
    roots = {w: v.id for v in mapping.vocab for w in v.words}
    for v in mapping.vocab:
        for word, replacement in v.words.items():
            for w in replacement:
                if w.lower() in roots:
                    errors.append(
                        f"{v.id}: `{word}` becomes `{w}`, a word of"
                        f" {roots[w.lower()]}"
                    )
    for r in mapping.renames:
        before = {s.lower() for s in SEGMENT.findall(r.source)}
        for seg in SEGMENT.findall(r.target):
            if seg.lower() in roots and seg.lower() not in before:
                errors.append(
                    f"{r.id}: `{r.target}` holds `{seg}`, a word of"
                    f" {roots[seg.lower()]}"
                )
    if errors:
        sys.exit("mapping rejected:\n  " + "\n  ".join(errors))


# Lexing


def language(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    if name in HASH_NAMES:
        return "hash"
    return LANGUAGES.get(os.path.splitext(name)[1], "plain")


def lex(text: str, lang: str) -> list[tuple[str, int, int]]:
    """Splits `text` into (kind, start, end) runs.

    The kinds are "code", "comment", "string" and "md" (Markdown prose).
    """
    if lang == "md":
        return lex_markdown(text)
    if lang == "plain":
        return [("code", 0, len(text))]
    out: list[tuple[str, int, int]] = []
    n = len(text)
    i = start = 0
    while i < n:
        end, kind = token_end(text, i, lang)
        if kind is None:
            i += 1
            continue
        if i > start:
            out.append(("code", start, i))
        out.append((kind, i, end))
        i = start = end
    if n > start:
        out.append(("code", start, n))
    return out


def line_end(text: str, i: int) -> int:
    end = text.find("\n", i)
    return len(text) if end < 0 else end


def token_end(text: str, i: int, lang: str) -> tuple[int, str | None]:
    """The end and kind of a comment or string starting at `i`, if any."""
    c = text[i]
    two = text[i : i + 2]
    n = len(text)
    if lang == "c" and two == "//":
        return line_end(text, i), "comment"
    if lang == "c" and two == "/*":
        depth, j = 1, i + 2
        while j < n and depth:
            if text.startswith("/*", j):
                depth, j = depth + 1, j + 2
            elif text.startswith("*/", j):
                depth, j = depth - 1, j + 2
            else:
                j += 1
        return j, "comment"
    if lang == "tla" and two == "\\*":
        return line_end(text, i), "comment"
    if lang == "tla" and two == "(*":
        j = text.find("*)", i + 2)
        return (n if j < 0 else j + 2), "comment"
    if lang in ("py", "hash") and c == "#":
        return line_end(text, i), "comment"
    if lang == "c" and c == "r" and not continues_ident(text, i):
        m = re.match(r'r(#*)"', text[i:])
        if m:
            close = '"' + m.group(1)
            j = text.find(close, i + len(m.group(0)))
            return (n if j < 0 else j + len(close)), "string"
    if lang == "c" and c == "'":
        m = re.match(r"'(?:\\.|\\u\{[0-9a-fA-F]+\}|[^\\'\n])'", text[i:])
        return (i + len(m.group(0)), "string") if m else (i, None)
    if c == '"' or (c == "'" and lang in ("py", "hash")):
        if lang == "py" and text.startswith(c * 3, i):
            j = text.find(c * 3, i + 3)
            return (n if j < 0 else j + 3), "string"
        if lang == "hash" and c == "'":
            j = text.find("'", i + 1)
            return (n if j < 0 else j + 1), "string"
        j = i + 1
        while j < n and text[j] != c:
            if text[j] == "\\":
                j += 1
            elif text[j] == "\n" and lang != "c":
                break
            j += 1
        return min(j + 1, n), "string"
    return i, None


def continues_ident(text: str, i: int) -> bool:
    return i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")


def lex_markdown(text: str) -> list[tuple[str, int, int]]:
    """Fenced blocks are code; the rest is prose with inline code spans."""
    out = []
    pos = 0
    fence = re.compile(r"^(```|~~~)[^\n]*\n.*?^\1[ \t]*$", re.M | re.S)
    for m in fence.finditer(text):
        if m.start() > pos:
            out.append(("md", pos, m.start()))
        out.append(("code", m.start(), m.end()))
        pos = m.end()
    if pos < len(text):
        out.append(("md", pos, len(text)))
    return out


def impl_blocks(text: str, runs: list) -> list[tuple[int, int, set[str]]]:
    """The extent of every Rust `impl` and `trait` block, with its names.

    A block's names are its type's, and its trait's for a trait `impl`.
    """
    masked = list(text)
    for kind, a, b in runs:
        if kind != "code":
            masked[a:b] = " " * (b - a)
    code = "".join(masked)
    out = []
    for m in re.finditer(r"\b(impl|trait|enum)\b", code):
        brace = code.find("{", m.end())
        semi = code.find(";", m.end())
        if brace < 0 or (0 <= semi < brace):
            continue
        header = code[m.end() : brace]
        if m.group(1) in ("trait", "enum"):
            header = re.split(r"[:<]", header, maxsplit=1)[0]
        header = re.sub(r"\bwhere\b.*", "", header, flags=re.S)
        names = set()
        for part in header.split(" for "):
            depth = 0
            stripped = []
            for ch in part:
                if ch == "<":
                    depth += 1
                elif ch == ">":
                    depth -= 1
                elif depth == 0:
                    stripped.append(ch)
            idents = IDENT.findall("".join(stripped))
            if idents:
                names.add(idents[-1])
        if not names:
            continue
        depth, j = 0, brace
        while j < len(code):
            if code[j] == "{":
                depth += 1
            elif code[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out.append((brace, j, names))
    return out


def fenced_in_comments(text: str) -> list[tuple[int, int]]:
    """The fenced code blocks (```) of comments, as in Rust doc comments."""
    out = []
    start = None
    pos = 0
    for line in text.splitlines(keepends=True):
        body, n = re.subn(r"^\s*(//[/!]?|#|\*|\\\*)\s?", "", line, count=1)
        if n and body.lstrip().startswith("```"):
            if start is None:
                start = pos + len(line)
            else:
                out.append((start, pos))
                start = None
        pos += len(line)
    return out


# Rewriting


def styled(words: list[str], original: str, camel: bool, snake: bool) -> str:
    """`words` in the case style of the identifier segment `original`."""
    if len(original) > 1 and original.isupper():
        return "_".join(w.upper() for w in words)
    if original[0].isupper():
        if camel or not snake:
            return "".join(w[:1].upper() + w[1:] for w in words)
        return "_".join([words[0][:1].upper() + words[0][1:]] + words[1:])
    if camel and not snake:
        return words[0] + "".join(w[:1].upper() + w[1:] for w in words[1:])
    return "_".join(words)


def identifier_shaped(token: str) -> bool:
    """Whether `token` can only be an identifier, never an English word."""
    return (
        "_" in token.strip("_")
        or re.search(r"[a-z][A-Z]", token) is not None
        or re.search(r"[0-9]", token) is not None
        or (len(token) > 1 and token.isupper())
    )


def article(gap: str, word: str) -> str:
    """`gap` with a trailing `a`/`an` that agrees with the next `word`."""
    m = re.search(r"(?:^|(?<=\s))(a|an|A|An)(\s+)$", gap)
    if m is None:
        return gap
    wanted = "an" if word[0] in VOWELS else "a"
    if m.group(1).lower() == wanted:
        return gap
    fixed = wanted if m.group(1)[0].islower() else wanted.capitalize()
    return gap[: m.start(1)] + fixed + m.group(2)


class FileRewriter:
    """The rewrite of one file by the entries whose scope covers it."""

    def __init__(self, path: str, mapping: Mapping, report: dict):
        self.path = path
        self.mapping = mapping
        self.report = report
        self.vocab = [v for v in mapping.vocab if v.scope.covers(path)]
        self.renames: dict[str, list[Rename]] = {}
        self.literal_tokens = []
        for r in mapping.renames:
            if not r.scope.covers(path):
                continue
            if IDENT.fullmatch(r.source):
                self.renames.setdefault(r.source, []).append(r)
            else:
                self.literal_tokens.append(r)
        self.words: dict[str, tuple[Vocab, list[str]]] = {}
        for v in self.vocab:
            for word, replacement in v.words.items():
                self.words[word] = (v, replacement)
        self.literals = [
            lit for lit in mapping.literals if lit.scope.covers(path)
        ]
        self.impls: list[tuple[int, int, set[str]]] = []
        self.fences: list[tuple[int, int]] = []
        self.text = ""

    def active(self) -> bool:
        return bool(
            self.vocab or self.renames or self.literal_tokens or self.literals
        )

    # Positions

    def impl_at(self, pos: int) -> set[str]:
        """The names of the innermost `impl` or `trait` block around `pos`."""
        inner: set[str] = set()
        for a, b, names in self.impls:
            if a <= pos <= b:
                inner = names
        return inner

    def declared(self, start: int, when: str) -> bool:
        """Whether the token at `start` is being declared as `when` names."""
        before = self.text[max(0, start - 40) : start]
        if when == "call":
            return re.search(r"\b(fn|def)\s+$", before) is not None
        return DECLARATION.search(before) is not None

    def in_use(self, start: int, end: int) -> bool:
        """Whether the token at `start` is a leaf name a Rust `use` imports."""
        if language(self.path) != "c":
            return False
        if not re.match(r"\s*([,};]|as\b)", self.text[end : end + 8]):
            return False
        before = self.text[max(0, start - 800) : start]
        items = list(re.finditer(r"(?m)^\s*(pub(\([^)]*\))?\s+)?use\s", before))
        return bool(items) and ";" not in before[items[-1].end() :]

    def stands(self, r: Rename, start: int, end: int, span: str | None) -> bool:
        """Whether the token at `start` names the item of entry `r`."""
        text = self.text
        before = text[max(0, start - 120) : start]
        after = text[end : end + 4]
        # `Self::` names the owner only in its declaring file or its `impl`.
        own = any(d.match(self.path) for d in r.defs) or bool(
            self.impl_at(start) & set(r.owners + r.impl)
        )
        names = r.owners + r.impl + (["Self"] if own else [])
        owners = "|".join(re.escape(o) for o in names)
        qualified = bool(owners) and re.search(
            rf"\b(?:{owners})(?:<[^<>]*>)?::\s*$", before
        )
        if r.excepted:
            # Verus's `x is Name` tests a variant, which `except` protects too.
            names = "|".join(re.escape(o) for o in r.excepted)
            if (
                re.search(rf"\b(?:{names})::\s*$", before)
                or re.search(r"\bis\s+$", before)
                or self.impl_at(start) & set(r.excepted)
            ):
                return False
        if span is not None and r.when != "any":
            core = span.strip("`[]").rstrip("()")
            if r.owners or r.impl:
                # A member in a code span names its owner (`Owner::name`)
                # or is called (`x.name()`).
                names = r.owners + r.impl
                return any(
                    core.endswith(f"{o}::{r.source}") for o in names
                ) or (span.strip("`").endswith(f".{r.source}()"))
            if r.when == "path":
                # A module named in a span is named by a path (`crate::x`);
                # the bare word is a string's own value (`"decision"`).
                return f"::{r.source}" in core or f"{r.source}::" in core
            return core == r.source or core.endswith(
                ("::" + r.source, "." + r.source)
            )
        if r.when == "any":
            return True
        if r.when == "path":
            return (
                re.search(r"::\s*$", before) is not None
                or after.startswith("::")
                or re.search(r"\bmod\s+$", before) is not None
            )
        # A method or a variant is not imported by name; a free item is.
        free = not (r.owners or r.impl or r.receivers)
        if free and r.when != "qualified" and self.in_use(start, end):
            return True
        declared = self.declared(start, r.when)
        if declared and r.impl:
            # `impl` names Rust types: a declaration is the item's only inside
            # an `impl` block of one of them, so a declaration in another
            # language (a Python `def` of the same name) is another item.
            return language(self.path) == "c" and bool(
                self.impl_at(start) & set(r.impl)
            )
        # A variant is declared on its own line of its enum, never after a
        # keyword: a type of the same name declared there is another item.
        if declared and r.when != "qualified":
            return True
        if r.when == "qualified":
            if qualified:
                return True
            if any(d.match(self.path) for d in r.defs):
                line = before.rsplit("\n", 1)[-1]
                return (
                    line.strip() == ""
                    and re.match(r"\s*([,({]|$)", after) is not None
                )
            return False
        dotted = re.search(r"(\.|::)\s*$", before) is not None
        called = dotted
        if r.when == "call":
            called = re.match(r"\s*(\(|::<)", after) is not None
        if not called and not qualified:
            return False
        # A method is called on a receiver or through a path; a bare call
        # names a free function of the same name.
        method_call = re.search(r"\.\s*$", before) is not None
        if r.impl and not (method_call or qualified):
            return False
        if r.receivers and not qualified:
            receivers = "|".join(r.receivers)
            # A receiver on an earlier line of a doc comment's example.
            wide = re.sub(
                r"\n[ \t]*(?://[/!]?|#)",
                "\n",
                text[max(0, start - 600) : start],
            )
            if re.search(rf"(?<!\w)(?:{receivers})\s*\.\s*$", wide):
                return True
            return re.search(r"\bself\s*\.\s*$", before) is not None and bool(
                self.impl_at(start) & set(r.impl)
            )
        return True

    def rename(self, start: int, end: int, ctx: str, span: str | None):
        token = self.text[start:end]
        for r in self.renames.get(token, []):
            if ctx == "prose" and not (
                identifier_shaped(token) or self.capitalized_inside(start)
            ):
                continue
            if ctx == "prose" or self.stands(r, start, end, span):
                r.hits += 1
                r.files.add(self.path)
                return r.target
        return None

    def capitalized_inside(self, start: int) -> bool:
        """Whether the prose word at `start` is capitalised mid-sentence.

        A name is (`Prune`, `Unallocate` in a list of actions); a word that
        starts a sentence is not.
        """
        if not self.text[start].isupper():
            return False
        before = self.text[max(0, start - 40) : start]
        # A line break inside a comment continues the sentence.
        before = re.sub(
            r"[ \t]*(\n[ \t]*(//[/!]?|#|\\\*|\(\*|\*)?[ \t]*)+$", " ", before
        )
        after_word = re.search(r"([\w,;)\]`'\"]\s+|\(\s*)$", before)
        after_stop = re.search(r"[.!?:|#*]\s+$", before)
        return after_word is not None and after_stop is None

    def kebab(self, s: int, e: int) -> bool:
        """Whether the token at `s`..`e` is a word of a kebab-case name."""
        text = self.text
        return (text[s - 1 : s] == "-" and text[s - 2 : s - 1].isalnum()) or (
            text[e : e + 1] == "-" and text[e + 1 : e + 2].isalnum()
        )

    def vocab_identifier(self, token: str, kebab: bool = False) -> str | None:
        """`token` with every vocabulary word among its segments replaced."""
        snake = "_" in token
        camel = re.search(r"[a-z0-9][A-Z]", token) is not None
        out = []
        pos = 0
        changed = False
        for m in SEGMENT.finditer(token):
            out.append(token[pos : m.start()])
            pos = m.end()
            seg = m.group(0)
            found = self.words.get(seg.lower())
            if found is None:
                out.append(seg)
                continue
            vocab, replacement = found
            vocab.hits += 1
            vocab.files.add(self.path)
            changed = True
            styled_words = styled(replacement, seg, camel, snake)
            if kebab and "_" in styled_words:
                styled_words = styled_words.replace("_", "-")
            out.append(styled_words)
        out.append(token[pos:])
        return "".join(out) if changed else None

    def vocab_prose(self, token: str) -> str | None:
        found = self.words.get(token.lower())
        if found is None or not found[0].prose:
            return None
        vocab, replacement = found
        vocab.hits += 1
        vocab.files.add(self.path)
        if len(token) > 1 and token.isupper():
            return " ".join(w.upper() for w in replacement)
        if token[0].isupper():
            first = replacement[0][:1].upper() + replacement[0][1:]
            return " ".join([first] + replacement[1:])
        return " ".join(replacement)

    # Runs

    def code(self, a: int, b: int, edits: list, span: str | None = None):
        for m in IDENT.finditer(self.text, a, b):
            if self.blocked(m.start()):
                continue
            result = self.rename(m.start(), m.end(), "code", span)
            kebab = self.kebab(m.start(), m.end())
            if result is None:
                result = self.vocab_identifier(m.group(0), kebab)
            elif kebab:
                # A word of a kebab-case name (`evoserve-numerics`) keeps
                # the name's separator.
                result = result.replace("_", "-")
            if result is not None:
                edits.append((m.start(), m.end(), result))

    def prose(self, a: int, b: int, edits: list, spans: str = SPAN) -> None:
        """English with code spans: backticked spans are code."""
        pos = a
        for m in re.finditer(spans, self.text[a:b]):
            s, e = a + m.start(), a + m.end()
            self.words_of(pos, s, edits)
            self.code(s, e, edits, self.text[s:e])
            pos = e
        self.words_of(pos, b, edits)

    def words_of(self, a: int, b: int, edits: list) -> None:
        text = self.text
        protected = [
            (a + m.start(), a + m.end())
            for v in self.vocab
            for p in v.protect
            for m in p.finditer(text[a:b])
        ]
        for m in IDENT.finditer(text, a, b):
            s, e = m.start(), m.end()
            if self.blocked(s) or any(x <= s < y for x, y in protected):
                continue
            token = m.group(0)
            pathlike = (
                text[s - 1 : s] in ("/", ".")
                or text[s - 2 : s] == "::"
                or text[e : e + 1] == "/"
                or text[e : e + 2] == "::"
                or (text[e : e + 1] == "." and text[e + 1 : e + 2].isalnum())
            )
            fenced = any(x <= s < y for x, y in self.fences)
            ctx = "code" if pathlike or fenced else "prose"
            result = self.rename(s, e, ctx, None)
            if result is None and (ctx == "code" or identifier_shaped(token)):
                result = self.vocab_identifier(token, self.kebab(s, e))
            elif result is None:
                result = self.vocab_prose(token)
                if result is not None:
                    gap_start = max(a, s - 4)
                    gap = text[gap_start:s]
                    fixed = article(gap, result)
                    if fixed != gap:
                        edits.append((gap_start, s, fixed))
            if result is not None:
                edits.append((s, e, result))

    def string(self, a: int, b: int, edits: list) -> None:
        m = re.match(r"[rRbBuUfF]*#*(\"\"\"|'''|\"|')", self.text[a:b])
        body = a + (m.end() if m else 0)
        inner = self.text[body:b].strip(" \"'#")
        mark = len(edits)
        if re.search(r"\s", inner):
            # A Rust format string's captures (`{name}`, `{name:?}`) are code.
            rust = language(self.path) == "c"
            self.prose(body, b, edits, FORMAT_SPAN if rust else SPAN)
        else:
            self.code(body, b, edits, self.text[body:b].strip("\"'#"))
        if len(edits) > mark:
            self.report.setdefault("strings", []).append(
                {
                    "file": self.path,
                    "line": self.text.count("\n", 0, a) + 1,
                    "old": self.text[a:b][:160],
                }
            )

    def blocked(self, pos: int) -> bool:
        return any(x <= pos < y for x, y in self.fixed)

    def rewrite(self, text: str, paths: re.Pattern | None, table: dict) -> str:
        """`text` rewritten by every entry that covers this file."""
        self.text = text
        edits: list[tuple[int, int, str]] = []
        self.fixed: list[tuple[int, int]] = []
        for scope, pattern in self.mapping.keeps:
            if scope.covers(self.path):
                self.fixed += [
                    (m.start(), m.end()) for m in pattern.finditer(text)
                ]
        for m in PENDING.finditer(text):
            if self.resolved(m.group("names")):
                edits.append((m.start(), m.end(), ""))
                self.fixed.append((m.start(), m.end()))
        if paths is not None:
            for m in paths.finditer(text):
                if not self.blocked(m.start()):
                    edits.append((m.start(), m.end(), table[m.group(0)]))
                    self.fixed.append((m.start(), m.end()))
        for r in self.literal_tokens:
            pattern = re.compile(
                rf"(?<![A-Za-z0-9_\-]){re.escape(r.source)}(?![A-Za-z0-9_\-])"
            )
            for m in pattern.finditer(text):
                if not self.blocked(m.start()):
                    edits.append((m.start(), m.end(), r.target))
                    self.fixed.append((m.start(), m.end()))
                    r.hits += 1
                    r.files.add(self.path)
        lang = language(self.path)
        self.fences = fenced_in_comments(text) if lang != "md" else []
        runs = lex(text, lang)
        if lang == "c":
            self.impls = impl_blocks(text, runs)
        for kind, a, b in runs:
            if kind == "code":
                self.code(a, b, edits)
            elif kind == "string":
                self.string(a, b, edits)
            else:
                self.prose(a, b, edits)
        out = []
        pos = 0
        for a, b, new in sorted(edits):
            if a < pos:
                continue
            out.append(text[pos:a])
            out.append(new)
            pos = b
        out.append(text[pos:])
        result = "".join(out)
        for lit in self.literals:
            result, n = lit.pattern.subn(lit.replace, result)
            if n:
                lit.hits += n
                lit.files.add(self.path)
        limit = self.mapping.limits.get(os.path.splitext(self.path)[1], 0)
        if limit and result != text:
            result = reflow(text, result, limit, lang)
        return result

    def resolved(self, names: str) -> bool:
        """Whether every name a `NAME-PENDING` comment lists is decided."""
        listed = re.findall(r"`([^`]+)`", names) or [
            names.strip().rstrip(".").split(" ")[0]
        ]
        return all(
            name.split("::")[-1].strip("`. ") in self.mapping.decided
            for name in listed
        )


COMMENT = re.compile(r"^(\s*(?:///|//!|//|#)[ \t]*)(?=\S)")
ITEM = re.compile(r"^(?:[-*+] |\d+\. )")
# One plain string of an implicitly joined sequence, alone on its line.
CHUNK = re.compile(r'^(\s*)"((?:[^"\\]|\\.)*)"$')
STOP = re.compile(r"^(?:[-*+] |\d+\. |\||```|#|>|\s)")


def reflow(original: str, text: str, limit: int, lang: str) -> str:
    """`text` with the paragraphs its rewrite made too long filled again.

    A comment, docstring or string paragraph that the rewrite of `original`
    made longer than `limit` is filled again.

    A paragraph is filled from its first changed line on, with that line's
    prefix (`//!`, `#`, indentation, or the quotes of an implicitly joined
    string); a line already too long in `original`, and code, are kept.
    """
    lines = text.split("\n")
    before = original.split("\n")
    changed: dict[int, int] = {}
    matcher = difflib.SequenceMatcher(None, before, lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        for j in range(j1, j2):
            k = i1 + (j - j1)
            changed[j] = len(before[k]) if k < i2 else 0
    docs = docstring_rows(text, lang) if lang == "py" else set()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if i not in changed or len(line) <= limit or changed[i] > limit:
            out.append(line)
            i += 1
            continue
        filled, i = fill(lines, i, limit, lang, docs)
        out += filled
    return "\n".join(out)


def fill(lines: list[str], i: int, limit: int, lang: str, docs: set[int]):
    """The lines filling the paragraph at row `i`, and the row after it.

    A line that is not prose comes back as it is.
    """
    line = lines[i]
    chunk = CHUNK.match(line) if lang == "py" else None
    if chunk:
        indent = chunk.group(1)
        joined = chunk.group(2)
        j = i + 1
        while j < len(lines):
            nxt = CHUNK.match(lines[j])
            if not nxt or nxt.group(1) != indent:
                break
            joined += nxt.group(2)
            j += 1
        words = re.split(r"(?<= )", joined)
        out = []
        current = ""
        for word in words:
            if current and len(indent) + len(current) + len(word) + 2 > limit:
                out.append(f'{indent}"{current}"')
                current = word
            else:
                current += word
        out.append(f'{indent}"{current}"')
        return out, j
    m = COMMENT.match(line)
    if m and lang in ("c", "py", "hash"):
        prefix = m.group(1)
    elif i in docs:
        prefix = re.match(r"\s*", line).group(0)
    else:
        return [line], i + 1
    body = line[len(prefix) :]
    item = ITEM.match(body)
    follow = prefix + (" " * len(item.group(0)) if item else "")
    j = i + 1
    words = body.split(" ")
    while j < len(lines) and (i in docs) == (j in docs):
        nxt = lines[j]
        if not nxt.startswith(follow) or not nxt[len(follow) :].strip():
            break
        rest = nxt[len(follow) :]
        if STOP.match(rest) or (m and not COMMENT.match(nxt)):
            break
        words += rest.split(" ")
        j += 1
    out = []
    current = prefix
    for word in words:
        if current.strip() and len(current) + 1 + len(word) > limit:
            out.append(current.rstrip())
            current = follow + word
        elif current in (prefix, follow):
            current += word
        else:
            current += " " + word
    out.append(current.rstrip())
    return out, j


def docstring_rows(text: str, lang: str) -> set[int]:
    """The rows inside a triple-quoted string, its opening row excepted."""
    rows = set()
    for kind, a, b in lex(text, lang):
        if kind != "string" or not re.match(
            r"[rRbBuUfF]*(\"\"\"|\'\'\')", text[a:b]
        ):
            continue
        first = text.count("\n", 0, a)
        last = text.count("\n", 0, b)
        rows.update(range(first + 1, last))
    return rows


# Files


def tracked(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True
    ).stdout.decode()
    return [p for p in out.split("\0") if p]


def move(root: Path, mapping: Mapping, files: list[str], git: bool):
    """Moves files and directories; returns the file list after the moves."""
    for m in mapping.moves:
        if m.source in files:
            pairs = [(m.source, m.target)]
        else:
            prefix = m.source.rstrip("/") + "/"
            target = m.target.rstrip("/") + "/"
            pairs = [
                (f, target + f[len(prefix) :])
                for f in files
                if f.startswith(prefix)
            ]
        for old, new in pairs:
            (root / new).parent.mkdir(parents=True, exist_ok=True)
            if git:
                subprocess.run(["git", "mv", old, new], cwd=root, check=True)
            else:
                os.replace(root / old, root / new)
            m.moved.append((old, new))
        moved = dict(pairs)
        files = sorted(moved.get(f, f) for f in files)
    return files


FORMATTERS = {
    ".rs": lambda root, path: ["rustfmt", "--edition", "2024"],
    ".py": lambda root, path: [
        os.environ.get("RUFF")
        or (
            str(root / ".venv/bin/ruff")
            if (root / ".venv/bin/ruff").exists()
            else "ruff"
        ),
        "format",
        "--stdin-filename",
        path,
        "-",
    ],
}


def formatted(root: Path, path: str, original: str, text: str) -> str:
    """`text` through the project's formatter, if `original` was formatted.

    A file its formatter would change keeps its own layout.
    """
    command = FORMATTERS.get(os.path.splitext(path)[1])
    if command is None:
        return text

    def run_formatter(source: str) -> str | None:
        try:
            done = subprocess.run(
                command(root, path),
                input=source,
                capture_output=True,
                text=True,
                cwd=root,
            )
        except FileNotFoundError:
            return None
        return done.stdout if done.returncode == 0 else None

    if run_formatter(original) != original:
        return text
    return run_formatter(text) or text


def path_pattern(mapping: Mapping):
    """The pattern of every moved path in text, and its replacements."""
    table = {m.source.rstrip("/"): m.target.rstrip("/") for m in mapping.moves}
    if not table:
        return None, table
    alternatives = "|".join(
        re.escape(s) for s in sorted(table, key=len, reverse=True)
    )
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_.\-])(?:{alternatives})(?![A-Za-z0-9_\-])"
    )
    return pattern, table


def run(
    root: Path, mapping: Mapping, check: bool, git: bool, fmt: bool
) -> dict:
    """Applies `mapping` to the tree at `root` (or only reports, `check`)."""
    report: dict = {"changed": [], "moved": []}
    files = tracked(root)
    validate(mapping, files)
    if not check:
        files = move(root, mapping, files, git)
        report["moved"] = [pair for m in mapping.moves for pair in m.moved]
    files += [
        e for e in mapping.extra if (root / e).is_file() and e not in files
    ]
    paths, table = path_pattern(mapping)
    for path in files:
        if any(p.match(path) for p in mapping.exclude):
            continue
        full = root / path
        if full.is_symlink() or not full.is_file():
            continue
        raw = full.read_bytes()
        if b"\0" in raw[:8192]:
            continue
        try:
            text = raw.decode()
        except UnicodeDecodeError:
            continue
        rewriter = FileRewriter(path, mapping, report)
        if not rewriter.active() and (paths is None or not paths.search(text)):
            continue
        new = rewriter.rewrite(text, paths, table)
        if new != text and fmt:
            new = formatted(root, path, text, new)
        if new != text:
            report["changed"].append(path)
            if not check:
                # Written aside and moved in place, so a failed write (a full
                # disk) leaves the file as it was.
                aside = full.with_name(full.name + ".rename-tmp")
                aside.write_text(new)
                shutil.copymode(full, aside)
                os.replace(aside, full)
    entries = mapping.vocab + mapping.renames + mapping.literals
    report["entries"] = {
        e.id: {"hits": e.hits, "files": sorted(e.files)} for e in entries
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=".")
    parser.add_argument("--mapping")
    parser.add_argument("--area", action="append", default=[])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--no-git", action="store_true")
    parser.add_argument("--format", action="store_true")
    parser.add_argument("--report")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.mapping:
        mapping_path = Path(args.mapping)
    else:
        mapping_path = Path(__file__).with_name("names.toml")
    mapping = load(mapping_path, set(args.area))
    report = run(root, mapping, args.check, not args.no_git, args.format)
    if args.report:
        Path(args.report).write_text(
            json.dumps(report, indent=1, ensure_ascii=False) + "\n"
        )
    moved, changed = len(report["moved"]), len(report["changed"])
    print(f"{moved} files moved, {changed} files rewritten")
    absent = [k for k, v in report["entries"].items() if not v["hits"]]
    if absent:
        print(f"{len(absent)} entries matched nothing: {', '.join(absent)}")
    if args.check and report["changed"]:
        for path in report["changed"]:
            print(f"would change {path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
