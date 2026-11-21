#!/usr/bin/env python3
"""Count source lines by verification mode and by part of the trusted base.

Two reports, both printed as JSON (and written to `--out` when given):

`core_modes`: every non-test line of `core/src/` by verification mode, as
Verus's own `line_count` tool (verus-lang/verus `source/tools/line_count`,
built from the Verus release in use) classifies lines inside `verus!`:
`trusted` (assumptions and external items), `spec`, `proof`, `exec`,
`proof,exec`, `definitions`, `directives`, `comment`, `layout`. `line_count`
leaves code outside `verus!` unaccounted; it is counted here as `unverified`
(executable lines of the core that the proof does not cover). `proof_to_exec`
is (spec + proof) / (exec + proof,exec).

`parts`: the parts of the trusted base named in `specs/ownership.md` §4.10,
each as non-test code lines (comments and blank lines excluded): the core,
split by mode; the backend crates (the workspace members whose manifests do not
take the workspace lint `unsafe_code = "forbid"`); the code that generates the
WebAssembly proxies (`sdk/evoserve/macros`); wasmtime (every crate of the
bytecodealliance/wasmtime project in `registry`'s dependency closure, from the
cargo registry); and the GPU kernel sources (`packages/**/kernels/`,
`backends/compile/python/{kernels,include}`). Untrusted parts are counted the
same way so that each part's share of the system is reported: plugins
(`packages/` minus kernel sources), interfaces (`sdk/` minus the macros) and
the remaining non-backend crates. The Rust and Verus toolchains and the GPU
driver are trusted but are not source in this repository and are not counted.
Tests are excluded throughout: `tests/` directories, `tests.rs` files, and
items under `#[cfg(test)]`.

Usage, from the repository root:
`python3 tools/verification/line_count.py --line-count PATH [--out PATH]`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Token:
    text: str
    line: int
    kind: str  # "ident", "punct", "literal", "lifetime"


@dataclass
class Lexed:
    tokens: list[Token]
    comment_lines: set[int]
    line_count: int


def lex(source: str) -> Lexed:
    """Split Rust source into tokens; record the lines comments occupy."""
    tokens: list[Token] = []
    comments: set[int] = set()
    i, line, n = 0, 1, len(source)

    while i < n:
        c = source[i]

        if c == "\n":
            line += 1
            i += 1
            continue

        if c.isspace():
            i += 1
            continue

        if source.startswith("//", i):
            end = source.find("\n", i)
            end = n if end < 0 else end
            comments.add(line)
            i = end
            continue

        if source.startswith("/*", i):
            # Block comments nest in Rust.
            depth, j = 1, i + 2
            comments.add(line)
            while j < n and depth:
                if source.startswith("/*", j):
                    depth += 1
                    j += 2
                elif source.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    if source[j] == "\n":
                        line += 1
                        comments.add(line)
                    j += 1
            i = j
            continue

        raw = re.match(r'(b?r)(#*)"', source[i:])
        if raw:
            hashes = raw.group(2)
            start_line = line
            j = i + raw.end()
            close = '"' + hashes
            end = source.find(close, j)
            end = n if end < 0 else end + len(close)
            line += source.count("\n", i, end)
            tokens.append(Token('""', start_line, "literal"))
            i = end
            continue

        if c == '"' or (c == "b" and i + 1 < n and source[i + 1] == '"'):
            start_line = line
            j = i + (2 if c == "b" else 1)
            while j < n and source[j] != '"':
                if source[j] == "\\":
                    j += 1
                j += 1
            line += source.count("\n", i, j + 1)
            tokens.append(Token('""', start_line, "literal"))
            i = j + 1
            continue

        if c == "'":
            # A char literal ('a', '\n', '\u{..}') or a lifetime ('a, 's).
            char = re.match(r"'(\\u\{[0-9a-fA-F]+\}|\\.|[^\\'])'", source[i:])
            if char:
                tokens.append(Token("''", line, "literal"))
                i += char.end()
                continue
            life = re.match(r"'[A-Za-z_][A-Za-z0-9_]*", source[i:])
            if life:
                tokens.append(Token(life.group(0), line, "lifetime"))
                i += life.end()
                continue

        ident = re.match(r"[A-Za-z_][A-Za-z0-9_]*", source[i:])
        if ident:
            tokens.append(Token(ident.group(0), line, "ident"))
            i += ident.end()
            continue

        number = re.match(
            r"[0-9][0-9A-Za-z_]*(\.[0-9][0-9A-Za-z_]*)?", source[i:]
        )
        if number:
            tokens.append(Token(number.group(0), line, "literal"))
            i += number.end()
            continue

        tokens.append(Token(c, line, "punct"))
        i += 1

    return Lexed(tokens, comments, line)


OPEN = {"{": "}", "(": ")", "[": "]"}


def matching(tokens: list[Token], start: int) -> int:
    """The index of the delimiter closing the one at `start`."""
    depth = 0
    for j in range(start, len(tokens)):
        t = tokens[j].text
        if t in OPEN:
            depth += 1
        elif t in ("}", ")", "]"):
            depth -= 1
            if depth == 0:
                return j
    return len(tokens) - 1


def test_ranges(tokens: list[Token]) -> list[tuple[int, int]]:
    """Token ranges of `#[cfg(test)]` items, attribute through item end."""
    ranges = []
    i = 0
    while i < len(tokens):
        if (
            tokens[i].text == "#"
            and i + 1 < len(tokens)
            and tokens[i + 1].text == "["
        ):
            close = matching(tokens, i + 1)
            inner = " ".join(t.text for t in tokens[i + 2 : close])
            if re.fullmatch(r"cfg \( test \)", inner):
                # The item runs to its body's closing brace or to its `;`.
                j = close + 1
                while j < len(tokens) and tokens[j].text not in ("{", ";"):
                    if tokens[j].text in ("(", "["):
                        j = matching(tokens, j)
                    j += 1
                end = (
                    matching(tokens, j)
                    if j < len(tokens) and tokens[j].text == "{"
                    else j
                )
                ranges.append((i, end))
                i = end + 1
                continue
        i += 1
    return ranges


def verus_ranges(tokens: list[Token]) -> list[tuple[int, int]]:
    """Token ranges of `verus! { .. }`, from `verus` to the closing brace."""
    ranges = []
    i = 0
    while i + 2 < len(tokens):
        if (
            tokens[i].text == "verus"
            and tokens[i + 1].text == "!"
            and tokens[i + 2].text in OPEN
        ):
            end = matching(tokens, i + 2)
            ranges.append((i, end))
            i = end + 1
            continue
        i += 1
    return ranges


def unverified_lines(path: Path) -> int:
    """Code lines of a core file outside `verus!` and `#[cfg(test)]` items."""
    lexed = lex(path.read_text(errors="replace"))
    excluded: set[int] = set()
    for a, b in test_ranges(lexed.tokens) + verus_ranges(lexed.tokens):
        excluded.update(range(a, b + 1))
    verus_lines: set[int] = set()
    for a, b in verus_ranges(lexed.tokens):
        verus_lines.update(
            range(lexed.tokens[a].line, lexed.tokens[b].line + 1)
        )
    return len(
        {t.line for i, t in enumerate(lexed.tokens) if i not in excluded}
        - verus_lines
    )


def code_lines(path: Path) -> int:
    """Non-test, non-comment, non-blank lines of one Rust file."""
    lexed = lex(path.read_text(errors="replace"))
    skipped: set[int] = set()
    for a, b in test_ranges(lexed.tokens):
        skipped.update(range(lexed.tokens[a].line, lexed.tokens[b].line + 1))
    lines = {t.line for t in lexed.tokens} - skipped
    return len(lines)


def plain_lines(path: Path) -> int:
    """Non-blank, non-comment lines of a C, C++, CUDA or Python source."""
    count = 0
    in_block = False
    python = path.suffix == ".py"
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if python:
            if line.startswith("#"):
                continue
        else:
            if in_block:
                if "*/" in line:
                    in_block = False
                continue
            if line.startswith("//"):
                continue
            if line.startswith("/*"):
                in_block = "*/" not in line
                continue
        count += 1
    return count


def is_test_path(path: Path) -> bool:
    parts = path.relative_to(ROOT).parts
    return (
        "tests" in parts
        or path.name == "tests.rs"
        or "target" in parts
        or "benches" in parts
    )


def test_modules(directory: Path) -> set[Path]:
    """Module files in `directory` declared under a test-only `#[cfg]`."""
    excluded: set[Path] = set()
    pattern = re.compile(
        r"#\[cfg\((test|any\(test,[^)]*\))\)\]\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;"
    )
    for path in directory.rglob("*.rs"):
        for match in pattern.finditer(path.read_text(errors="replace")):
            name = match.group(2)
            base = (
                path.parent
                if path.name in ("lib.rs", "mod.rs", "main.rs")
                else path.parent / path.stem
            )
            for candidate in (base / f"{name}.rs", base / name / "mod.rs"):
                if candidate.exists():
                    excluded.add(candidate)
            if (base / name).is_dir():
                excluded.update((base / name).rglob("*.rs"))
    return excluded


def rust_files(directory: Path) -> list[Path]:
    excluded = test_modules(directory)
    return sorted(
        p
        for p in directory.rglob("*.rs")
        if not is_test_path(p) and p not in excluded
    )


def core_modes(line_count: Path) -> dict[str, object]:
    """Modes of the core's non-test lines.

    Verus's `line_count` classifies lines inside `verus!`; code lines outside
    it are added as `unverified`.
    """
    files = rust_files(ROOT / "core" / "src")
    report = json.loads(
        subprocess.run(
            [str(line_count), "--json", *map(str, files)],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    # `line_count` reports lines outside `verus!` as unaccounted (""); they
    # are replaced by the code lines among them, executable but not verified.
    totals = {
        mode: value for mode, value in report["total"].items() if mode != ""
    }
    unverified = {str(p.relative_to(ROOT)): unverified_lines(p) for p in files}
    totals["unverified"] = sum(unverified.values())
    executable = totals.get("exec", 0) + totals.get("proof,exec", 0)
    proof = totals.get("spec", 0) + totals.get("proof", 0)
    return {
        "tool": "verus-lang/verus source/tools/line_count",
        "total": totals,
        "spec_and_proof": proof,
        "executable_verified": executable,
        "proof_to_exec": round(proof / executable, 2) if executable else None,
        "unverified_by_file": {
            k: v for k, v in sorted(unverified.items()) if v
        },
    }


def workspace_members() -> list[tuple[str, Path, bool]]:
    """(name, directory, is_backend) of each workspace member.

    A backend is a member whose manifest does not forbid `unsafe`.
    """
    metadata = json.loads(
        subprocess.run(
            [
                "cargo",
                "metadata",
                "--format-version",
                "1",
                "--no-deps",
                "--offline",
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    members = []
    for package in metadata["packages"]:
        manifest = Path(package["manifest_path"])
        data = tomllib.loads(manifest.read_text())
        lints = data.get("lints", {})
        inherits = lints.get("workspace") is True
        forbids = inherits or lints.get("rust", {}).get("unsafe_code") in (
            "forbid",
            "deny",
        )
        members.append((package["name"], manifest.parent, not forbids))
    return members


def wasmtime_lines() -> dict[str, object]:
    """Code lines of wasmtime's crates in `registry`'s dependency closure."""
    metadata = json.loads(
        subprocess.run(
            [
                "cargo",
                "metadata",
                "--format-version",
                "1",
                "--offline",
                "--filter-platform",
                "aarch64-unknown-linux-gnu",
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    packages = {p["id"]: p for p in metadata["packages"]}
    nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    start = next(
        p["id"]
        for p in metadata["packages"]
        if p["name"] == "registry" and p["source"] is None
    )
    seen, todo = set(), [start]
    while todo:
        node = todo.pop()
        if node in seen:
            continue
        seen.add(node)
        for dep in nodes[node]["deps"]:
            if any(k["kind"] in (None, "build") for k in dep["dep_kinds"]):
                todo.append(dep["pkg"])
    crates = {}
    for pid in seen:
        package = packages[pid]
        if "bytecodealliance/wasmtime" not in (package.get("repository") or ""):
            continue
        directory = Path(package["manifest_path"]).parent
        crates[f"{package['name']} {package['version']}"] = sum(
            code_lines(p)
            for p in directory.rglob("*.rs")
            if "tests" not in p.relative_to(directory).parts
            and "benches" not in p.relative_to(directory).parts
        )
    return {
        "crates": dict(sorted(crates.items())),
        "lines": sum(crates.values()),
    }


def kernel_sources() -> list[Path]:
    suffixes = {".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp", ".py"}
    roots = [
        p
        for p in (ROOT / "packages").rglob("kernels")
        if p.is_dir() and "target" not in p.parts
    ]
    roots += [
        ROOT / "backends/compile/python/kernels",
        ROOT / "backends/compile/python/include",
    ]
    files = set()
    for root in roots:
        for path in root.rglob("*"):
            if (
                path.suffix in suffixes
                and path.is_file()
                and "tests" not in path.parts
                and "__pycache__" not in path.parts
            ):
                files.add(path)
    return sorted(files)


def parts(line_count: Path) -> dict[str, object]:
    members = workspace_members()
    macros = ROOT / "sdk" / "evoserve" / "macros"
    kernels = kernel_sources()
    kernel_rust = {p for p in kernels if p.suffix == ".rs"}

    backends, others = {}, {}
    interfaces, plugins = 0, 0
    proxies = (
        sum(code_lines(p) for p in rust_files(macros)) if macros.exists() else 0
    )
    for name, directory, is_backend in members:
        relative = directory.relative_to(ROOT)
        if relative == Path("core") or directory == macros:
            continue
        if relative.parts[0] in ("tests", "specs", "refs"):
            continue
        lines = sum(
            code_lines(p) for p in rust_files(directory) if p not in kernel_rust
        )
        if is_backend:
            backends[name] = lines
        elif relative.parts[0] == "packages":
            plugins += lines
        elif relative.parts[0] == "sdk":
            interfaces += lines
        else:
            others[name] = lines

    core = core_modes(line_count)
    verified = sum(
        v
        for k, v in core["total"].items()
        if k not in ("comment", "layout", "unverified")
    )
    kernel_lines = sum(plain_lines(p) for p in kernels)
    wasmtime = wasmtime_lines()

    own = {
        "core (verified, inside verus!)": verified,
        "core (outside verus!)": core["total"]["unverified"],
        "generated proxies (sdk/evoserve/macros)": proxies,
        "backend crates": sum(backends.values()),
        "GPU kernel sources": kernel_lines,
        "plugins (packages/, without kernel sources)": plugins,
        "interfaces (sdk/, without macros)": interfaces,
        "other crates (process wiring, tools)": sum(others.values()),
    }
    trusted = (
        "core (verified, inside verus!)",
        "core (outside verus!)",
        "generated proxies (sdk/evoserve/macros)",
        "backend crates",
        "GPU kernel sources",
    )
    system = sum(own.values())
    table = {
        part: {
            "lines": lines,
            "trusted": part in trusted,
            "share": round(lines / system, 4),
        }
        for part, lines in own.items()
    }
    return {
        "system_lines": system,
        "trusted_lines": sum(own[p] for p in trusted),
        "trusted_share": round(sum(own[p] for p in trusted) / system, 4),
        "parts": table,
        "backend_crates": dict(sorted(backends.items(), key=lambda kv: -kv[1])),
        "other_crates": dict(sorted(others.items(), key=lambda kv: -kv[1])),
        "external_trusted": {
            "wasmtime": wasmtime,
            "not counted": [
                "Rust toolchain",
                "Verus toolchain (verifier, Z3)",
                "GPU driver and CUDA runtime",
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write the JSON report here")
    parser.add_argument(
        "--line-count",
        type=Path,
        required=True,
        help="Verus's line_count binary, built from source/tools/line_count"
        " of the Verus release in use",
    )
    parser.add_argument(
        "--modes-only", action="store_true", help="report core/src modes only"
    )
    args = parser.parse_args()

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    report: dict[str, object] = {
        "commit": commit,
        "core_modes": core_modes(args.line_count),
    }
    if not args.modes_only:
        report["parts"] = parts(args.line_count)

    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    summary = {k: v for k, v in report.items() if k != "core_modes"}
    summary["core_modes"] = {
        k: v
        for k, v in report["core_modes"].items()
        if k != "unverified_by_file"
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
