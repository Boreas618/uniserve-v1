"""Shared Rust core-subset compilation helpers for `tools/verification/`.

Used by bidirectional TLC -> Rust replay drivers (`tlc_drive.py`) and
Rust -> TLC trace generators to build isolated `hlse_core` rlibs and driver
executables against cached Verus (`vstd`) dependencies.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import tool_paths as _tool_paths

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CORE_SRC = REPO / "core" / "src"

# `pub mod NAME;` and `pub use NAME::...;` of `core/src/lib.rs`, one statement per line.
_LIB_MOD = re.compile(r"^pub mod (\w+);$")
_LIB_USE = re.compile(r"^pub use (\w+)::(.*);$")


def find_compatible_verus_deps(explicit: Path | None) -> tuple[Path, Path, Path, Path]:
    """Find a `(deps_dir, vstd, verus_builtin, macros)` triple that rustc accepts.

    The candidates are `explicit`, then the debug dependencies of the workspace's target
    directory (`$CARGO_TARGET_DIR`, by default `target/`), where `cargo build -p vstd` puts them
    when no candidate holds a usable triple.
    """
    target = Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target"))
    candidates = [p for p in (explicit, target / "debug" / "deps") if p is not None]
    if found := _probe_verus_deps(candidates):
        return found
    subprocess.run(
        ["cargo", "build", "-p", "vstd", "--offline"],
        cwd=REPO,
        env=_tool_paths.cargo_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    if found := _probe_verus_deps(candidates):
        return found
    raise RuntimeError(
        "Could not locate compatible compiled vstd/verus_builtin/verus_builtin_macros rlibs "
        f"in {', '.join(map(str, candidates))}; pass --deps-dir."
    )


def _probe_verus_deps(candidates: list[Path]) -> tuple[Path, Path, Path, Path] | None:
    """The first triple of `candidates` with which rustc compiles a `verus!` probe."""
    candidates = [p for p in candidates if p.is_dir()]
    rustc = _tool_paths.find_rustc()
    with tempfile.TemporaryDirectory(prefix="verus-dep-probe-") as tmp:
        probe = Path(tmp) / "probe.rs"
        probe.write_text("use vstd::prelude::*;\nverus! { pub fn f() -> u32 { 1 } }\n")
        for deps in candidates:
            vstds = sorted(
                deps.glob("libvstd-*.rlib"), key=lambda p: p.stat().st_mtime, reverse=True
            )
            builtins = sorted(
                deps.glob("libverus_builtin-*.rlib"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            macros = sorted(
                deps.glob("libverus_builtin_macros-*.so"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not (vstds and builtins and macros):
                continue
            for v in vstds:
                for b in builtins:
                    for m in macros:
                        out = Path(tmp) / "libprobe.rlib"
                        res = subprocess.run(
                            [
                                rustc,
                                "--edition=2024",
                                "-C",
                                "panic=abort",
                                "--crate-type=rlib",
                                "--crate-name=probe",
                                "-L",
                                f"dependency={deps}",
                                "--extern",
                                f"vstd={v}",
                                "--extern",
                                f"verus_builtin={b}",
                                "--extern",
                                f"verus_builtin_macros={m}",
                                str(probe),
                                "-o",
                                str(out),
                            ],
                            capture_output=True,
                            text=True,
                        )
                        if res.returncode == 0:
                            return deps, v, b, m
    return None


def crate_paths(text: str, crate: str = "crate") -> set[str]:
    """The first segments of every path below `crate` in Rust source `text`, groups included.

    `crate::a::X`, `crate::{b, c::Y}` and, with `crate="hlse_core"`, the same paths of a
    program that links the core all name their first segments (`a`, `b`, `c`).
    """
    names = set(re.findall(rf"\b{crate}::(\w+)", text))
    for group in re.finditer(rf"\b{crate}::\{{", text):
        depth, item = 1, True
        for token in re.finditer(r"[{},]|\w+", text[group.end() :]):
            word = token.group()
            if word == "{":
                depth += 1
            elif word == "}":
                depth -= 1
                if depth == 0:
                    break
            elif word == ",":
                item = depth == 1
            elif item:
                names.add(word)
                item = False
    return names


def core_modules(roots: tuple[str, ...]) -> list[str]:
    """The top-level modules of `core/src/` that `roots` reach, in the order lib.rs declares them.

    A module's files are `core/src/NAME.rs` and every file below `core/src/NAME/`; a module
    reaches each module one of its files names by a `crate::` path, directly or through a name
    lib.rs re-exports from it (`crate::Machine` reaches `machine`).
    """
    declared: list[str] = []
    exported: dict[str, str] = {}
    for line in (CORE_SRC / "lib.rs").read_text().splitlines():
        if m := _LIB_MOD.match(line):
            declared.append(m.group(1))
        elif m := _LIB_USE.match(line):
            for name in re.findall(r"\w+", m.group(2)):
                exported[name] = m.group(1)

    reached: set[str] = set()
    pending: list[str] = []
    for root in roots:
        module = root if root in declared else exported.get(root)
        if module is None:
            raise ValueError(f"core/src/lib.rs declares or re-exports no {root!r}")
        pending.append(module)
    while pending:
        module = pending.pop()
        if module in reached:
            continue
        reached.add(module)
        files = [CORE_SRC / f"{module}.rs", *sorted((CORE_SRC / module).rglob("*.rs"))]
        for file in files:
            if not file.is_file():
                continue
            for name in crate_paths(file.read_text()):
                target = name if name in declared else exported.get(name)
                if target is not None and target not in reached:
                    pending.append(target)
    return [module for module in declared if module in reached]


def copy_core_subset(roots: tuple[str, ...], dest_src: Path, *programs: str) -> None:
    """Copy into `dest_src` the crate `core/src/` restricted to what a build needs.

    The modules are `roots`, the modules each Rust source of `programs` (a driver
    linking the crate) names by an `hlse_core::` path, and every module these reach
    (`core_modules`); `lib.rs` is the crate's own with the declarations and re-exports of the
    other modules left out.
    """
    used = {name for program in programs for name in crate_paths(program, "hlse_core")}
    modules = core_modules(tuple(roots) + tuple(sorted(used)))
    dest_src.mkdir(parents=True, exist_ok=True)
    for module in modules:
        if (CORE_SRC / f"{module}.rs").is_file():
            shutil.copy2(CORE_SRC / f"{module}.rs", dest_src / f"{module}.rs")
        if (CORE_SRC / module).is_dir():
            shutil.copytree(CORE_SRC / module, dest_src / module)

    kept: list[str] = []
    for line in (CORE_SRC / "lib.rs").read_text().splitlines():
        declared = _LIB_MOD.match(line) or _LIB_USE.match(line)
        if declared and declared.group(1) not in modules:
            # A module's attribute (its `#[cfg(...)]`) goes with it.
            while kept and kept[-1].startswith("#["):
                kept.pop()
            continue
        kept.append(line)
    (dest_src / "lib.rs").write_text("\n".join(kept) + "\n")


def compile_core_rlib(
    src_dir: Path,
    core_rlib: Path,
    deps_tuple: tuple[Path, Path, Path, Path],
    *,
    verification: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Compile an isolated `hlse_core` rlib from `src_dir/lib.rs` against Verus deps."""
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    cmd = [
        _tool_paths.find_rustc(),
        "--edition=2024",
        "-C",
        "panic=abort",
        "--crate-type=rlib",
        "--crate-name=hlse_core",
    ]
    if verification:
        # The verification build: a trace states responses the machine did not hand out.
        cmd += ["--cfg", 'feature="verification"']
    cmd += [
        "-Awarnings",
        "-L",
        f"dependency={deps}",
        "--extern",
        f"vstd={vstd_rlib}",
        "--extern",
        f"verus_builtin={builtin_rlib}",
        "--extern",
        f"verus_builtin_macros={macros_so}",
        str(src_dir / "lib.rs"),
        "-o",
        str(core_rlib),
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def compile_core_bin(
    bin_src: Path,
    bin_out: Path,
    core_rlib: Path,
    deps_tuple: tuple[Path, Path, Path, Path],
    *,
    opt_level: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Compile a standalone TLC replay or trace driver binary against `core_rlib`."""
    deps = deps_tuple[0]
    cmd = [
        _tool_paths.find_rustc(),
        "--edition=2024",
        "-C",
        "panic=abort",
    ]
    if opt_level is not None:
        cmd += ["-C", f"opt-level={opt_level}"]
    cmd += [
        "--crate-type=bin",
        "-Awarnings",
        "-L",
        f"dependency={deps}",
        "-L",
        f"dependency={core_rlib.parent}",
        "--extern",
        f"hlse_core={core_rlib}",
        str(bin_src),
        "-o",
        str(bin_out),
    ]
    return subprocess.run(cmd, capture_output=True, text=True)
