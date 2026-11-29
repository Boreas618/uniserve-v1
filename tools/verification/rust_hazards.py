#!/usr/bin/env python3
"""Rust-side hazard verification runner for `evoserve-core` (and daemon/engine adapters).

For each model, this runner:
1. Copies the shipped Rust source files into a temporary directory (never touching
   the workspace).
2. Compiles and runs the model's Rust safety property harness against the UNMUTATED
   shipped code and asserts every safety invariant PASSES.
3. For every hazard listed in that model's `suite.sh`, verifies the exact target guard
   snippet exists verbatim in the shipped source, applies a surgical 1-guard mutation
   in a fresh temp copy, compiles the mutated crate with the workspace `rustc` against
   the cached `vstd`/`verus_builtin`/`verus_builtin_macros` artifacts, runs the exact
   same safety harness, and asserts it FAILS reporting the exact expected property
   (`VIOLATED:<PropertyName>`).

Usage:
    rust_hazards.py <model> [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import glob
import os
import tool_paths as _tool_paths

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


@dataclasses.dataclass(frozen=True)
class Mutation:
    """One exact textual guard mutation applied to a shipped Rust file."""

    rel_path: str
    old: str
    new: str
    count: int = 1


@dataclasses.dataclass(frozen=True)
class HazardSpec:
    """One Rust-side hazard paired with the TLA+ property regex it must violate."""

    name: str
    expected_prop: str
    mutations: tuple[Mutation, ...]


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    """Rust-side hazard verification spec for one `evoserve-core` model."""

    name: str
    # The top-level modules of `core/src/` the model's Rust code exercises; the crate built for
    # it holds these and every module they reach (`copy_core_subset`).
    roots: tuple[str, ...]
    # Rust safety harness source compiled as an executable linking `evoserve_core`.
    harness_rs: str
    hazards: tuple[HazardSpec, ...]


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
            vstds = sorted(deps.glob("libvstd-*.rlib"), key=lambda p: p.stat().st_mtime, reverse=True)
            builtins = sorted(deps.glob("libverus_builtin-*.rlib"), key=lambda p: p.stat().st_mtime, reverse=True)
            macros = sorted(deps.glob("libverus_builtin_macros-*.so"), key=lambda p: p.stat().st_mtime, reverse=True)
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


CORE_SRC = REPO / "core" / "src"

# `pub mod NAME;` and `pub use NAME::...;` of `core/src/lib.rs`, one statement per line.
_LIB_MOD = re.compile(r"^pub mod (\w+);$")
_LIB_USE = re.compile(r"^pub use (\w+)::(.*);$")


def crate_paths(text: str, crate: str = "crate") -> set[str]:
    """The first segments of every path below `crate` in Rust source `text`, groups included.

    `crate::a::X`, `crate::{b, c::Y}` and, with `crate="evoserve_core"`, the same paths of a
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

    The modules are `roots`, the modules each Rust source of `programs` (a harness or a driver
    linking the crate) names by an `evoserve_core::` path, and every module these reach
    (`core_modules`); `lib.rs` is the crate's own with the declarations and re-exports of the
    other modules left out.
    """
    used = {name for program in programs for name in crate_paths(program, "evoserve_core")}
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


def apply_mutations(root: Path, mutations: tuple[Mutation, ...]) -> None:
    """Apply exact guard mutations inside the temporary copy `root`."""
    for mut in mutations:
        # Map `core/src/<rest>` -> `root/<rest>`.
        prefix = "core/src/"
        if not mut.rel_path.startswith(prefix):
            raise ValueError(f"unsupported mutation path outside core/src/: {mut.rel_path}")
        shipped = REPO / mut.rel_path
        target = root / mut.rel_path[len(prefix) :]
        text = shipped.read_text()
        occurrences = text.count(mut.old)
        if occurrences != mut.count:
            raise AssertionError(
                f"Guard mismatch in shipped {mut.rel_path}: expected {mut.count} occurrence(s) "
                f"of {mut.old!r}, found {occurrences}"
            )
        cur = target.read_text()
        if cur.count(mut.old) != mut.count:
            raise AssertionError(
                f"Guard mismatch in temp {target}: expected {mut.count} occurrence(s) "
                f"of {mut.old!r}, found {cur.count(mut.old)}"
            )
        target.write_text(cur.replace(mut.old, mut.new, mut.count))


def compile_core_rlib(
    src_dir: Path,
    core_rlib: Path,
    deps_tuple: tuple[Path, Path, Path, Path],
    *,
    verification: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Compile an isolated `evoserve_core` rlib from `src_dir/lib.rs` against Verus deps."""
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    cmd = [
        _tool_paths.find_rustc(),
        "--edition=2024",
        "-C",
        "panic=abort",
        "--crate-type=rlib",
        "--crate-name=evoserve_core",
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
    """Compile a standalone harness or TLC replay driver binary against `core_rlib`."""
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
        f"evoserve_core={core_rlib}",
        str(bin_src),
        "-o",
        str(bin_out),
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def build_and_run_case(
    model: ModelSpec,
    hazard: HazardSpec | None,
    deps_tuple: tuple[Path, Path, Path, Path],
) -> tuple[bool, str]:
    """Compile and execute the harness on either baseline (`hazard=None`) or mutated copy."""
    label = "baseline" if hazard is None else f"{model.name} {hazard.name}"
    with tempfile.TemporaryDirectory(prefix=f"rust-haz-{model.name}-") as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        copy_core_subset(model.roots, src_dir, model.harness_rs)
        if hazard is not None:
            try:
                apply_mutations(src_dir, hazard.mutations)
            except Exception as exc:
                return False, f"FAIL  rust-hazard {label}: mutation setup error: {exc}"

        core_rlib = tmp_path / "libevoserve_core.rlib"
        res_lib = compile_core_rlib(src_dir, core_rlib, deps_tuple, verification=True)
        if res_lib.returncode != 0:
            return (
                False,
                f"FAIL  rust-hazard {label}: mutated core compile failed:\n{res_lib.stderr[-1500:]}",
            )

        harness_src = tmp_path / "harness.rs"
        harness_src.write_text(model.harness_rs)
        harness_bin = tmp_path / "harness"
        res_bin = compile_core_bin(harness_src, harness_bin, core_rlib, deps_tuple)
        if res_bin.returncode != 0:
            return (
                False,
                f"FAIL  rust-hazard {label}: harness compile failed:\n{res_bin.stderr[-1500:]}",
            )

        res_run = subprocess.run(
            [str(harness_bin)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        combined = (res_run.stdout + "\n" + res_run.stderr).strip()
        violated = re.findall(r"VIOLATED:([A-Za-z0-9_]+)", combined)

        if hazard is None:
            if res_run.returncode == 0 and not violated:
                return True, f"ok    rust-baseline {model.name}: all safety properties hold"
            return (
                False,
                f"FAIL  rust-baseline {model.name}: expected clean pass, rc={res_run.returncode}, "
                f"violated={violated}, out={combined[-400:]}",
            )

        pat = re.compile(rf"^(?:{hazard.expected_prop})$")
        matched = [v for v in violated if pat.match(v)]
        if res_run.returncode != 0 and matched:
            return True, f"ok    rust-hazard {label}: {matched[0]}"
        return (
            False,
            f"FAIL  rust-hazard {label}: expected violation matching {hazard.expected_prop}, "
            f"got rc={res_run.returncode}, violated={violated}, out={combined[-400:]}",
        )


# ===========================================================================
# Model 1: Registry (`core/src/handles.rs`, `core/src/registry.rs`)
# ===========================================================================

REGISTRY_HARNESS_RS = r"""
use evoserve_core::fault::Fault;
use evoserve_core::handles::{Access, Extent, Handle, Handles};
use evoserve_core::ledger::Term;
use evoserve_core::registry::{Binding, Registry};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

/// Lends `object` whole to `table` with `access` until `term` ends.
fn lend(
    table: &mut Handles<&'static str>,
    object: &'static str,
    access: Access,
    term: Term,
) -> Handle {
    match table.lend("Tensor", object, Extent::whole(), access, term) {
        Ok(handle) => handle,
        Err(fault) => panic!("lend refused: {fault:?}"),
    }
}

fn main() {
    const TENSOR: &str = "Tensor";
    const OP: &str = "Op";
    const LOW: Extent = Extent { offset: 0, length: 4 };
    const HIGH: Extent = Extent { offset: 4, length: 4 };

    // --- R1a: end_call must end handles lent for the call (NoEndCallClean) ---
    {
        let mut h = Handles::new();
        let lent = lend(&mut h, "tmp", Access::Read, Term::Call);
        h.end_call();
        if h.check(lent, TENSOR, Access::Read).is_ok() {
            fail("R1", "handle lent for a call remained valid after end_call");
        }
    }

    // --- R1b: a view of a handle lent for a call ends with its call (DeriveOwned) ---
    {
        let mut h = Handles::new();
        let lent = lend(&mut h, "past", Access::Read, Term::Call);
        let derived = h.derive(lent, "past[..4]", LOW, Access::Read).expect("derive lent");
        h.end_call();
        if h.check(derived, TENSOR, Access::Read).is_ok() {
            fail("R1", "view derived from a handle lent for a call survived end_call");
        }
    }

    // --- R1c: borrow must reject released and nonexistent handles (SkipHandleCheck) ---
    {
        let mut h = Handles::new();
        let mounted = lend(&mut h, "buf", Access::Read, Term::Mount);
        let _ = h.release(mounted);
        if h.borrow(TENSOR, &[(mounted, Access::Read)]).is_ok() {
            fail("R1", "borrow accepted a released handle");
        }
        if h.borrow(TENSOR, &[(999, Access::Read)]).is_ok() {
            fail("R1", "borrow accepted a nonexistent handle");
        }
    }

    // --- R1d: a view names no byte its source does not (DeriveOutOfRange) ---
    {
        let mut h = Handles::new();
        let buf = match h.lend(TENSOR, "buf", LOW, Access::Write, Term::Call) {
            Ok(handle) => handle,
            Err(fault) => panic!("lend refused: {fault:?}"),
        };
        if h.derive(buf, "buf[4..8]", HIGH, Access::Read).is_ok() {
            fail("R1", "derive named bytes outside its source's extent");
        }
    }

    // --- R2a: a read handle must not satisfy a write check (SkipAccessCheck) ---
    {
        let mut h = Handles::new();
        let weight = lend(&mut h, "weight", Access::Read, Term::Mount);
        if h.check(weight, TENSOR, Access::Write).is_ok() {
            fail("R2", "read-only handle permitted write access");
        }
    }

    // --- R2b: borrow must reject aliasing when either argument writes (SkipAliasCheck) ---
    {
        let mut h = Handles::new();
        let present = lend(&mut h, "present", Access::Write, Term::Call);
        if h.borrow(TENSOR, &[(present, Access::Read), (present, Access::Write)]).is_ok() {
            fail("R2", "borrow allowed aliasing write with read");
        }
        if h.borrow(TENSOR, &[(present, Access::Write), (present, Access::Write)]).is_ok() {
            fail("R2", "borrow allowed double write alias");
        }
    }

    // --- R2c: derive must never escalate Read to Write (DeriveEscalate) ---
    {
        let mut h = Handles::new();
        let weight = lend(&mut h, "weight", Access::Read, Term::Mount);
        let view = h.derive(weight, "weight[0..4]", LOW, Access::Write);
        if let Ok(view) = view {
            if h.check(view, TENSOR, Access::Write).is_ok() {
                fail("R2", "derive escalated a Read handle to Write");
            }
        }
    }

    // --- R2d: an object two instances are lent to read is written by neither (DoubleWriteLend) ---
    {
        let mut h1 = Handles::new();
        let mut h2 = Handles::new();
        let a = lend(&mut h1, "shared_weight", Access::Read, Term::Call);
        let b = lend(&mut h2, "shared_weight", Access::Read, Term::Call);
        let w1 = h1.check(a, TENSOR, Access::Write).is_ok();
        let w2 = h2.check(b, TENSOR, Access::Write).is_ok();
        if w1 || w2 {
            fail("R2", "shared read lend granted concurrent Write handle");
        }
    }

    // --- R3: Binding must refuse a second switch while a trial is active (MidStepSwitch) ---
    {
        let mut r0 = Registry::new();
        r0.register(OP, "op", "v0").unwrap();
        r0.seal();
        let mut r1 = Registry::new();
        r1.register(OP, "op", "v1").unwrap();
        r1.seal();
        let mut r2 = Registry::new();
        r2.register(OP, "op", "v2").unwrap();
        r2.seal();

        let mut binding = Binding::new(r0);
        binding.prepare(r1);
        assert!(binding.switch());
        let first_call = *binding.serving().resolve(OP, "op").unwrap();
        // While on trial (kept.is_some()), preparing & attempting a second switch must be refused.
        binding.prepare(r2);
        let switched_again = binding.switch();
        let second_call = *binding.serving().resolve(OP, "op").unwrap();
        if switched_again || first_call != second_call {
            fail("R3", "binding switched serving registry while previous trial remained active");
        }
    }

    // --- R4: After rollback or unregister, removed implementation is never resolved (CallRemoved) ---
    {
        let mut r0 = Registry::new();
        r0.register(OP, "op", "base").unwrap();
        r0.seal();
        let mut r1 = Registry::new();
        r1.register(OP, "op", "trial_buggy").unwrap();
        r1.seal();

        let mut binding = Binding::new(r0);
        binding.prepare(r1);
        assert!(binding.switch());
        let _rolled = binding.rollback();
        if binding.serving().resolve(OP, "op") == Some(&"trial_buggy") {
            fail("R4", "rolled-back implementation was still resolved after rollback");
        }
    }

    // --- R5: Unregister pops only top registration, preserving covered entries (UnregisterWipeAll) ---
    {
        let mut r = Registry::new();
        r.register(OP, "op", "builtin").unwrap();
        r.register(OP, "op", "override1").unwrap();
        r.register(OP, "op/decode", "decode_override").unwrap();
        r.seal();

        assert_eq!(r.unregister(OP, "op"), Some("override1"));
        if r.resolve(OP, "op") != Some(&"builtin") {
            fail("R5_UnregisterFallback", "unregister wiped covered same-path registration");
        }
        assert_eq!(r.unregister(OP, "op/decode"), Some("decode_override"));
        if r.resolve(OP, "op/decode") != Some(&"builtin") {
            fail("R5_UnregisterFallback", "unregister lost parent-path fallback registration");
        }
    }
}
"""

REGISTRY_MODEL = ModelSpec(
    name="registry",
    roots=("registry",),
    harness_rs=REGISTRY_HARNESS_RS,
    hazards=(
        HazardSpec(
            name="NoEndCallClean",
            expected_prop="R1",
            mutations=(
                Mutation(
                    rel_path="core/src/handles.rs",
                    old="""        let mut more = self.lent.len() > 0;
        while more
            invariant
                old(self).wf(),
                self.wf(),""",
                    new="""        let mut more = false;
        while more
            invariant
                old(self).wf(),
                self.wf(),""",
                ),
            ),
        ),
        HazardSpec(
            name="DeriveOwned",
            expected_prop="R1",
            mutations=(
                Mutation(
                    rel_path="core/src/handles.rs",
                    old="self.lend(interface, object, extent, access, term)",
                    new="self.lend(interface, object, extent, access, Term::Mount)",
                ),
            ),
        ),
        HazardSpec(
            name="SkipHandleCheck",
            expected_prop="R1",
            mutations=(
                Mutation(
                    rel_path="core/src/handles.rs",
                    old="""            if let Err(fault) = self.check(handle, interface, access) {
                return Err(fault);
            }""",
                    new="""            let _ = (handle, interface, access);""",
                ),
            ),
        ),
        HazardSpec(
            name="DeriveOutOfRange",
            expected_prop="R1",
            mutations=(
                Mutation(
                    rel_path="core/src/handles.rs",
                    old="if !extent.subset_of(&outer) {",
                    new="if false && !extent.subset_of(&outer) {",
                ),
            ),
        ),
        HazardSpec(
            name="SkipAccessCheck",
            expected_prop="R2",
            mutations=(
                Mutation(
                    rel_path="core/src/handles.rs",
                    old="""        if access_lt(entry.access, access) {
            return Err(Fault::ReadOnly(handle));
        }""",
                    new="""        if false && access_lt(entry.access, access) {
            return Err(Fault::ReadOnly(handle));
        }""",
                    count=1,
                ),
            ),
        ),
        HazardSpec(
            name="SkipAliasCheck",
            expected_prop="R2",
            mutations=(
                Mutation(
                    rel_path="core/src/handles.rs",
                    old="if other == handle && writes {",
                    new="if false && other == handle && writes {",
                ),
            ),
        ),
        HazardSpec(
            name="DoubleWriteLend",
            expected_prop="R2",
            mutations=(
                Mutation(
                    rel_path="core/src/handles.rs",
                    old="""        let entry = Entry {
            object,
            interface,
            extent,
            access,
            term,
            frame: self.depth,""",
                    new="""        let entry = Entry {
            object,
            interface,
            extent,
            access: Access::Write,
            term,
            frame: self.depth,""",
                ),
            ),
        ),
        HazardSpec(
            name="DeriveEscalate",
            expected_prop="R2",
            mutations=(
                Mutation(
                    rel_path="core/src/handles.rs",
                    old="""        if access_lt(held, access) {
            return Err(Fault::ReadOnly(source));
        }""",
                    new="""        if false && access_lt(held, access) {
            return Err(Fault::ReadOnly(source));
        }""",
                ),
            ),
        ),
        HazardSpec(
            name="MidStepSwitch",
            expected_prop="R3|R4",
            mutations=(
                Mutation(
                    rel_path="core/src/registry.rs",
                    old="""        if self.kept.is_some() {
            return false;
        }""",
                    new="""        if false && self.kept.is_some() {
            return false;
        }""",
                ),
            ),
        ),
        HazardSpec(
            name="CallRemoved",
            expected_prop="R4",
            mutations=(
                Mutation(
                    rel_path="core/src/registry.rs",
                    old="""            Some(mut kept) => {
                core::mem::swap(&mut self.serving, &mut kept);
                Some(kept)
            }""",
                    new="""            Some(kept) => {
                Some(kept)
            }""",
                ),
            ),
        ),
        HazardSpec(
            name="UnregisterWipeAll",
            expected_prop="R5_UnregisterFallback",
            mutations=(
                Mutation(
                    rel_path="core/src/registry.rs",
                    old="let stack_empty = self.table[ii].paths[pi].stack.is_empty();",
                    new="self.table[ii].paths[pi].stack.clear(); let stack_empty = true;",
                ),
            ),
        ),
    ),
)


# ===========================================================================
# Model 2: Requests (`core/src/requests.rs`)
# ===========================================================================

REQUESTS_HARNESS_RS = r"""
use std::collections::BTreeMap;
use evoserve_core::machine::{Machine, drain};
use evoserve_core::requests::{Input, Output, RecordState, Requests, Stop, Token};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

/// What Q2 and Q5_EndsOnce compare across one input: each record's tokens and state.
struct Snapshot {
    records: Vec<(u64, Vec<Token>, RecordState)>,
}

fn snapshot(m: &Requests) -> Snapshot {
    Snapshot {
        records: m
            .records()
            .iter()
            .map(|(q, r)| (*q, r.generated.clone(), r.state))
            .collect(),
    }
}

/// Whether the `count`-th generated token (1-based) meets a stop fact (`spec_stop_fact`).
fn meets_stop(stop: &Stop, count: usize, token: Token) -> bool {
    count >= stop.max_tokens as usize
        || (!stop.ignore_eos && stop.eos.contains(&token) && count >= stop.min_tokens as usize)
}

/// Checks Q1-Q5 on the state after one input, Q2 and Q5_EndsOnce against the state before it.
fn check(m: &Requests, before: &Snapshot, ranks: &[u32], seeds: &[(u64, u64)]) {
    for (q, rec) in m.records().iter() {
        if rec.generated.len() != rec.origins.len() {
            fail("Q1_TokenFromCompletedStep", "generated/origins length mismatch");
        }
        for orig in &rec.origins {
            if orig.request != *q {
                fail("Q1_TokenFromCompletedStep", "token origin attributed to another request");
            }
            let rks: Vec<u32> = orig.ranks.iter().copied().collect();
            if rks != ranks {
                fail("Q1_TokenFromCompletedStep", "token committed without every rank finishing its step");
            }
        }
    }
    for (q, generated, _) in &before.records {
        if let Some(rec) = m.get(*q) {
            if rec.generated.len() < generated.len() || rec.generated[..generated.len()] != generated[..] {
                fail("Q2_TokensAppendOnly", "committed tokens were truncated or overwritten");
            }
        }
    }
    for (_, rec) in m.records().iter() {
        if rec.rec_pos > rec.durable_pos || rec.rec_pos > rec.total_len() {
            fail("Q3_PositionCommitted", "rec_pos exceeds durable_pos or the record's length");
        }
        if rec.mounted {
            if rec.rec_pos > rec.ctx_committed || rec.ctx_committed > rec.durable_pos {
                fail("Q3_PositionCommitted", "ctx_committed outside [rec_pos, durable_pos]");
            }
            let head_pending = rec.steps.first().map_or(true, |s| !s.context_committed);
            if head_pending && rec.rec_pos != rec.ctx_committed {
                fail("Q3_PositionCommitted", "context ahead of the record with no committed oldest step");
            }
        }
    }
    for (q, exp_seed) in seeds {
        if let Some(rec) = m.get(*q) {
            if rec.state == RecordState::Running {
                if rec.seed != *exp_seed {
                    fail("Q4_ResumableAfterLoss", "running request lost its RNG seed");
                }
                if !m.engine_alive() && (rec.mounted || !rec.steps.is_empty()) {
                    fail("Q4_ResumableAfterLoss", "volatile mount or step survived LoseEngine");
                }
            }
        }
    }
    for (_, rec) in m.records().iter() {
        if rec.state == RecordState::Running
            && rec.generated.iter().enumerate().any(|(i, &t)| meets_stop(&rec.stop, i + 1, t))
        {
            fail("Q5_RunningMeetsNoStop", "running record holds a token that meets a stop fact");
        }
    }
    for (q, _, state) in &before.records {
        match m.get(*q) {
            Some(rec) if *state == RecordState::Done && rec.state != RecordState::Done => {
                fail("Q5_EndsOnce", "an ended record runs again")
            }
            None if *state != RecordState::Done => fail("Q5_EndsOnce", "a running record was forgotten"),
            _ => {}
        }
    }
    if let Err(err) = m.check() {
        for prop in ["Q1_TokenFromCompletedStep", "Q2_TokensAppendOnly", "Q3_PositionCommitted", "Q5_RunningMeetsNoStop"] {
            // `check` names the properties a violation breaks, e.g. "(Q1/Q3)".
            if err.contains(&prop[..2]) {
                fail(prop, &err);
            }
        }
        fail("Q4_ResumableAfterLoss", &err);
    }
}

struct Run {
    m: Requests,
    ranks: Vec<u32>,
    seeds: Vec<(u64, u64)>,
}

impl Run {
    /// Takes one input, checks Q1-Q5 and returns whether it was refused.
    fn take(&mut self, input: Input) -> bool {
        let before = snapshot(&self.m);
        self.m.take(input);
        let outs = drain(&mut self.m);
        check(&self.m, &before, &self.ranks, &self.seeds);
        matches!(outs.as_slice(), [Output::Rejected { .. }])
    }

    /// Takes an input the design refuses; a hazard that accepts it is caught by the checks.
    fn refused(&mut self, input: Input) {
        let _ = self.take(input);
    }

    fn accepted(&mut self, input: Input) {
        if self.take(input) {
            println!("BASELINE: an input the design accepts was refused");
            std::process::exit(2);
        }
    }

    fn finish(&mut self, request: u64) {
        for rank in self.ranks.clone() {
            self.accepted(Input::RankFinish { request, rank });
        }
    }

    fn record(&mut self, request: u64, tokens: Vec<Token>) {
        self.accepted(Input::RecordCommitTokens { request, tokens, named_outputs: BTreeMap::new() });
    }
}

fn open() -> Stop {
    Stop { max_tokens: 64, min_tokens: 0, eos: Vec::new(), ignore_eos: false }
}

fn main() {
    let ranks = vec![0u32, 1u32];
    let mut run = Run { m: Requests::new(ranks.clone(), 2), ranks, seeds: vec![(1, 77), (2, 88)] };
    let eos = Stop { max_tokens: 8, min_tokens: 0, eos: vec![99], ignore_eos: false };

    run.accepted(Input::Admit { request: 1, prompt: vec![10, 11], seed: 77, stop: eos });
    run.accepted(Input::Admit { request: 2, prompt: vec![20], seed: 88, stop: open() });
    run.accepted(Input::Mount { request: 1 });
    run.accepted(Input::Mount { request: 2 });

    // UnlaunchedToken: a token for request 2, which has no step in flight.
    run.refused(Input::RecordCommitTokens { request: 2, tokens: vec![5], named_outputs: BTreeMap::new() });

    // PartialRankCommit: rank 1 has not finished request 1's step.
    run.accepted(Input::Launch { request: 1, bound: 2 });
    run.accepted(Input::RankFinish { request: 1, rank: 0 });
    run.refused(Input::ContextCommit { request: 1, committed: 2 });
    run.refused(Input::RecordCommitTokens { request: 1, tokens: vec![7], named_outputs: BTreeMap::new() });
    run.accepted(Input::RankFinish { request: 1, rank: 1 });

    // CommitOutOfOrder: two finished steps in flight; the oldest commits first.
    run.accepted(Input::Launch { request: 1, bound: 1 });
    run.finish(1);
    run.accepted(Input::ContextCommit { request: 1, committed: 1 });
    run.accepted(Input::ContextCommit { request: 1, committed: 1 });
    run.record(1, vec![]);
    run.record(1, vec![7]);

    // WrongRequestToken, OverwriteToken: two sampled tokens in one commit.
    run.accepted(Input::Launch { request: 1, bound: 2 });
    run.finish(1);
    run.accepted(Input::ContextCommit { request: 1, committed: 2 });
    run.record(1, vec![8, 9]);

    // IgnoreStop: the first of two sampled tokens is an end-of-sequence token.
    run.accepted(Input::Launch { request: 1, bound: 2 });
    run.finish(1);
    run.accepted(Input::ContextCommit { request: 1, committed: 2 });
    run.record(1, vec![99, 12]);

    // ForgetRunning: request 2 runs.
    run.refused(Input::Forget { request: 2 });

    // PreemptKeepsPos: request 2 reached position 1 before its preemption.
    run.accepted(Input::Launch { request: 2, bound: 1 });
    run.finish(2);
    run.accepted(Input::ContextCommit { request: 2, committed: 1 });
    run.record(2, vec![21]);
    run.accepted(Input::Preempt { request: 2 });
    run.accepted(Input::Mount { request: 2 });

    // LoseDropsBlocks: request 2 committed positions 0 and 1 before its steps are lost.
    run.accepted(Input::Launch { request: 2, bound: 2 });
    run.finish(2);
    run.accepted(Input::ContextCommit { request: 2, committed: 2 });
    run.record(2, vec![22]);
    run.accepted(Input::Lose { request: 2 });
    run.accepted(Input::Mount { request: 2 });

    // DropSeedOnLoss, DropBlocksOnLoss, KeepStepOnLoss, TruncateTokensOnLoss: the engine is lost
    // with a step of request 2 in flight.
    run.accepted(Input::Launch { request: 2, bound: 1 });
    run.accepted(Input::RankFinish { request: 2, rank: 0 });
    run.accepted(Input::LoseEngine);
    run.accepted(Input::RestartEngine);
    run.accepted(Input::Mount { request: 2 });
    run.accepted(Input::Launch { request: 2, bound: 1 });
    run.finish(2);
    run.accepted(Input::ContextCommit { request: 2, committed: 1 });
    run.accepted(Input::RecordFinish { request: 2, named_outputs: BTreeMap::new() });
    run.accepted(Input::Forget { request: 2 });
    run.accepted(Input::Forget { request: 1 });
}
"""

GUARD_COMMIT_TOKENS = """            || self.records.entries[pos].1.steps.is_empty()
            || !self.records.entries[pos].1.steps[0].context_committed
        {
            self.reject("head step is not context-committed");"""

LOSE_ENGINE_CLEAR = """            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;
            self.records.entries[i].1.steps = Vec::new();"""


def _requests(old: str, new: str, count: int = 1) -> Mutation:
    return Mutation(rel_path="core/src/requests.rs", old=old, new=new, count=count)


REQUESTS_MODEL = ModelSpec(
    name="requests",
    roots=("requests",),
    harness_rs=REQUESTS_HARNESS_RS,
    hazards=(
        HazardSpec(
            name="PartialRankCommit",
            expected_prop="Q1_TokenFromCompletedStep",
            mutations=(
                _requests(
                    "if !all_ranks_done || committed > step_bound {",
                    "if committed > step_bound {",
                ),
            ),
        ),
        HazardSpec(
            name="UnlaunchedToken",
            expected_prop="Q1_TokenFromCompletedStep",
            mutations=(
                _requests(
                    GUARD_COMMIT_TOKENS,
                    """        {
            self.reject("not running and mounted");
            return;
        }
        if self.records.entries[pos].1.steps.is_empty() {
            self.records.entries[pos].1.steps.push(ActiveStep {
                engine_gen: self.engine_gen,
                bound: 1,
                ranks_done: RankSet::new(),
                context_committed: true,
                committed: 1,
            });
            self.records.entries[pos].1.ctx_committed += 1;
        }
        if !self.records.entries[pos].1.steps[0].context_committed {
            self.reject("head step is not context-committed");""",
                ),
            ),
        ),
        HazardSpec(
            name="WrongRequestToken",
            expected_prop="Q1_TokenFromCompletedStep",
            mutations=(
                _requests(
                    """                engine_gen: step.engine_gen,
                request,
                ranks: ranks_copy,""",
                    """                engine_gen: step.engine_gen,
                request: request.wrapping_add(1),
                ranks: ranks_copy,""",
                ),
            ),
        ),
        HazardSpec(
            name="OverwriteToken",
            expected_prop="Q2_TokensAppendOnly",
            mutations=(
                _requests(
                    "self.records.entries[pos].1.generated.push(tok);",
                    """if !self.records.entries[pos].1.generated.is_empty() {
                self.records.entries[pos].1.generated[0] = tok;
            }
            self.records.entries[pos].1.generated.push(tok);""",
                ),
            ),
        ),
        HazardSpec(
            name="RecordBeforeContext",
            expected_prop="Q1_TokenFromCompletedStep|Q3_PositionCommitted",
            mutations=(
                _requests(
                    GUARD_COMMIT_TOKENS,
                    """            || self.records.entries[pos].1.steps.is_empty()
        {
            self.reject("head step is not context-committed");""",
                ),
                _requests(
                    "let head_committed = self.records.entries[pos].1.steps[0].committed;",
                    """let head_committed = if self.records.entries[pos].1.steps[0].context_committed {
            self.records.entries[pos].1.steps[0].committed
        } else {
            self.records.entries[pos].1.steps[0].bound
        };""",
                    count=2,
                ),
            ),
        ),
        HazardSpec(
            name="DropSeedOnLoss",
            expected_prop="Q4_ResumableAfterLoss",
            mutations=(
                _requests(LOSE_ENGINE_CLEAR, LOSE_ENGINE_CLEAR + "\n            self.records.entries[i].1.seed = 0;"),
            ),
        ),
        HazardSpec(
            name="DropBlocksOnLoss",
            expected_prop="Q3_PositionCommitted|Q4_ResumableAfterLoss",
            mutations=(
                _requests(
                    LOSE_ENGINE_CLEAR,
                    LOSE_ENGINE_CLEAR + "\n            self.records.entries[i].1.durable_pos = 0;",
                ),
            ),
        ),
        HazardSpec(
            name="KeepStepOnLoss",
            expected_prop="Q4_ResumableAfterLoss",
            mutations=(
                _requests(
                    LOSE_ENGINE_CLEAR,
                    """            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;""",
                ),
            ),
        ),
        HazardSpec(
            name="TruncateTokensOnLoss",
            expected_prop="Q2_TokensAppendOnly|Q4_ResumableAfterLoss",
            mutations=(
                _requests(
                    LOSE_ENGINE_CLEAR,
                    LOSE_ENGINE_CLEAR
                    + """
            self.records.entries[i].1.generated.clear();
            self.records.entries[i].1.origins.clear();""",
                ),
            ),
        ),
        HazardSpec(
            name="IgnoreStop",
            expected_prop="Q5_RunningMeetsNoStop",
            mutations=(
                _requests(
                    "let first = Self::first_stop(&self.records.entries[pos].1.stop, generated_len, &tokens);",
                    "let first: Option<usize> = None;",
                ),
            ),
        ),
        HazardSpec(
            name="ForgetRunning",
            expected_prop="Q5_EndsOnce",
            mutations=(
                _requests(
                    "if !matches!(self.records.entries[pos].1.state, RecordState::Done) {",
                    "if false {",
                ),
            ),
        ),
        HazardSpec(
            name="PreemptKeepsPos",
            expected_prop="Q3_PositionCommitted",
            mutations=(
                _requests("        self.records.entries[pos].1.rec_pos = 0;\n", ""),
            ),
        ),
        HazardSpec(
            name="LoseDropsBlocks",
            expected_prop="Q3_PositionCommitted",
            mutations=(
                _requests(
                    "self.emit(Output::Lost { request, pos: rec_pos });",
                    """self.records.entries[pos].1.durable_pos = 0;
        self.emit(Output::Lost { request, pos: rec_pos });""",
                ),
            ),
        ),
        HazardSpec(
            name="CommitOutOfOrder",
            expected_prop="Q3_PositionCommitted",
            mutations=(
                _requests(
                    """            if !self.records.entries[pos].1.steps[i].context_committed {
                target = i;
                break;
            }""",
                    """            if !self.records.entries[pos].1.steps[i].context_committed {
                target = i;
            }""",
                ),
            ),
        ),
    ),
)

MODELS: dict[str, ModelSpec] = {
    "registry": REGISTRY_MODEL,
    "requests": REQUESTS_MODEL,
}


def run_model(model: ModelSpec, deps_tuple: tuple[Path, Path, Path, Path], workers: int) -> int:
    ok_base, msg_base = build_and_run_case(model, None, deps_tuple)
    print(msg_base)
    if not ok_base:
        return 1

    all_ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(build_and_run_case, model, haz, deps_tuple)
            for haz in model.hazards
        ]
        for fut in futs:
            ok, msg = fut.result()
            print(msg)
            if not ok:
                all_ok = False
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Rust-side hazard checks for evoserve-core models.")
    ap.add_argument("model", choices=sorted(MODELS.keys()) + ["all"])
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    deps_tuple = find_compatible_verus_deps(args.deps_dir)
    selected = list(MODELS.values()) if args.model == "all" else [MODELS[args.model]]
    rc = 0
    for m in selected:
        if run_model(m, deps_tuple, args.workers) != 0:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
