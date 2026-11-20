#!/usr/bin/env python3
"""Rust-side hazard verification runner for `uniserve-core` (and daemon/engine adapters).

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
    """Rust-side hazard verification spec for one `uniserve-core` model."""

    name: str
    # Module filenames under crates/core/src/ needed to compile the minimal lib.rs.
    core_modules: tuple[str, ...]
    # Extra top-level files/dirs under crates/core/src/ (e.g. "updater", "buffer_pool").
    core_dirs: tuple[str, ...]
    # Rust safety harness source compiled as an executable linking `uniserve_core`.
    harness_rs: str
    hazards: tuple[HazardSpec, ...]


def find_verus_deps(explicit: Path | None) -> tuple[Path, Path, Path, Path]:
    """Return `(deps_dir, vstd_rlib, verus_builtin_rlib, verus_macros_so)`."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    for sub in (
        "target/rust-hazards/debug/deps",
        "target/debug/deps",
        "target/verus-sa6/debug/deps",
        "target/verus-sa3/debug/deps",
        "target/trace-align/debug/deps",
    ):
        p = REPO / sub
        if p.is_dir():
            candidates.append(p)

    for deps in candidates:
        vstds = sorted(
            deps.glob("libvstd-*.rlib"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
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
        if vstds and builtins and macros:
            # Prefer a matching pair if multiple hashes exist by testing compile once.
            for v in vstds:
                for b in builtins:
                    return deps, v, b, macros[0]

    # Build once into target/rust-hazards if no pre-built Verus deps exist yet.
    target_dir = REPO / "target" / "rust-hazards"
    env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir))
    env["PATH"] = f"/root/.cargo/bin:{env.get('PATH', '')}"
    subprocess.run(
        ["cargo", "build", "-p", "vstd", "--offline"],
        cwd=REPO,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return find_verus_deps(target_dir / "debug" / "deps")


def find_compatible_verus_deps(explicit: Path | None) -> tuple[Path, Path, Path, Path]:
    """Find a `(deps_dir, vstd, verus_builtin, macros)` triple that rustc accepts."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    for sub in (
        "target/rust-hazards/debug/deps",
        "target/debug/deps",
        "target/verus-sa6/debug/deps",
        "target/verus-sa3/debug/deps",
        "target/trace-align/debug/deps",
    ):
        p = REPO / sub
        if p.is_dir():
            candidates.append(p)

    rustc = "/root/.cargo/bin/rustc" if Path("/root/.cargo/bin/rustc").is_file() else "rustc"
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
    raise RuntimeError(
        "Could not locate compatible compiled vstd/verus_builtin/verus_builtin_macros rlibs. "
        "Run `cargo check -p uniserve-core` first or pass --deps-dir."
    )


def copy_core_subset(model: ModelSpec, dest_src: Path) -> None:
    """Copy the shipped core files for `model` into `dest_src` and synthesize `lib.rs`."""
    core_src = REPO / "crates" / "core" / "src"
    dest_src.mkdir(parents=True, exist_ok=True)
    mods: list[str] = []
    for mod in model.core_modules:
        src_file = core_src / f"{mod}.rs"
        if not src_file.is_file():
            raise FileNotFoundError(f"missing core module {src_file}")
        shutil.copy2(src_file, dest_src / f"{mod}.rs")
        mods.append(mod)
    for d in model.core_dirs:
        src_dir = core_src / d
        if not src_dir.is_dir():
            raise FileNotFoundError(f"missing core dir {src_dir}")
        shutil.copytree(src_dir, dest_src / d)
        mods.append(d)
    lib_lines = [
        "#![allow(dead_code, unused_imports, unused_variables, unused_mut, unreachable_code)]",
        "#![forbid(unsafe_code)]",
        *[f"pub mod {m};" for m in mods],
    ]
    (dest_src / "lib.rs").write_text("\n".join(lib_lines) + "\n")


def apply_mutations(root: Path, mutations: tuple[Mutation, ...]) -> None:
    """Apply exact guard mutations inside the temporary copy `root`."""
    for mut in mutations:
        # Map `crates/core/src/<rest>` -> `root/<rest>`.
        prefix = "crates/core/src/"
        if not mut.rel_path.startswith(prefix):
            raise ValueError(f"unsupported mutation path outside crates/core/src/: {mut.rel_path}")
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


def build_and_run_case(
    model: ModelSpec,
    hazard: HazardSpec | None,
    deps_tuple: tuple[Path, Path, Path, Path],
) -> tuple[bool, str]:
    """Compile and execute the harness on either baseline (`hazard=None`) or mutated copy."""
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    rustc = "/root/.cargo/bin/rustc" if Path("/root/.cargo/bin/rustc").is_file() else "rustc"
    label = "baseline" if hazard is None else f"{model.name} {hazard.name}"
    with tempfile.TemporaryDirectory(prefix=f"rust-haz-{model.name}-") as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        copy_core_subset(model, src_dir)
        if hazard is not None:
            try:
                apply_mutations(src_dir, hazard.mutations)
            except Exception as exc:
                return False, f"FAIL  rust-hazard {label}: mutation setup error: {exc}"

        core_rlib = tmp_path / "libuniserve_core.rlib"
        res_lib = subprocess.run(
            [
                rustc,
                "--edition=2024",
                "-C",
                "panic=abort",
                "--crate-type=rlib",
                "--crate-name=uniserve_core",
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
            ],
            capture_output=True,
            text=True,
        )
        if res_lib.returncode != 0:
            return (
                False,
                f"FAIL  rust-hazard {label}: mutated core compile failed:\n{res_lib.stderr[-1500:]}",
            )

        harness_src = tmp_path / "harness.rs"
        harness_src.write_text(model.harness_rs)
        harness_bin = tmp_path / "harness"
        res_bin = subprocess.run(
            [
                rustc,
                "--edition=2024",
                "-C",
                "panic=abort",
                "--crate-type=bin",
                "-Awarnings",
                "-L",
                f"dependency={deps}",
                "-L",
                f"dependency={tmp_path}",
                "--extern",
                f"uniserve_core={core_rlib}",
                str(harness_src),
                "-o",
                str(harness_bin),
            ],
            capture_output=True,
            text=True,
        )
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
# Model 1: Registry (`crates/core/src/handles.rs`, `crates/core/src/registry.rs`)
# ===========================================================================

REGISTRY_HARNESS_RS = r"""
use uniserve_core::fault::Fault;
use uniserve_core::handles::{Access, Handles};
use uniserve_core::registry::{Binding, Registry};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

fn main() {
    const TENSOR: &str = "Tensor";
    const OP: &str = "Op";

    // --- R1a: end_call must revoke lent handles ---
    {
        let mut h = Handles::new();
        let lent = h.lend(TENSOR, "tmp", Access::Read);
        h.end_call();
        if h.check(lent, TENSOR, Access::Read).is_ok() {
            fail("R1", "lent handle remained valid after end_call");
        }
    }

    // --- R1b: derived view of a lent handle must end with its call ---
    {
        let mut h = Handles::new();
        let lent = h.lend(TENSOR, "past", Access::Read);
        let derived = h.derive(lent, "past[..4]").expect("derive lent");
        h.end_call();
        if h.check(derived, TENSOR, Access::Read).is_ok() {
            fail("R1", "derived handle from lent source survived end_call");
        }
    }

    // --- R1c: borrow must reject absent / released handle (SkipHandleCheck) ---
    {
        let mut h = Handles::new();
        let owned = h.adopt(TENSOR, "buf", Access::Read);
        let _ = h.release(owned);
        if h.borrow(TENSOR, &[(owned, Access::Read)]).is_ok() {
            fail("R1", "borrow accepted a released/absent handle");
        }
        if h.borrow(TENSOR, &[(999, Access::Read)]).is_ok() {
            fail("R1", "borrow accepted a nonexistent handle");
        }
    }

    // --- R2a: Read handle must not satisfy Write check (SkipAccessCheck) ---
    {
        let mut h = Handles::new();
        let weight = h.adopt(TENSOR, "weight", Access::Read);
        if h.check(weight, TENSOR, Access::Write).is_ok() {
            fail("R2", "read-only handle permitted write access");
        }
    }

    // --- R2b: borrow must reject aliasing when either arg writes (SkipAliasCheck) ---
    {
        let mut h = Handles::new();
        let present = h.lend(TENSOR, "present", Access::Write);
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
        let weight = h.adopt(TENSOR, "weight", Access::Read);
        let view = h.derive(weight, "weight[0..1]").expect("derive weight");
        if h.check(view, TENSOR, Access::Write).is_ok() {
            fail("R2", "derive escalated Read handle to Write");
        }
    }

    // --- R2d: lending a shared/read-only object to two instances must not grant concurrent Write (DoubleWriteLend) ---
    {
        let mut h1 = Handles::new();
        let mut h2 = Handles::new();
        let a = h1.lend(TENSOR, "shared_weight", Access::Read);
        let b = h2.lend(TENSOR, "shared_weight", Access::Read);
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
    core_modules=("fault", "handles", "registry"),
    core_dirs=(),
    harness_rs=REGISTRY_HARNESS_RS,
    hazards=(
        HazardSpec(
            name="NoEndCallClean",
            expected_prop="R1",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/handles.rs",
                    old="while !self.lent.is_empty()",
                    new="while false",
                ),
            ),
        ),
        HazardSpec(
            name="DeriveOwned",
            expected_prop="R1",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/handles.rs",
                    old="""        let entry = Entry {
            object,
            interface,
            access,
            hold,
        };""",
                    new="""        let entry = Entry {
            object,
            interface,
            access,
            hold: Hold::Owned,
        };""",
                ),
            ),
        ),
        HazardSpec(
            name="SkipHandleCheck",
            expected_prop="R1",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/handles.rs",
                    old="""            if let Err(fault) = self.check(handle, interface, access) {
                return Err(fault);
            }""",
                    new="""            let _ = (handle, interface, access);""",
                ),
            ),
        ),
        HazardSpec(
            name="SkipAccessCheck",
            expected_prop="R2",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/handles.rs",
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
                    rel_path="crates/core/src/handles.rs",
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
                    rel_path="crates/core/src/handles.rs",
                    old="""        let entry = Entry {
            object,
            interface,
            access,
            hold: Hold::Lent,
        };""",
                    new="""        let entry = Entry {
            object,
            interface,
            access: Access::Write,
            hold: Hold::Lent,
        };""",
                ),
            ),
        ),
        HazardSpec(
            name="DeriveEscalate",
            expected_prop="R2",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/handles.rs",
                    old="""        let entry = Entry {
            object,
            interface,
            access,
            hold,
        };""",
                    new="""        let entry = Entry {
            object,
            interface,
            access: Access::Write,
            hold,
        };""",
                ),
            ),
        ),
        HazardSpec(
            name="MidStepSwitch",
            expected_prop="R3|R4",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/registry.rs",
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
                    rel_path="crates/core/src/registry.rs",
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
                    rel_path="crates/core/src/registry.rs",
                    old="let stack_empty = self.table[ii].paths[pi].stack.is_empty();",
                    new="self.table[ii].paths[pi].stack.clear(); let stack_empty = true;",
                ),
            ),
        ),
    ),
)


# ===========================================================================
# Model 2: Requests (`crates/core/src/requests.rs`)
# ===========================================================================

REQUESTS_HARNESS_RS = r"""
use std::collections::BTreeMap;
use uniserve_core::machine::{Machine, drain};
use uniserve_core::requests::{Input, Output, RecordState, Requests};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

fn check_q1_q3_q4(m: &Requests, expected_ranks: &[u32], expected_seeds: &[(u64, u64)], prev_tokens: &[(u64, Vec<u32>)]) {
    // Check Q1: every committed token came from a completed step for that request on all ranks.
    for (req, rec) in m.records().iter() {
        if rec.generated.len() != rec.origins.len() {
            fail("Q1_TokenFromCompletedStep", "generated/origins length mismatch");
        }
        for orig in &rec.origins {
            if orig.request != *req {
                fail("Q1_TokenFromCompletedStep", "token origin attributed to wrong request");
            }
            let rks: Vec<u32> = orig.ranks.iter().copied().collect();
            if rks != expected_ranks {
                fail("Q1_TokenFromCompletedStep", "token committed without all ranks completing");
            }
        }
    }
    // Check Q2: tokens are append-only (previous tokens are a strict prefix).
    for (req, old_toks) in prev_tokens {
        let rec = m.get(*req).expect("request record vanished");
        if rec.generated.len() < old_toks.len() || &rec.generated[..old_toks.len()] != old_toks.as_slice() {
            fail("Q2_TokensAppendOnly", "committed tokens were truncated or overwritten");
        }
    }
    // Check Q3: rec_pos <= durable_pos and (when mounted) rec_pos <= ctx_committed.
    for (_, rec) in m.records().iter() {
        if rec.rec_pos > rec.durable_pos {
            fail("Q3_PositionCommitted", "rec_pos exceeds durable_pos");
        }
        if rec.mounted && rec.rec_pos > rec.ctx_committed {
            fail("Q3_PositionCommitted", "rec_pos exceeds ctx_committed");
        }
    }
    // Check Q4: after loss (engine dead), running requests keep prompt, seed, tokens, durable_pos and no active step.
    for (req, exp_seed) in expected_seeds {
        let rec = m.get(*req).expect("request vanished");
        if rec.state == RecordState::Running {
            if rec.seed != *exp_seed {
                fail("Q4_ResumableAfterLoss", "running request lost its RNG seed");
            }
            if !m.engine_alive() && rec.step.is_some() {
                fail("Q4_ResumableAfterLoss", "volatile step survived LoseEngine");
            }
            if !m.engine_alive() && rec.rec_pos > rec.durable_pos {
                fail("Q4_ResumableAfterLoss", "durable_pos dropped below rec_pos after LoseEngine");
            }
        }
    }
    if let Err(err) = m.check() {
        if err.contains("Q1") {
            fail("Q1_TokenFromCompletedStep", &err);
        } else if err.contains("Q2") {
            fail("Q2_TokensAppendOnly", &err);
        } else if err.contains("Q3") {
            fail("Q3_PositionCommitted", &err);
        } else {
            fail("Q4_ResumableAfterLoss", &err);
        }
    }
}

fn snap_tokens(m: &Requests) -> Vec<(u64, Vec<u32>)> {
    m.records().iter().map(|(q, r)| (*q, r.generated.clone())).collect()
}

fn main() {
    let ranks = vec![0u32, 1u32];
    let mut m = Requests::new(ranks.clone());
    let seeds = vec![(1u64, 77u64), (2u64, 88u64)];

    // Admit two requests.
    m.take(Input::Admit { request: 1, prompt: vec![10, 11], seed: 77 });
    let _ = drain(&mut m);
    m.take(Input::Admit { request: 2, prompt: vec![20], seed: 88 });
    let _ = drain(&mut m);
    m.take(Input::Mount { request: 1 });
    let _ = drain(&mut m);
    m.take(Input::Mount { request: 2 });
    let _ = drain(&mut m);

    // 1. Try unlaunched token commit (must be rejected; UnlaunchedToken breaks Q1).
    let prev = snap_tokens(&m);
    m.take(Input::RecordCommitToken { request: 1, token: 99, named_outputs: BTreeMap::new() });
    let outs = drain(&mut m);
    if !matches!(outs.as_slice(), [Output::Rejected { .. }]) {
        fail("Q1_TokenFromCompletedStep", "unlaunched token commit was accepted");
    }
    check_q1_q3_q4(&m, &ranks, &seeds, &prev);

    // 2. Launch req 1 (chunk 1 of 2), finish only rank 0, attempt ContextCommit (PartialRankCommit breaks Q1).
    m.take(Input::Launch { request: 1, count: 1 });
    let _ = drain(&mut m);
    m.take(Input::RankFinish { request: 1, rank: 0 });
    let _ = drain(&mut m);
    let prev = snap_tokens(&m);
    m.take(Input::ContextCommit { request: 1 });
    let outs = drain(&mut m);
    // If PartialRankCommit succeeded, try finishing with RecordCommitPosOnly/Token to observe Q1 on token.
    if !matches!(outs.as_slice(), [Output::Rejected { .. }]) {
        // Complete chunk 1 pos commit, then chunk 2 partial rank -> token commit -> Q1 breaks!
        m.take(Input::RecordCommitPosOnly { request: 1 });
        let _ = drain(&mut m);
        m.take(Input::Launch { request: 1, count: 1 });
        let _ = drain(&mut m);
        m.take(Input::RankFinish { request: 1, rank: 0 });
        let _ = drain(&mut m);
        m.take(Input::ContextCommit { request: 1 });
        let _ = drain(&mut m);
        m.take(Input::RecordCommitToken { request: 1, token: 101, named_outputs: BTreeMap::new() });
        let _ = drain(&mut m);
        check_q1_q3_q4(&m, &ranks, &seeds, &prev);
        fail("Q1_TokenFromCompletedStep", "partial rank ContextCommit was accepted");
    }

    // 3. Before ContextCommit completes, try RecordCommitPosOnly (RecordBeforeContext breaks Q3).
    m.take(Input::RankFinish { request: 1, rank: 1 });
    let _ = drain(&mut m);
    let prev = snap_tokens(&m);
    m.take(Input::RecordCommitPosOnly { request: 1 });
    let outs = drain(&mut m);
    if !matches!(outs.as_slice(), [Output::Rejected { .. }]) {
        check_q1_q3_q4(&m, &ranks, &seeds, &prev);
        fail("Q3_PositionCommitted", "RecordCommitPosOnly accepted before ContextCommit");
    }

    // 4. Proper ContextCommit + RecordCommitPosOnly on chunk 1, then full chunk 2 + token 1 + token 2.
    m.take(Input::ContextCommit { request: 1 });
    let _ = drain(&mut m);
    m.take(Input::RecordCommitPosOnly { request: 1 });
    let _ = drain(&mut m);
    check_q1_q3_q4(&m, &ranks, &seeds, &prev);

    // Emit token 101.
    m.take(Input::Launch { request: 1, count: 1 });
    let _ = drain(&mut m);
    m.take(Input::RankFinish { request: 1, rank: 0 });
    let _ = drain(&mut m);
    m.take(Input::RankFinish { request: 1, rank: 1 });
    let _ = drain(&mut m);
    m.take(Input::ContextCommit { request: 1 });
    let _ = drain(&mut m);
    let prev = snap_tokens(&m);
    m.take(Input::RecordCommitToken { request: 1, token: 101, named_outputs: BTreeMap::new() });
    let _ = drain(&mut m);
    check_q1_q3_q4(&m, &ranks, &seeds, &prev);

    // Emit token 102 (tests OverwriteToken -> Q2 and WrongRequestToken -> Q1).
    m.take(Input::Launch { request: 1, count: 1 });
    let _ = drain(&mut m);
    m.take(Input::RankFinish { request: 1, rank: 0 });
    let _ = drain(&mut m);
    m.take(Input::RankFinish { request: 1, rank: 1 });
    let _ = drain(&mut m);
    m.take(Input::ContextCommit { request: 1 });
    let _ = drain(&mut m);
    let prev = snap_tokens(&m);
    m.take(Input::RecordCommitToken { request: 1, token: 102, named_outputs: BTreeMap::new() });
    let _ = drain(&mut m);
    check_q1_q3_q4(&m, &ranks, &seeds, &prev);

    // Launch a step on req 2 and lose engine mid-step (tests DropSeedOnLoss, DropBlocksOnLoss, KeepStepOnLoss, TruncateTokensOnLoss).
    m.take(Input::Launch { request: 2, count: 1 });
    let _ = drain(&mut m);
    m.take(Input::RankFinish { request: 2, rank: 0 });
    let _ = drain(&mut m);
    let prev = snap_tokens(&m);
    m.take(Input::LoseEngine);
    let _ = drain(&mut m);
    check_q1_q3_q4(&m, &ranks, &seeds, &prev);

    // Restart and remount req 1 & req 2.
    m.take(Input::RestartEngine);
    let _ = drain(&mut m);
    m.take(Input::Mount { request: 1 });
    let _ = drain(&mut m);
    m.take(Input::Mount { request: 2 });
    let _ = drain(&mut m);
    check_q1_q3_q4(&m, &ranks, &seeds, &prev);
}
"""

REQUESTS_MODEL = ModelSpec(
    name="requests",
    core_modules=("collections", "handles", "fault", "machine", "requests"),
    core_dirs=(),
    harness_rs=REQUESTS_HARNESS_RS,
    hazards=(
        HazardSpec(
            name="PartialRankCommit",
            expected_prop="Q1_TokenFromCompletedStep",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/requests.rs",
                    old="|| !all_ranks_done",
                    new="|| false",
                ),
            ),
        ),
        HazardSpec(
            name="UnlaunchedToken",
            expected_prop="Q1_TokenFromCompletedStep",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/requests.rs",
                    old="""        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || !step_committed
            || ctx_pos != total
            || total == usize::MAX
        {
            self.emit(Output::Rejected {
                reason: "context not committed at total_len",
            });
            return;
        }
        let step = match self.records.entries[pos].1.step.take() {
            Some(s) => s,
            None => {
                self.emit(Output::Rejected {
                    reason: "missing active step",
                });
                return;
            }
        };""",
                    new="""        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || total == usize::MAX
        {
            self.emit(Output::Rejected {
                reason: "not running",
            });
            return;
        }
        let step = self.records.entries[pos].1.step.take().unwrap_or(ActiveStep {
            engine_gen: self.engine_gen,
            count: 0,
            ranks_done: RankSet::new(),
            context_committed: false,
        });""",
                ),
            ),
        ),
        HazardSpec(
            name="WrongRequestToken",
            expected_prop="Q1_TokenFromCompletedStep",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/requests.rs",
                    old="""        self.records.entries[pos].1.origins.push(TokenOrigin {
            engine_gen: step.engine_gen,
            request,
            ranks: step.ranks_done,
        });""",
                    new="""        self.records.entries[pos].1.origins.push(TokenOrigin {
            engine_gen: step.engine_gen,
            request: request.wrapping_add(1),
            ranks: step.ranks_done,
        });""",
                ),
            ),
        ),
        HazardSpec(
            name="OverwriteToken",
            expected_prop="Q2_TokensAppendOnly",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/requests.rs",
                    old="self.records.entries[pos].1.generated.push(token);",
                    new="""if self.records.entries[pos].1.generated.is_empty() {
            self.records.entries[pos].1.generated.push(token);
        } else {
            self.records.entries[pos].1.generated[0] = token;
            self.records.entries[pos].1.origins.pop();
        }""",
                ),
            ),
        ),
        HazardSpec(
            name="RecordBeforeContext",
            expected_prop="Q3_PositionCommitted",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/requests.rs",
                    old="""        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || !step_committed
            || ctx_pos >= total
        {""",
                    new="""        let ctx_pos = if step_committed {
            ctx_pos
        } else {
            self.records.entries[pos].1.rec_pos + self.records.entries[pos].1.step.as_ref().map(|s| s.count).unwrap_or(0)
        };
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || ctx_pos >= total
        {""",
                ),
            ),
        ),
        HazardSpec(
            name="DropSeedOnLoss",
            expected_prop="Q4_ResumableAfterLoss",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/requests.rs",
                    old="""            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;
            self.records.entries[i].1.step = None;""",
                    new="""            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;
            self.records.entries[i].1.step = None;
            self.records.entries[i].1.seed = 0;""",
                ),
            ),
        ),
        HazardSpec(
            name="DropBlocksOnLoss",
            expected_prop="Q3_PositionCommitted|Q4_ResumableAfterLoss",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/requests.rs",
                    old="""            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;
            self.records.entries[i].1.step = None;""",
                    new="""            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;
            self.records.entries[i].1.step = None;
            self.records.entries[i].1.durable_pos = 0;""",
                ),
            ),
        ),
        HazardSpec(
            name="KeepStepOnLoss",
            expected_prop="Q4_ResumableAfterLoss",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/requests.rs",
                    old="""            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;
            self.records.entries[i].1.step = None;""",
                    new="""            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;""",
                ),
            ),
        ),
        HazardSpec(
            name="TruncateTokensOnLoss",
            expected_prop="Q2_TokensAppendOnly|Q4_ResumableAfterLoss",
            mutations=(
                Mutation(
                    rel_path="crates/core/src/requests.rs",
                    old="""            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;
            self.records.entries[i].1.step = None;""",
                    new="""            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;
            self.records.entries[i].1.step = None;
            self.records.entries[i].1.generated.clear();
            self.records.entries[i].1.origins.clear();""",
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
    ap = argparse.ArgumentParser(description="Run Rust-side hazard checks for uniserve-core models.")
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
