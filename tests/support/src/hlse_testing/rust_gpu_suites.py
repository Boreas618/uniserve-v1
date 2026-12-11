#!/usr/bin/env python3
"""Hardware-tier discovery, validation, and execution for ignored Rust tests.

Every ``#[ignore = "..."]`` test across the workspace must declare an explicit
hardware-tier prefix ``[hw:<tier>]`` so GPU, RDMA, MNNVL, and external-asset
Rust tests are grouped mechanically without hand-maintained test allowlists:

- ``gpu1``: 1 CUDA GPU (CUDA driver, VMM, NVML, CUPTI, single-rank NCCL).
- ``gpu1-rdma``: 1 CUDA GPU + RDMA port + NIXL (including 1-GPU IMEX + RDMA).
- ``gpu4``: single-host multi-GPU (2-4 CUDA GPUs: P2P, NVSwitch, multi-rank
  NCCL, single-host MNNVL fabric, 3-4 GPU handoff/redistribution, multi-GPU
  hardware engine suites).
- ``mnnvl-2node``: 2-host MNNVL / RDMA cluster (requires ``HLSE_PEER_HOST``
  with 2 GPUs per host + NIXL / Mooncake Transfer Engine).
- ``checkpoint``: pure-CPU/meta tests requiring external released checkpoints.
- ``benchmark``: long-running measurement or stress tests (opt-in).
- ``helper``: internal child-process or remote-host helper spawned by a parent
  test (never invoked standalone; reason must name ``invoked by <parent_fn>``).

This script uses only the Python standard library so it works in minimal CI
environments as well as the repository's uv environment.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]

VALID_TIERS = (
    "gpu1",
    "gpu1-rdma",
    "gpu4",
    "mnnvl-2node",
    "checkpoint",
    "benchmark",
    "helper",
)
RUNNABLE_TIERS = (
    "gpu1",
    "gpu1-rdma",
    "gpu4",
    "mnnvl-2node",
    "checkpoint",
    "benchmark",
)
TIER_DESCRIPTIONS = {
    "gpu1": (
        "Single CUDA GPU functional tests "
        "(CUDA/VMM/NVML/CUPTI/single-rank NCCL)"
    ),
    "gpu1-rdma": "Single CUDA GPU + RDMA + NIXL / IMEX transport tests",
    "gpu4": (
        "Single-host multi-GPU "
        "(2-4 GPUs: P2P/NVSwitch/NCCL/MNNVL fabric/handoff/engine)"
    ),
    "mnnvl-2node": (
        "Two-host MNNVL / RDMA handoff tests (requires HLSE_PEER_HOST)"
    ),
    "checkpoint": "CPU/meta tests requiring external released checkpoints",
    "benchmark": "Measurement and long stress tests (opt-in)",
    "helper": (
        "Internal subprocess or remote-host worker helpers "
        "(invoked by parent tests)"
    ),
}

_TAG_RE = re.compile(r"^\[hw:([a-z0-9-]+)\]\s*(.*)$", re.DOTALL)
_HELPER_PARENT_RE = re.compile(r"\binvoked by ([A-Za-z0-9_]+)\b")
_FN_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z0-9_]+)\b"
)


@dataclasses.dataclass(frozen=True)
class TargetSpec:
    package: str
    kind: str  # "lib", "test", "bin"
    name: str
    root_dir: Path
    src_path: Path

    @property
    def cargo_args(self) -> list[str]:
        if self.kind == "lib":
            return ["-p", self.package, "--lib"]
        if self.kind == "test":
            return ["-p", self.package, "--test", self.name]
        return ["-p", self.package, "--bin", self.name]

    @property
    def target_id(self) -> str:
        return f"{self.package}:{self.kind}:{self.name}"


@dataclasses.dataclass(frozen=True)
class IgnoredTest:
    rel_path: str
    line: int
    fn_name: str
    tier: str | None
    reason: str
    package: str
    target_kind: str
    target_name: str

    @property
    def target_key(self) -> tuple[str, str, str]:
        return (self.package, self.target_kind, self.target_name)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def resolve_cargo() -> str:
    """Resolve `cargo` from PATH or `${CARGO_HOME:-$HOME/.cargo}/bin/cargo`."""
    if found := shutil.which("cargo"):
        return found
    cargo_home = Path(os.environ.get("CARGO_HOME") or (Path.home() / ".cargo"))
    candidate = cargo_home / "bin" / "cargo"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    raise RuntimeError(
        "cargo executable not found on PATH or under "
        f"{cargo_home / 'bin' / 'cargo'}"
    )


def _expand_workspace_members(root: Path) -> list[Path]:
    """Read `[workspace].members` from root `Cargo.toml` without cargo."""
    cargo_toml = root / "Cargo.toml"
    with cargo_toml.open("rb") as fh:
        manifest = tomllib.load(fh)
    workspace = manifest.get("workspace", {})
    raw_members = workspace.get("members", [])
    raw_excludes = workspace.get("exclude", [])

    excluded: set[Path] = set()
    for pat in raw_excludes:
        for hit in glob.glob(str(root / pat)):
            excluded.add(Path(hit).resolve())

    member_dirs: list[Path] = []
    seen: set[Path] = set()
    for pat in raw_members:
        matches = sorted(glob.glob(str(root / pat)))
        if not matches:
            matches = [str(root / pat)]
        for hit in matches:
            mdir = Path(hit).resolve()
            if mdir in seen or mdir in excluded:
                continue
            if (mdir / "Cargo.toml").is_file():
                seen.add(mdir)
                member_dirs.append(mdir)
    return member_dirs


def _load_member_targets(manifest_dir: Path) -> list[TargetSpec]:
    """Parse lib, test, and bin targets from one member `Cargo.toml`."""
    with (manifest_dir / "Cargo.toml").open("rb") as fh:
        data = tomllib.load(fh)
    pkg = data.get("package")
    if not pkg or "name" not in pkg:
        return []
    pkg_name = str(pkg["name"])
    autotests = bool(pkg.get("autotests", True))
    autobins = bool(pkg.get("autobins", True))
    targets: list[TargetSpec] = []

    # Library / proc-macro target.
    lib_cfg = data.get("lib")
    if isinstance(lib_cfg, dict):
        lib_path = (manifest_dir / lib_cfg.get("path", "src/lib.rs")).resolve()
        lib_name = str(lib_cfg.get("name", pkg_name.replace("-", "_")))
        if lib_path.is_file():
            targets.append(
                TargetSpec(
                    package=pkg_name,
                    kind="lib",
                    name=lib_name,
                    root_dir=lib_path.parent,
                    src_path=lib_path,
                )
            )
    else:
        default_lib = (manifest_dir / "src" / "lib.rs").resolve()
        if default_lib.is_file():
            targets.append(
                TargetSpec(
                    package=pkg_name,
                    kind="lib",
                    name=pkg_name.replace("-", "_"),
                    root_dir=default_lib.parent,
                    src_path=default_lib,
                )
            )

    # Integration test targets (`[[test]]` + Cargo `autotests`).
    declared_test_paths: set[Path] = set()
    declared_test_names: set[str] = set()
    for entry in data.get("test", []):
        name = str(entry["name"])
        rel = entry.get("path", f"tests/{name}.rs")
        src = (manifest_dir / rel).resolve()
        declared_test_paths.add(src)
        declared_test_names.add(name)
        root_dir = src.parent if src.name in ("main.rs", "mod.rs") else src
        targets.append(
            TargetSpec(
                package=pkg_name,
                kind="test",
                name=name,
                root_dir=root_dir,
                src_path=src,
            )
        )
    if autotests:
        tests_dir = manifest_dir / "tests"
        if tests_dir.is_dir():
            for child in sorted(tests_dir.iterdir()):
                if child.is_file() and child.suffix == ".rs":
                    src = child.resolve()
                    name = child.stem
                    root_dir = src
                elif child.is_dir() and (child / "main.rs").is_file():
                    src = (child / "main.rs").resolve()
                    name = child.name
                    root_dir = src.parent
                else:
                    continue
                if src in declared_test_paths or name in declared_test_names:
                    continue
                targets.append(
                    TargetSpec(
                        package=pkg_name,
                        kind="test",
                        name=name,
                        root_dir=root_dir,
                        src_path=src,
                    )
                )

    # Binary targets (`[[bin]]` + Cargo `autobins`).
    declared_bin_paths: set[Path] = set()
    declared_bin_names: set[str] = set()
    for entry in data.get("bin", []):
        name = str(entry["name"])
        rel = entry.get("path", f"src/bin/{name}.rs")
        src = (manifest_dir / rel).resolve()
        declared_bin_paths.add(src)
        declared_bin_names.add(name)
        targets.append(
            TargetSpec(
                package=pkg_name,
                kind="bin",
                name=name,
                root_dir=src.parent,
                src_path=src,
            )
        )
    if autobins:
        default_bin = (manifest_dir / "src" / "main.rs").resolve()
        if (
            default_bin.is_file()
            and default_bin not in declared_bin_paths
            and pkg_name not in declared_bin_names
        ):
            targets.append(
                TargetSpec(
                    package=pkg_name,
                    kind="bin",
                    name=pkg_name,
                    root_dir=default_bin.parent,
                    src_path=default_bin,
                )
            )
        bin_dir = manifest_dir / "src" / "bin"
        if bin_dir.is_dir():
            for child in sorted(bin_dir.iterdir()):
                if child.is_file() and child.suffix == ".rs":
                    src = child.resolve()
                    name = child.stem
                elif child.is_dir() and (child / "main.rs").is_file():
                    src = (child / "main.rs").resolve()
                    name = child.name
                else:
                    continue
                if src in declared_bin_paths or name in declared_bin_names:
                    continue
                targets.append(
                    TargetSpec(
                        package=pkg_name,
                        kind="bin",
                        name=name,
                        root_dir=src.parent,
                        src_path=src,
                    )
                )
    return targets


def load_workspace_targets(
    root: Path = REPO_ROOT,
) -> tuple[list[Path], list[TargetSpec]]:
    """Return `(member_dirs, targets)` parsed purely from `Cargo.toml` files."""
    member_dirs = _expand_workspace_members(root)
    targets: list[TargetSpec] = []
    for manifest_dir in member_dirs:
        targets.extend(_load_member_targets(manifest_dir))
    return member_dirs, targets


def resolve_target(
    file_path: Path, targets: list[TargetSpec]
) -> TargetSpec | None:
    """Resolve a `.rs` file path to its owning Cargo test target."""
    resolved = file_path.resolve()
    resolved_s = str(resolved)
    exact = [t for t in targets if t.src_path == resolved]
    if exact:
        exact.sort(
            key=lambda t: 0 if t.kind == "test" else 1 if t.kind == "lib" else 2
        )
        return exact[0]

    candidates: list[tuple[int, int, TargetSpec]] = []
    for tgt in targets:
        root_s = str(tgt.root_dir)
        prefix = root_s if root_s.endswith(os.sep) else root_s + os.sep
        if not resolved_s.startswith(prefix):
            continue
        depth = resolved_s[len(prefix) :].count(os.sep) + 1
        priority = 0 if tgt.kind == "test" else 1 if tgt.kind == "lib" else 2
        candidates.append((depth, priority, tgt))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def _decode_rust_string_literal(raw: str) -> str:
    r"""Decode a Rust string literal (handling `\` line continuations)."""
    # Strip escaped line continuations: `\` + newline + leading whitespace.
    collapsed = re.sub(r"\\\r?\n[ \t]*", "", raw)
    return (
        collapsed.replace('\\"', '"')
        .replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace("\\\\", "\\")
    )


def _extract_ignore_reason(lines: list[str], start_idx: int) -> tuple[str, int]:
    """Parse `#[ignore]` or `#[ignore = "..."]` in linear time.

    Returns `(decoded_reason, end_line_idx)` without regex backtracking.
    """
    idx = start_idx
    buf = lines[idx].lstrip()
    assert buf.startswith("#[ignore")
    pos = len("#[ignore")
    while True:
        while pos < len(buf) and buf[pos] in " \t\r\n":
            pos += 1
        if pos >= len(buf):
            if idx + 1 >= len(lines):
                return ("", idx)
            idx += 1
            buf += "\n" + lines[idx]
            continue
        if buf[pos] == "]":
            return ("", idx)
        if buf[pos] == "=":
            pos += 1
            while True:
                while pos < len(buf) and buf[pos] in " \t\r\n":
                    pos += 1
                if pos < len(buf):
                    break
                if idx + 1 >= len(lines):
                    return ("", idx)
                idx += 1
                buf += "\n" + lines[idx]
            if buf[pos] != '"':
                return ("", idx)
            pos += 1
            raw_chars: list[str] = []
            while True:
                if pos >= len(buf):
                    if idx + 1 >= len(lines):
                        break
                    idx += 1
                    buf += "\n" + lines[idx]
                    continue
                ch = buf[pos]
                if ch == "\\":
                    if pos + 1 >= len(buf):
                        if idx + 1 >= len(lines):
                            break
                        idx += 1
                        buf += "\n" + lines[idx]
                        continue
                    raw_chars.append(ch)
                    raw_chars.append(buf[pos + 1])
                    pos += 2
                    continue
                if ch == '"':
                    pos += 1
                    break
                raw_chars.append(ch)
                pos += 1
            # Advance to closing `]` of attribute if on a subsequent line.
            while "]" not in buf[pos:] and idx + 1 < len(lines):
                idx += 1
                buf += "\n" + lines[idx]
            return (_decode_rust_string_literal("".join(raw_chars)), idx)
        return ("", idx)


def parse_ignored_tests_in_file(
    file_path: Path,
    root: Path,
    target: TargetSpec | None,
) -> list[IgnoredTest]:
    """Extract every `#[ignore ...]` attribute and its `fn` from `file_path`."""
    text = file_path.read_text(errors="replace")
    lines = text.splitlines()
    found: list[IgnoredTest] = []
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].lstrip()
        if not stripped.startswith("#[ignore"):
            idx += 1
            continue

        start_line = idx + 1
        raw_reason, end_idx = _extract_ignore_reason(lines, idx)

        # Scan past stacked attributes, doc comments, and blank lines to `fn`.
        fn_name = "<unknown>"
        scan = end_idx + 1
        while scan < len(lines) and scan <= end_idx + 25:
            m_fn = _FN_RE.match(lines[scan])
            if m_fn:
                fn_name = m_fn.group(1)
                break
            scan += 1

        m_tag = _TAG_RE.match(raw_reason)
        if m_tag:
            tier: str | None = m_tag.group(1)
            reason = m_tag.group(2).strip()
        else:
            tier = None
            reason = raw_reason.strip()

        found.append(
            IgnoredTest(
                rel_path=str(file_path.relative_to(root)),
                line=start_line,
                fn_name=fn_name,
                tier=tier,
                reason=reason,
                package=target.package if target else "<unresolved>",
                target_kind=target.kind if target else "<unresolved>",
                target_name=target.name if target else "<unresolved>",
            )
        )
        idx = end_idx + 1
    return found


def discover_ignored_tests(
    root: Path = REPO_ROOT,
) -> tuple[list[IgnoredTest], dict[tuple[str, str, str], TargetSpec]]:
    """Discover every `#[ignore]` Rust test across all workspace members."""
    member_dirs, targets = load_workspace_targets(root)
    target_map = {(t.package, t.kind, t.name): t for t in targets}
    seen_files: set[Path] = set()
    all_tests: list[IgnoredTest] = []
    pruned = {
        "target",
        ".git",
        ".venv",
        ".venv-test",
        "artifacts",
        "node_modules",
    }

    for member_dir in sorted(set(member_dirs)):
        for dirpath, dirnames, filenames in os.walk(member_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in pruned)
            for fname in sorted(filenames):
                if not fname.endswith(".rs"):
                    continue
                rs_file = Path(dirpath) / fname
                resolved = rs_file.resolve()
                if resolved in seen_files:
                    continue
                seen_files.add(resolved)
                if "#[ignore" not in resolved.read_text(errors="replace"):
                    continue
                tgt = resolve_target(resolved, targets)
                all_tests.extend(
                    parse_ignored_tests_in_file(resolved, root, tgt)
                )

    all_tests.sort(
        key=lambda t: (
            t.package,
            t.target_kind,
            t.target_name,
            t.rel_path,
            t.line,
        )
    )
    return all_tests, target_map


def validate_ignored_tests(root: Path = REPO_ROOT) -> list[str]:
    """Validate that every `#[ignore]` test declares a valid `[hw:<tier>]`."""
    tests, _ = discover_ignored_tests(root)
    errors: list[str] = []
    known_fns = {t.fn_name for t in tests}
    # Also scan non-ignored `fn` names in files containing helpers so helpers
    # invoked by non-ignored tests validate cleanly too.
    helper_files = {root / t.rel_path for t in tests if t.tier == "helper"}
    for hfile in helper_files:
        for line in hfile.read_text(errors="replace").splitlines():
            m_fn = _FN_RE.match(line)
            if m_fn:
                known_fns.add(m_fn.group(1))

    for t in tests:
        loc = f"{t.rel_path}:{t.line} ({t.fn_name})"
        if t.tier is None:
            errors.append(
                f"{loc}: #[ignore] missing [hw:<tier>] prefix "
                f"(valid: {', '.join(VALID_TIERS)})"
            )
        elif t.tier not in VALID_TIERS:
            errors.append(
                f"{loc}: unknown hardware tier [hw:{t.tier}] "
                f"(valid: {', '.join(VALID_TIERS)})"
            )
        elif not t.reason:
            errors.append(f"{loc}: [hw:{t.tier}] must include a brief reason")

        if t.fn_name == "<unknown>":
            errors.append(
                f"{loc}: could not resolve function name below #[ignore]"
            )
        if t.package == "<unresolved>":
            errors.append(
                f"{loc}: could not map file to a Cargo workspace target"
            )

        if t.tier == "helper":
            m_parent = _HELPER_PARENT_RE.search(t.reason)
            if not m_parent:
                errors.append(
                    f"{loc}: [hw:helper] reason must state "
                    "`invoked by <parent_test>`"
                )
            elif m_parent.group(1) not in known_fns:
                errors.append(
                    f"{loc}: [hw:helper] names unknown parent test "
                    f"`{m_parent.group(1)}`"
                )
    return errors


def _list_binary_ignored_tests(
    cargo: str, target: TargetSpec, cargo_args: list[str], root: Path
) -> list[str]:
    """Ask `cargo test -- --list --ignored` for exact test names."""
    cmd = [
        cargo,
        "test",
        *target.cargo_args,
        *cargo_args,
        "--",
        "--list",
        "--ignored",
        "--format=terse",
    ]
    proc = subprocess.run(
        cmd, cwd=root, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"listing ignored tests for {target.target_id} failed:\n"
            f"{proc.stderr}"
        )
    names: list[str] = []
    for line in proc.stdout.splitlines():
        if line.endswith(": test"):
            names.append(line[: -len(": test")].strip())
    return names


def _match_exact_test_name(test: IgnoredTest, binary_names: list[str]) -> str:
    matches = [
        name
        for name in binary_names
        if name == test.fn_name or name.endswith(f"::{test.fn_name}")
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        target_id = f"{test.package}:{test.target_kind}:{test.target_name}"
        raise RuntimeError(
            f"tagged test {test.rel_path}:{test.line} ({test.fn_name}) "
            f"not found in compiled ignored list of {target_id}"
        )
    # Disambiguate by module path segments from rel_path.
    stem_tokens = [
        part
        for part in Path(test.rel_path).with_suffix("").parts
        if part not in ("src", "tests", "it", "mod", "lib", "main")
    ]
    ranked = sorted(
        matches,
        key=lambda full: sum(
            1 for tok in stem_tokens if tok in full.split("::")
        ),
        reverse=True,
    )
    if len(ranked) >= 2 and sum(
        1 for tok in stem_tokens if tok in ranked[0].split("::")
    ) == sum(1 for tok in stem_tokens if tok in ranked[1].split("::")):
        raise RuntimeError(
            f"ambiguous ignored test name `{test.fn_name}` in "
            f"{test.rel_path}: {matches}"
        )
    return ranked[0]


def _write_junit(
    junit_path: Path, suite_name: str, results: list[dict[str, Any]]
) -> None:
    failures = sum(1 for r in results if not r["ok"])
    total_time = sum(r["elapsed_s"] for r in results)
    suite_el = ET.Element(
        "testsuite",
        {
            "name": suite_name,
            "tests": str(len(results)),
            "failures": str(failures),
            "time": f"{total_time:.3f}",
        },
    )
    for r in results:
        tc = ET.SubElement(
            suite_el,
            "testcase",
            {
                "classname": r["target"],
                "name": r["exact_name"],
                "time": f"{r['elapsed_s']:.3f}",
            },
        )
        if not r["ok"]:
            fail = ET.SubElement(
                tc,
                "failure",
                {"message": f"exit status {r['returncode']}"},
            )
            fail.text = r["tail"]
    junit_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(suite_el).write(
        junit_path, encoding="utf-8", xml_declaration=True
    )


def cmd_list(args: argparse.Namespace) -> int:
    tests, _ = discover_ignored_tests()
    if args.tiers:
        allowed = set(args.tiers)
        tests = [t for t in tests if t.tier in allowed]
    if args.json:
        by_tier: dict[str, int] = {}
        for t in tests:
            key = t.tier or "untagged"
            by_tier[key] = by_tier.get(key, 0) + 1
        print(
            json.dumps(
                {
                    "total": len(tests),
                    "counts_by_tier": dict(sorted(by_tier.items())),
                    "tests": [t.to_dict() for t in tests],
                },
                indent=2,
            )
        )
        return 0

    counts: dict[str, int] = {}
    for t in tests:
        key = t.tier or "untagged"
        counts[key] = counts.get(key, 0) + 1
    print(f"Discovered {len(tests)} #[ignore] Rust tests:")
    for tier in VALID_TIERS:
        if tier in counts:
            desc = TIER_DESCRIPTIONS[tier]
            print(f"  [hw:{tier:11s}] {counts[tier]:3d}  {desc}")
    if "untagged" in counts:
        untagged = counts["untagged"]
        print(f"  [untagged      ] {untagged:3d}  MISSING [hw:<tier>] tag")
    if args.verbose:
        print()
        for t in tests:
            tag = f"[hw:{t.tier}]" if t.tier else "[UNTAGGED]"
            tid = f"{t.package}:{t.target_kind}:{t.target_name}"
            print(f"{tag:16s} {tid} :: {t.fn_name} ({t.rel_path}:{t.line})")
    return 0


def cmd_validate() -> int:
    errors = validate_ignored_tests()
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    tests, _ = discover_ignored_tests()
    counts: dict[str, int] = {}
    for t in tests:
        assert t.tier is not None
        counts[t.tier] = counts.get(t.tier, 0) + 1
    summary = ", ".join(f"{tier}={counts.get(tier, 0)}" for tier in VALID_TIERS)
    print(
        f"ok    ignored Rust hardware tags: {len(tests)} tests valid "
        f"({summary})"
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    errors = validate_ignored_tests()
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    tiers = list(args.tiers)
    for tier in tiers:
        if tier not in RUNNABLE_TIERS:
            print(
                f"FAIL: tier {tier!r} is not directly runnable "
                f"(choose from: {', '.join(RUNNABLE_TIERS)})",
                file=sys.stderr,
            )
            return 2

    if (
        "mnnvl-2node" in tiers
        and not args.dry_run
        and not os.environ.get("HLSE_PEER_HOST")
    ):
        print(
            "FAIL: [hw:mnnvl-2node] requires HLSE_PEER_HOST naming the peer "
            "RDMA/MNNVL host",
            file=sys.stderr,
        )
        return 1

    tests, target_map = discover_ignored_tests()
    selected = [t for t in tests if t.tier in set(tiers)]
    if not selected:
        print(
            f"FAIL: no ignored Rust tests matched tiers {tiers}",
            file=sys.stderr,
        )
        return 1

    by_target: dict[tuple[str, str, str], list[IgnoredTest]] = {}
    for t in selected:
        by_target.setdefault(t.target_key, []).append(t)

    cargo_args = list(args.cargo_args)
    if args.dry_run:
        tiers_str = ", ".join(tiers)
        print(f"Dry-run plan for tiers {tiers_str} ({len(selected)} tests):")
        for key, items in sorted(by_target.items()):
            tgt = target_map[key]
            print(f"  target {' '.join(tgt.cargo_args)} ({len(items)} tests)")
            for item in items:
                loc = f"{item.rel_path}:{item.line}"
                print(f"    - [hw:{item.tier}] {item.fn_name} ({loc})")
        return 0

    cargo = resolve_cargo()
    out_dir = Path(args.output_dir)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for key, items in sorted(by_target.items()):
        tgt = target_map[key]
        binary_names = _list_binary_ignored_tests(
            cargo, tgt, cargo_args, REPO_ROOT
        )
        for item in items:
            exact_name = _match_exact_test_name(item, binary_names)
            cmd = [
                cargo,
                "test",
                *tgt.cargo_args,
                *cargo_args,
                "--",
                exact_name,
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ]
            t0 = time.monotonic()
            proc = subprocess.run(
                cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False
            )
            elapsed = time.monotonic() - t0
            ok = proc.returncode == 0
            combined = (proc.stdout or "") + (proc.stderr or "")
            safe_name = re.sub(
                r"[^A-Za-z0-9_.-]+", "_", f"{tgt.target_id}__{exact_name}"
            )
            log_file = logs_dir / f"{safe_name}.log"
            log_file.write_text(combined)
            tail = "\n".join(combined.strip().splitlines()[-20:])
            verdict = "PASS" if ok else "FAIL"
            print(
                f"{verdict:4s}  {elapsed:6.2f}s  "
                f"{tgt.target_id} :: {exact_name}"
            )
            results.append(
                {
                    "tier": item.tier,
                    "target": tgt.target_id,
                    "exact_name": exact_name,
                    "rel_path": item.rel_path,
                    "line": item.line,
                    "ok": ok,
                    "returncode": proc.returncode,
                    "elapsed_s": round(elapsed, 3),
                    "log": str(log_file),
                    "tail": tail,
                }
            )
            if not ok and args.fail_fast:
                break
        if args.fail_fast and any(not r["ok"] for r in results):
            break

    passed = sum(1 for r in results if r["ok"])
    failed = len(results) - passed
    suite_name = "rust-" + "+".join(tiers)
    _write_junit(out_dir / "junit.xml", suite_name, results)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "suite": suite_name,
                "tiers": tiers,
                "passed": passed,
                "failed": failed,
                "total": len(results),
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )
    md_lines = [
        f"## Rust Hardware Suite `{suite_name}`: "
        f"{passed}/{len(results)} passed, {failed} failed",
        "",
        "| Verdict | Time | Target | Test |",
        "| --- | ---: | --- | --- |",
    ]
    for r in results:
        status = "PASS" if r["ok"] else f"FAIL (exit {r['returncode']})"
        md_lines.append(
            f"| {status} | {r['elapsed_s']:.2f}s "
            f"| `{r['target']}` | `{r['exact_name']}` |"
        )
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n")
    print(
        f"\nResult ({suite_name}): "
        f"{passed}/{len(results)} passed, {failed} failed"
    )
    return 0 if failed == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Discover, validate, and run hardware-tagged ignored Rust tests."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser(
        "list", help="List ignored Rust tests grouped by [hw:<tier>]"
    )
    p_list.add_argument(
        "--tier", action="append", dest="tiers", choices=VALID_TIERS
    )
    p_list.add_argument("--json", action="store_true")
    p_list.add_argument("-v", "--verbose", action="store_true")

    sub.add_parser(
        "validate",
        help="Validate every #[ignore] test has a valid [hw:<tier>] tag",
    )

    p_run = sub.add_parser(
        "run", help="Run all ignored Rust tests for the given tier(s)"
    )
    p_run.add_argument("tiers", nargs="+", choices=RUNNABLE_TIERS)
    p_run.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "artifacts" / "rust-gpu"),
        help="Directory for per-test logs, junit.xml, and summary.{json,md}",
    )
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--fail-fast", action="store_true")
    p_run.add_argument(
        "--cargo-arg",
        action="append",
        default=[],
        dest="cargo_args",
        help="Extra argument passed to `cargo test` (repeatable)",
    )

    args = parser.parse_args()
    if args.command == "list":
        return cmd_list(args)
    if args.command == "validate":
        return cmd_validate()
    if args.command == "run":
        return cmd_run(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
