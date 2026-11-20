"""Shared tool-path discovery for `tools/verification/` Python scripts.

Resolves `rustc`, `cargo`, `verus`, and `TLA_TOOLS` from environment variables,
`PATH`, or `${UNISERVE_TOOLS_DIR:-<repo>/../tools}` with zero machine-specific
hardcoded paths.
"""

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path

VERIF_DIR = Path(__file__).resolve().parent
REPO = VERIF_DIR.parents[1]


def cargo_bin_dir() -> Path:
    cargo_home = os.environ.get("CARGO_HOME")
    if cargo_home:
        return Path(cargo_home) / "bin"
    return Path.home() / ".cargo" / "bin"


def cargo_env() -> dict[str, str]:
    env = dict(os.environ)
    bin_dir = cargo_bin_dir()
    if bin_dir.is_dir():
        parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
        if str(bin_dir) not in parts:
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}" if env.get("PATH") else str(bin_dir)
    return env


def find_rustc() -> str:
    explicit = os.environ.get("RUSTC")
    if explicit:
        return explicit
    on_path = shutil.which("rustc")
    if on_path:
        return on_path
    candidate = cargo_bin_dir() / "rustc"
    if candidate.is_file():
        return str(candidate)
    return "rustc"


def _tools_base(repo: Path = REPO) -> Path:
    explicit = os.environ.get("UNISERVE_TOOLS_DIR")
    if explicit:
        return Path(explicit)
    return repo.parent / "tools"


def find_verus(repo: Path = REPO) -> Path:
    explicit = os.environ.get("VERUS")
    if explicit:
        return Path(explicit)
    on_path = shutil.which("verus")
    if on_path:
        return Path(on_path)
    verus_home = os.environ.get("VERUS_HOME")
    if verus_home:
        cand = Path(verus_home) / "verus"
        if cand.is_file():
            return cand
    arch_raw = platform.machine().lower()
    if arch_raw in ("aarch64", "arm64"):
        verus_arch = "arm64"
    elif arch_raw in ("x86_64", "amd64"):
        verus_arch = "x86"
    else:
        verus_arch = arch_raw
    return _tools_base(repo) / "verus" / f"verus-{verus_arch}-linux" / "verus"


def find_tla_tools(repo: Path = REPO) -> Path:
    explicit = os.environ.get("TLA_TOOLS")
    if explicit:
        return Path(explicit)
    return _tools_base(repo) / "tla"
