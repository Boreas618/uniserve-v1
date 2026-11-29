"""Shared tool-path discovery for `tools/verification/` Python scripts.

Resolves `rustc`, `cargo`, `verus`, `TLA_TOOLS` and the `java` that runs the
TLA+ tools from environment variables, `PATH`, or
`${EVOSERVE_TOOLS_DIR:-<repo>/../tools}`, in the order `scripts/env.sh`
resolves them for the shell scripts.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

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
    """Returns the `rustc` of the workspace's toolchain (`rust-toolchain.toml`).

    `$RUSTC` when set; else the compiler rustup selects for the repository,
    whatever the caller's working directory; else `rustc` on `PATH`.
    """
    explicit = os.environ.get("RUSTC")
    if explicit:
        return explicit
    rustup = shutil.which("rustup") or str(cargo_bin_dir() / "rustup")
    if Path(rustup).is_file():
        selected = subprocess.run(
            [rustup, "which", "rustc"],
            cwd=REPO,
            env=cargo_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        if selected.returncode == 0:
            return selected.stdout.strip()
    on_path = shutil.which("rustc")
    if on_path:
        return on_path
    candidate = cargo_bin_dir() / "rustc"
    if candidate.is_file():
        return str(candidate)
    return "rustc"


def _tools_base(repo: Path = REPO) -> Path:
    explicit = os.environ.get("EVOSERVE_TOOLS_DIR")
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


def _version_order(java: Path) -> list[int | str]:
    """Orders `jdk-<version>/bin/java` paths by the numbers of the version."""
    jdk = java.parts[-3]
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", jdk)]


def find_java(repo: Path = REPO) -> str:
    """Returns the `java` that runs TLC and Apalache.

    The order is `$JAVA`, the newest JDK of the TLA+ tools directory (`jdk-*`),
    `$JAVA_HOME/bin/java`, then `java` on `PATH`.
    """
    explicit = os.environ.get("JAVA")
    if explicit:
        return explicit
    bundled = sorted(
        find_tla_tools(repo).glob("jdk-*/bin/java"),
        key=_version_order,
    )
    if bundled:
        return str(bundled[-1])
    java_home = os.environ.get("JAVA_HOME")
    if java_home and (Path(java_home) / "bin" / "java").is_file():
        return str(Path(java_home) / "bin" / "java")
    return shutil.which("java") or "java"


def load_module(name: str, path: Path) -> Any:
    """Load a verification script at `path` under a distinct module `name`.

    Model scripts share filenames such as `rust_hazards.py` and `tlc_drive.py`
    with the top-level helpers in `tools/verification/`, so loading by path
    avoids shadowing regardless of `sys.path` order.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name!r} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
