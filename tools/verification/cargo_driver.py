"""Build standalone Rust verification drivers against `hlse-core` via Cargo."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import tool_paths as _tool_paths

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def build_drivers(
    drivers: dict[str, str],
    work_dir: Path,
    *,
    verification: bool = True,
    opt_level: int | None = None,
) -> dict[str, Path]:
    """Compile standalone Rust driver sources against `core/` via Cargo.

    Generates a minimal standalone Cargo package in `work_dir` depending on
    `hlse-core` at `core/` and builds into
    `<CARGO_TARGET_DIR>/verification-drivers/<profile>` so Cargo caches `vstd`
    and `hlse-core` once across all verification drivers.
    """
    pkg_dir = work_dir / "cargo-driver"
    pkg_dir.mkdir(parents=True, exist_ok=True)

    core_path = str(REPO / "core").replace("\\", "\\\\").replace('"', '\\"')
    dep_fields = [f'path = "{core_path}"', "default-features = false"]
    if verification:
        dep_fields.append('features = ["verification"]')
    dep_line = f"hlse-core = {{ {', '.join(dep_fields)} }}"

    lines = [
        "[workspace]",
        "",
        "[package]",
        'name = "hlse-verification-driver"',
        'version = "0.0.0"',
        'edition = "2024"',
        "publish = false",
        "",
        "[dependencies]",
        dep_line,
        "",
        "[profile.dev]",
        'panic = "abort"',
    ]
    if opt_level is not None:
        lines.append(f"opt-level = {opt_level}")
    lines.append("")

    for bin_name, source in drivers.items():
        src_path = pkg_dir / f"{bin_name}.rs"
        src_path.write_text(source, encoding="utf-8")
        lines += [
            "[[bin]]",
            f'name = "{bin_name}"',
            f'path = "{bin_name}.rs"',
            "",
        ]

    (pkg_dir / "Cargo.toml").write_text("\n".join(lines), encoding="utf-8")
    shutil.copy2(REPO / "Cargo.lock", pkg_dir / "Cargo.lock")

    profile_bucket = f"opt{opt_level}" if opt_level is not None else "dev"
    target_root = Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target"))
    target_dir = target_root / "verification-drivers" / profile_bucket
    env = _tool_paths.cargo_env()
    env.pop("CARGO_TARGET_DIR", None)

    cmd = [
        "cargo",
        "build",
        "--offline",
        "--manifest-path",
        str(pkg_dir / "Cargo.toml"),
        "--target-dir",
        str(target_dir),
    ]
    res = subprocess.run(
        cmd, cwd=pkg_dir, env=env, capture_output=True, text=True
    )
    if res.returncode != 0:
        names = ", ".join(drivers)
        raise RuntimeError(
            f"cargo build failed for {names}:\n{res.stderr[-4000:]}"
        )

    built: dict[str, Path] = {}
    for bin_name in drivers:
        src_bin = target_dir / "debug" / bin_name
        dst_bin = work_dir / bin_name
        shutil.copy2(src_bin, dst_bin)
        built[bin_name] = dst_bin
    return built


def build_driver(
    name: str,
    source: str,
    work_dir: Path,
    *,
    verification: bool = True,
    opt_level: int | None = None,
) -> Path:
    """Compile one standalone Rust driver against `hlse-core` via Cargo."""
    return build_drivers(
        {name: source},
        work_dir,
        verification=verification,
        opt_level=opt_level,
    )[name]
