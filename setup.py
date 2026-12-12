"""The installation of HLSE: its executables and its sysroot.

``pyproject.toml`` states the distribution and the executables it installs
onto ``<prefix>/bin``. This file adds what an installed ``hlse`` serves
with, its sysroot (``builder::sysroot``): the built-in packages, every package
a deployment may name by path, the interface crate, the workspace manifest,
lockfile, toolchain and Cargo configuration they build with, and the compile
environment's project, laid out as the repository lays them out, under
``<prefix>/share/hlse``. The workspace manifest and its lockfile are
generated for the members the sysroot holds. The installed executable finds
that directory beside itself, so an installation serves the sources it was
installed with wherever its prefix lies, and the checkout that built it may be
moved, edited or removed.

An editable install (the repository's development environment, ``uv sync``)
installs no data files: its ``hlse`` is a development build, which serves
the checkout it was compiled in as its live source (the ``live-source``
feature, which every Cargo build of the executable in a checkout has too).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path

#: The repository: this file's directory, which every path below is relative
#: to.
ROOT = Path(__file__).resolve().parent

#: The installation's sysroot, relative to its prefix (``builder::sysroot``'s
#: ``DATADIR``).
DATADIR = "share/hlse"

#: Where the build writes the files of the sysroot it generates rather than
#: copies (the workspace manifest and its lockfile), relative to the
#: repository: the setuptools build directory, which Git ignores.
GENERATED = "build/hlse-sysroot"

#: The lockfile of a Cargo workspace, at its root.
LOCKFILE = "Cargo.lock"

#: The workspace members every package of the sysroot is reached from: the
#: packages (`packages/`) a deployment is composed of, the built-in ones among
#: them. The interface crate and everything else they depend on by path,
#: development dependencies included (Cargo loads those of every member of a
#: workspace), are reached from them.
PACKAGES = "packages/"

#: Files at the root of the sysroot, as the repository holds them: the
#: pinned toolchain and the Cargo configuration of every build under the
#: root. The sysroot's lockfile is generated (:func:`_lockfile`).
ROOT_FILES = ("rust-toolchain.toml", ".cargo/config.toml")

#: The compile environment's project (``builder::PROJECT``), without its
#: tests: the locked Python project kernels compile in.
COMPILE_PROJECT = "backends/builder/python"

#: Directories no installation holds: build products, Python environments
#: and caches, and the compile project's own tests.
SKIPPED = re.compile(
    r"^(target|build|dist|__pycache__|\.pytest_cache|\.ruff_cache|\.venv.*)$"
)


def _workspace(root: Path = ROOT) -> dict:
    with (root / "Cargo.toml").open("rb") as manifest:
        return tomllib.load(manifest)


def path_dependencies(root: Path, member: str, workspace: dict) -> set[str]:
    """The members `member` depends on by path, by their directories
    relative to `root`, in every dependency table of its manifest
    (normal, build and development, and each target's).
    """  # noqa: D205
    with (root / member / "Cargo.toml").open("rb") as manifest:
        package = tomllib.load(manifest)
    inherited = workspace["workspace"].get("dependencies", {})

    tables = [package]
    tables.extend(package.get("target", {}).values())
    found: set[str] = set()
    for table in tables:
        for kind in ("dependencies", "build-dependencies", "dev-dependencies"):
            for name, dependency in table.get(kind, {}).items():
                if not isinstance(dependency, dict):
                    continue
                if dependency.get("workspace"):
                    declared = inherited.get(dependency.get("package", name))
                    if isinstance(declared, dict) and "path" in declared:
                        found.add(os.path.normpath(declared["path"]))
                elif "path" in dependency:
                    relative = os.path.join(member, dependency["path"])
                    found.add(os.path.normpath(relative))
    return found


def workspace_closure(root: Path, seeds: set[str]) -> list[str]:
    """Sorted workspace members reachable from `seeds` by path dependencies."""
    workspace = _workspace(root)
    members = set(workspace["workspace"]["members"])
    unknown = sorted(seeds - members)
    if unknown:
        raise RuntimeError(
            f"seed crates not in workspace members: {', '.join(unknown)}"
        )
    reached = set(seeds)
    pending = list(reached)
    while pending:
        for dependency in path_dependencies(root, pending.pop(), workspace):
            if dependency not in members:
                raise RuntimeError(
                    f"{dependency} is a path dependency and no workspace member"
                )
            if dependency not in reached:
                reached.add(dependency)
                pending.append(dependency)
    return sorted(reached)


def subset_manifest_text(root: Path, members: list[str]) -> str:
    """Return `root/Cargo.toml` with `[workspace].members` set to `members`.

    Replaces the bracketed `members = [...]` block inside `[workspace]` using
    section/bracket tracking rather than a regex across the whole file, then
    verifies the result parses back to the exact `members` list via `tomllib`.
    """
    lines = (
        (root / "Cargo.toml")
        .read_text(encoding="utf-8")
        .splitlines(keepends=True)
    )
    in_workspace = False
    start_idx: int | None = None
    end_idx: int | None = None
    depth = 0

    for idx, line in enumerate(lines):
        stripped = line.split("#", 1)[0].strip()
        if stripped.startswith("[") and not stripped.startswith("[["):
            if start_idx is None:
                in_workspace = stripped == "[workspace]"
        if not in_workspace:
            continue
        if start_idx is None:
            if re.match(r"^members\s*=\s*\[", stripped):
                start_idx = idx
                depth = stripped.count("[") - stripped.count("]")
                if depth == 0:
                    end_idx = idx
                    break
        else:
            depth += stripped.count("[") - stripped.count("]")
            if depth == 0:
                end_idx = idx
                break

    if start_idx is None or end_idx is None:
        raise RuntimeError("the workspace manifest states no members array")

    listed = "".join(f'    "{member}",\n' for member in members)
    written = "".join(
        [*lines[:start_idx], f"members = [\n{listed}]\n", *lines[end_idx + 1 :]]
    )
    if tomllib.loads(written)["workspace"]["members"] != members:
        raise RuntimeError("rewritten workspace manifest members mismatch")
    return written


def _members(workspace: dict) -> list[str]:
    """The workspace members the sysroot holds: every member under
    :data:`PACKAGES` and every member they reach by path, sorted.
    """  # noqa: D205
    seeds = {
        member
        for member in workspace["workspace"]["members"]
        if member.startswith(PACKAGES)
    }
    return workspace_closure(ROOT, seeds)


def _manifest(members: list[str]) -> Path:
    """Write the sysroot manifest atomically under :data:`GENERATED`."""
    return _generated("Cargo.toml", subset_manifest_text(ROOT, members))


def _lockfile(manifest: Path, files: list[str]) -> Path:
    """Write the sysroot's lockfile atomically under :data:`GENERATED`: the
    repository's lockfile as Cargo prunes it to the packages the sysroot's
    workspace (`manifest`, whose members' files are `files`) resolves.

    The repository's lockfile locks every member of the repository's
    workspace, and the sysroot's workspace holds a subset of them, so Cargo
    run with ``--locked``, as an installed executable reads the built-in
    packages, refuses the repository's lockfile as out of date. ``cargo
    update --workspace`` resolves the sysroot's workspace against it in a
    scratch copy of the sysroot: it updates only the workspace's own
    packages, which are path packages with no version to choose, keeps every
    version the repository locks, and removes what the workspace no longer
    reaches. It honours Cargo's own network settings (``net.offline``).
    """  # noqa: D205
    with tempfile.TemporaryDirectory(prefix="hlse-sysroot-") as scratch:
        tree = Path(scratch)
        for file in files:
            copied = tree / file
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / file, copied)
        shutil.copyfile(manifest, tree / "Cargo.toml")
        shutil.copyfile(ROOT / LOCKFILE, tree / LOCKFILE)
        # Run in the copy, so rustup selects the toolchain its
        # `rust-toolchain.toml` pins and Cargo reads its configuration.
        subprocess.run(
            ["cargo", "update", "--workspace", "--quiet"], cwd=tree, check=True
        )
        written = (tree / LOCKFILE).read_text(encoding="utf-8")
    return _generated(LOCKFILE, written)


def _generated(name: str, written: str) -> Path:
    """Write `written` atomically to `name` under :data:`GENERATED`, leaving
    a file that already holds it untouched.
    """  # noqa: D205
    path = ROOT / GENERATED / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == written:
        return path
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(written)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def _files(directory: str) -> list[str]:
    """Every file under `directory`, relative to the repository, outside the
    :data:`SKIPPED` directories and compiled Python.
    """  # noqa: D205
    found = []
    for parent, directories, names in os.walk(ROOT / directory):
        directories[:] = sorted(d for d in directories if not SKIPPED.match(d))
        for name in sorted(names):
            if not name.endswith((".pyc", ".pyo")):
                found.append(os.path.relpath(os.path.join(parent, name), ROOT))
    return found


def sysroot_files() -> list[tuple[str, list[str]]]:
    """The installation's sysroot as setuptools data files: each directory
    of it under ``<prefix>/`` :data:`DATADIR`, with the repository's files it
    holds there.
    """  # noqa: D205
    workspace = _workspace()
    members = _members(workspace)

    files = list(ROOT_FILES)
    for member in members:
        files.extend(_files(member))
    manifest = _manifest(members)
    lockfile = _lockfile(manifest, files)

    placed: dict[str, list[str]] = defaultdict(list)
    placed[DATADIR].extend(
        os.path.relpath(generated, ROOT) for generated in (manifest, lockfile)
    )
    files.extend(
        file
        for file in _files(COMPILE_PROJECT)
        if not file.startswith(f"{COMPILE_PROJECT}/tests/")
    )
    for file in dict.fromkeys(files):
        placed[os.path.join(DATADIR, os.path.dirname(file))].append(file)
    return sorted(placed.items())


if __name__ == "__main__":
    import sys

    import setuptools_rust
    from setuptools import setup

    class build_rust(setuptools_rust.build_rust):  # noqa: N801
        """setuptools-rust's build of the executables, whose editable install
        builds ``hlse`` as a development build.

        ``pyproject.toml`` builds ``hlse`` without its default features, as
        an installation's executable, which finds its sysroot beside itself. An
        editable install (setuptools builds it in place) installs no sysroot:
        its executable serves the checkout it is built from, so it is built with
        the ``live-source`` feature.
        """  # noqa: D205

        def run_for_extension(self, ext: setuptools_rust.RustExtension) -> None:
            if self.inplace and ext.name == "hlse":
                ext.features = [*ext.features, "live-source"]
            super().run_for_extension(ext)

    editable = any(arg in ("editable_wheel", "develop") for arg in sys.argv[1:])
    setup(
        cmdclass={"build_rust": build_rust},
        data_files=[] if editable else sysroot_files(),
    )
