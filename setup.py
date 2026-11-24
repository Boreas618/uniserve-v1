"""The installation of EvoServe: its executables and its sysroot.

``pyproject.toml`` states the distribution and the executables it installs
onto ``<prefix>/bin``. This file adds what an installed ``evoserve`` serves
with, its sysroot (``compile::sysroot``): the built-in packages, every package
a deployment may name by path, the interface crate, the workspace manifest,
lockfile, toolchain and Cargo configuration they build with, and the compile
environment's project, laid out as the repository lays them out, under
``<prefix>/share/evoserve``. The installed executable finds that directory
beside itself, so an installation serves the sources it was installed with
wherever its prefix lies, and the checkout that built it may be moved, edited
or removed.

An editable install (the repository's development environment, ``uv sync``)
installs no data files: its ``evoserve`` is a development build, which serves
the checkout it was compiled in as its live source (the ``live-source``
feature, which every Cargo build of the executable in a checkout has too).
"""

from __future__ import annotations

import os
import re
import tomllib
from collections import defaultdict
from pathlib import Path

import setuptools_rust
from setuptools import setup

#: The repository: this file's directory, which every path below is relative
#: to.
ROOT = Path(__file__).resolve().parent

#: The installation's sysroot, relative to its prefix (``compile::sysroot``'s
#: ``DATADIR``).
DATADIR = "share/evoserve"

#: Where the build writes the files of the sysroot it generates rather than
#: copies (the workspace manifest), relative to the repository: the
#: setuptools build directory, which Git ignores.
GENERATED = "build/evoserve-sysroot"

#: The workspace members every package of the sysroot is reached from: the
#: packages (`packages/`) a deployment is composed of, the built-in ones among
#: them. The interface crate and everything else they depend on by path,
#: development dependencies included (Cargo loads those of every member of a
#: workspace), are reached from them.
PACKAGES = "packages/"

#: Files at the root of the sysroot, as the repository holds them: the
#: lockfile every package of the sysroot resolves by (and a deployment's
#: lockfile is seeded from), the pinned toolchain, and the Cargo
#: configuration of every build under the root.
ROOT_FILES = ("Cargo.lock", "rust-toolchain.toml", ".cargo/config.toml")

#: The compile environment's project (``compile::PROJECT``), without its
#: tests: the locked Python project kernels compile in.
COMPILE_PROJECT = "backends/compile/python"

#: Directories no installation holds: build products, Python environments
#: and caches, and the compile project's own tests.
SKIPPED = re.compile(
    r"^(target|build|dist|__pycache__|\.pytest_cache|\.ruff_cache|\.venv.*)$"
)


def _workspace() -> dict:
    with (ROOT / "Cargo.toml").open("rb") as manifest:
        return tomllib.load(manifest)


def _path_dependencies(member: str, workspace: dict) -> set[str]:
    """The members `member` depends on by path, by their directories
    relative to the repository, in every dependency table of its manifest
    (normal, build and development, and each target's).
    """  # noqa: D205
    with (ROOT / member / "Cargo.toml").open("rb") as manifest:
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


def _members(workspace: dict) -> list[str]:
    """The workspace members the sysroot holds: every member under
    :data:`PACKAGES` and every member they reach by path, sorted.
    """  # noqa: D205
    members = set(workspace["workspace"]["members"])
    reached = {member for member in members if member.startswith(PACKAGES)}
    pending = list(reached)
    while pending:
        for dependency in _path_dependencies(pending.pop(), workspace):
            if dependency not in members:
                raise RuntimeError(
                    f"{dependency} is a path dependency of the sysroot's "
                    "packages and no member of the workspace"
                )
            if dependency not in reached:
                reached.add(dependency)
                pending.append(dependency)
    return sorted(reached)


def _manifest(members: list[str]) -> Path:
    """The sysroot's workspace manifest: the repository's, its members those
    the sysroot holds alone, so that Cargo loads the sysroot's workspace
    without the repository's other crates. Written under :data:`GENERATED`.
    """  # noqa: D205
    text = (ROOT / "Cargo.toml").read_text()
    listed = "".join(f'    "{member}",\n' for member in members)
    written, replaced = re.subn(
        r"(?ms)^members = \[\n.*?^\]\n", f"members = [\n{listed}]\n", text
    )
    stated = tomllib.loads(written)["workspace"]["members"]
    if replaced != 1 or stated != members:
        raise RuntimeError("the workspace manifest states no members array")

    path = ROOT / GENERATED / "Cargo.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(written)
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

    placed: dict[str, list[str]] = defaultdict(list)
    placed[DATADIR].append(os.path.relpath(_manifest(members), ROOT))

    files = list(ROOT_FILES)
    for member in members:
        files.extend(_files(member))
    files.extend(
        file
        for file in _files(COMPILE_PROJECT)
        if not file.startswith(f"{COMPILE_PROJECT}/tests/")
    )
    for file in dict.fromkeys(files):
        placed[os.path.join(DATADIR, os.path.dirname(file))].append(file)
    return sorted(placed.items())


class build_rust(setuptools_rust.build_rust):  # noqa: N801
    """setuptools-rust's build of the executables, whose editable install
    builds ``evoserve`` as a development build.

    ``pyproject.toml`` builds ``evoserve`` without its default features, as
    an installation's executable, which finds its sysroot beside itself. An
    editable install (setuptools builds it in place) installs no sysroot: its
    executable serves the checkout it is built from, so it is built with the
    ``live-source`` feature.
    """  # noqa: D205

    def run_for_extension(self, ext: setuptools_rust.RustExtension) -> None:
        if self.inplace and ext.name == "evoserve":
            ext.features = [*ext.features, "live-source"]
        super().run_for_extension(ext)


setup(
    cmdclass={"build_rust": build_rust},
    data_files=sysroot_files(),
)
