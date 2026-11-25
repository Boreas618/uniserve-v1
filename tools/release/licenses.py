"""Writes or checks the third-party license inventory of EvoServe's release.

Usage: licenses.py [--write]

The inventory is one Markdown table per distributed program or environment,
under ``docs/licenses/`` (``docs/licenses.md`` states what each covers):

  Rust      for each program of a distribution, every crate its build
            compiles for the release's Linux machines (``x86_64`` and
            ``aarch64``), as ``cargo tree`` resolves it with the features the
            distribution builds with: ``linked`` for a crate whose code is in
            the program, ``build`` for one only its build runs (a build
            script's dependency, a procedural macro and what it alone uses);
            and every crate the packages of the installed sysroot link into a
            deployment's WebAssembly module.
  Python    for each locked environment the release installs, every
            distribution of its lock that one of the release's machines
            installs (``uv export``, its markers evaluated for Linux, CPython
            3.12 and each machine), with the license its wheel's core metadata
            declares (PEP 658, the file beside the wheel the lock names).

Each crate's license is its manifest's SPDX expression, or the expression a
``[[licenses.clarify]]`` entry of ``deny.toml`` states for it (a crate that
builds bundled native code licensed apart from the crate). The Python license
is the first of the wheel's ``License-Expression``, a one-line ``License``,
its ``License ::`` classifiers, the first line of its ``License`` text, or the
license files it names (``License-File``), and the table names the field it
came from.

Without ``--write`` the script regenerates every table and fails when one
differs from the committed file, naming it; with ``--write`` it writes them.
It needs ``cargo``, ``uv`` and access to the package index the Python locks
name, and runs in the repository's environment, which provides ``packaging``
(``just licenses``).
"""

import email.message
import email.parser
import json
import re
import subprocess
import sys
import time
import tomllib
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from packaging.markers import Marker
from packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parents[2]
INVENTORY = ROOT / "docs" / "licenses"

#: The Linux machines a release is built for, as Rust targets and as the
#: values of the ``platform_machine`` marker.
MACHINES = {
    "x86_64": "x86_64-unknown-linux-gnu",
    "aarch64": "aarch64-unknown-linux-gnu",
}

#: The target a deployment's module is compiled for (``rust-toolchain.toml``).
MODULE_TARGET = "wasm32-unknown-unknown"

#: The interpreter release every locked environment states
#: (``requires-python``).
PYTHON = "3.12"


@dataclass(frozen=True)
class Program:
    """A Rust program a distribution holds, and how it is built."""

    #: The inventory's file name, without ``.md``.
    name: str
    #: The table's title.
    title: str
    #: What the program is and which distribution holds it.
    description: str
    #: The workspace packages the program is built from (``cargo tree -p``).
    packages: tuple[str, ...]
    #: The feature arguments the distribution builds it with.
    features: tuple[str, ...] = ()
    #: The targets it is compiled for.
    targets: tuple[str, ...] = tuple(MACHINES.values())


@dataclass(frozen=True)
class Environment:
    """A locked Python environment the release installs."""

    name: str
    title: str
    description: str
    #: The project directory of the lock, relative to the repository.
    project: str
    #: The ``uv export`` arguments that select what an installation holds.
    selection: tuple[str, ...] = ("--no-dev",)


def _sysroot_packages() -> tuple[str, ...]:
    """The workspace members under ``packages/``: every package a deployment
    may build from the installed sysroot (``setup.py``).
    """  # noqa: D205
    with (ROOT / "Cargo.toml").open("rb") as manifest:
        members = tomllib.load(manifest)["workspace"]["members"]
    names = []
    for member in members:
        if not member.startswith("packages/"):
            continue
        with (ROOT / member / "Cargo.toml").open("rb") as manifest:
            names.append(tomllib.load(manifest)["package"]["name"])
    return tuple(sorted(names))


PROGRAMS = (
    Program(
        name="rust-evoserve",
        title="evoserve",
        description=(
            "The `evoserve` executable of the `evoserve` distribution "
            "(Apache-2.0), built as an installation builds it: without its "
            "default `live-source` feature."
        ),
        packages=("evoserve-cli",),
        features=("--no-default-features",),
    ),
    Program(
        name="rust-evoserve-download",
        title="evoserve-download",
        description=(
            "The `evoserve-download` executable of the `evoserve` "
            "distribution (Apache-2.0)."
        ),
        packages=("download",),
    ),
    Program(
        name="rust-evoserve-eval",
        title="evoserve-eval",
        description=(
            "The `evoserve-eval` measurement tool (Apache-2.0), built from "
            "the source release."
        ),
        packages=("eval",),
    ),
    Program(
        name="rust-evoserve-media",
        title="evoserve-media",
        description=(
            "The `evoserve-media` executable of the `evoserve-media` "
            "distribution, built with the `vendored` feature that links the "
            "FFmpeg and libx264 it builds; the component as a whole is "
            "GPL-3.0-or-later (`backends/media/package/NOTICE`). FFmpeg and "
            "libx264 are C libraries, not crates: `docs/licenses.md` lists "
            "them."
        ),
        packages=("media",),
        features=("--features", "vendored"),
    ),
    Program(
        name="rust-packages",
        title="Sysroot packages",
        description=(
            "The crates the packages of the installed sysroot "
            "(`<prefix>/share/evoserve/packages`) build into a deployment's "
            "WebAssembly module. The sysroot holds these packages' sources "
            "and the lockfile; a deployment's build fetches the crates.io "
            "crates below on the host that builds it."
        ),
        packages=_sysroot_packages(),
        targets=(MODULE_TARGET,),
    ),
)

ENVIRONMENTS = (
    Environment(
        name="python-evoserve",
        title="evoserve (Python distribution)",
        description=(
            "The runtime dependencies of the `evoserve` distribution, which "
            "installs executables and their sysroot and requires no Python "
            "distribution. Its extras are the repository's development, test "
            "and GPU tools, and `media`, the `evoserve-media` distribution, "
            "which requires none either."
        ),
        project=".",
        selection=("--no-dev", "--no-default-groups"),
    ),
    Environment(
        name="python-compile",
        title="Compile environment",
        description=(
            "The compile environment (`backends/compile/python`), which an "
            "engine creates with `uv sync --locked` from the installed "
            "sysroot the first time it compiles a kernel: the compilers and "
            "the libraries kernel sources import, installed from the package "
            "index on the host that compiles. EvoServe does not redistribute "
            "them."
        ),
        project="backends/compile/python",
    ),
)

HEADER = (
    "<!-- Generated by tools/release/licenses.py; do not edit. Regenerate "
    "with `.venv/bin/python -I tools/release/licenses.py --write`. -->"
)


def _run(command: list[str], cwd: Path = ROOT) -> str:
    output = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if output.returncode != 0:
        sys.exit(f"FAIL {' '.join(command)}:\n{output.stderr}")
    return output.stdout


def _cell(text: str) -> str:
    """A table cell: ``|`` escaped, on one line."""
    return " ".join(text.split()).replace("|", "\\|")


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |"]
    lines.append("|" + "|".join("---" for _ in head) + "|")
    lines.extend("| " + " | ".join(map(_cell, row)) + " |" for row in rows)
    return "\n".join(lines)


def _document(title: str, description: str, body: str) -> str:
    return f"{HEADER}\n\n# {title}\n\n{description}\n\n{body}\n"


# ---- Rust ----------------------------------------------------------------


def _clarified() -> dict[str, str]:
    """The expressions ``deny.toml`` states for crates, by crate name."""
    with (ROOT / "deny.toml").open("rb") as policy:
        clarify = tomllib.load(policy).get("licenses", {}).get("clarify", [])
    return {entry["crate"]: entry["expression"] for entry in clarify}


def _crates(
    program: Program, edges: str, metadata: dict
) -> set[tuple[str, str]]:
    """The ``(name, version)`` of every crate ``cargo tree`` reaches from the
    program's packages along ``edges``, for its targets.
    """  # noqa: D205
    # A member is named with its version: a crates.io crate may share its
    # name (the `slab` allocator package and the `slab` crate).
    members = {
        package["name"]: package["version"]
        for package in metadata["packages"]
        if package["id"] in metadata["workspace_members"]
    }
    command = ["cargo", "tree", "--locked", "--prefix", "none", "--no-dedupe"]
    command += ["-e", edges, "--format", "{p}"]
    for package in program.packages:
        command += ["-p", f"{package}@{members[package]}"]
    for target in program.targets:
        command += ["--target", target]
    command += list(program.features)

    found = set()
    for line in _run(command).splitlines():
        match = re.match(r"^(\S+) v(\S+)", line)
        if match:
            found.add((match.group(1), match.group(2)))
    return found


def _source(package: dict) -> str:
    source = package.get("source")
    if source is None:
        directory = Path(package["manifest_path"]).parent
        return f"workspace: {directory.relative_to(ROOT).as_posix()}"
    if source.startswith("registry+https://github.com/rust-lang/crates.io"):
        return "crates.io"
    if source.startswith("git+"):
        # `git+URL?tag=T#COMMIT`: the repository and the commit the lock pins.
        url, _, commit = source[len("git+") :].partition("#")
        return f"git: {url.split('?')[0]} @ {commit[:12]}"
    return source


def rust_inventory(program: Program, metadata: dict) -> str:
    """The Markdown inventory of one program's crates."""
    packages: dict[tuple[str, str], dict] = {}
    for package in metadata["packages"]:
        key = (package["name"], package["version"])
        if key in packages:
            sys.exit(f"FAIL two packages are {key[0]} {key[1]}")
        packages[key] = package
    clarified = _clarified()

    linked = _crates(program, "normal,no-proc-macro", metadata)
    built = _crates(program, "normal,build", metadata)

    rows = []
    for key in sorted(linked | built):
        package = packages[key]
        license_ = package.get("license")
        if package["name"] in clarified:
            license_ = f"{clarified[package['name']]} (deny.toml)"
        elif license_ is None:
            license_ = f"file: {package.get('license_file')}"
        rows.append(
            [
                key[0],
                key[1],
                license_,
                _source(package),
                "linked" if key in linked else "build",
                package.get("links") or "",
            ]
        )

    head = ["Crate", "Version", "License", "Source", "Use", "Native library"]
    targets = ", ".join(f"`{target}`" for target in program.targets)
    summary = (
        f"{len(rows)} crates for {targets}: "
        f"{sum(row[4] == 'linked' for row in rows)} linked, "
        f"{sum(row[4] == 'build' for row in rows)} used only by the build."
    )
    body = summary + "\n\n" + _table(head, rows)
    return _document(program.title, program.description, body)


# ---- Python --------------------------------------------------------------


def _environment(machine: str) -> dict[str, str]:
    """The marker environment of CPython :data:`PYTHON` on Linux."""
    return {
        "implementation_name": "cpython",
        "implementation_version": f"{PYTHON}.0",
        "os_name": "posix",
        "platform_machine": machine,
        "platform_python_implementation": "CPython",
        "platform_release": "",
        "platform_system": "Linux",
        "platform_version": "",
        "python_full_version": f"{PYTHON}.0",
        "python_version": PYTHON,
        "sys_platform": "linux",
    }


@dataclass
class Distribution:
    name: str
    version: str
    machines: list[str] = field(default_factory=list)


def _installed(environment: Environment) -> list[Distribution]:
    """The registry distributions an installation of the environment holds
    on each machine, from its lock.
    """  # noqa: D205
    command = ["uv", "export", "--locked", "--project", environment.project]
    command += ["--format", "requirements.txt", "--no-hashes"]
    command += ["--no-annotate", "--no-header", "--no-emit-local"]
    command += list(environment.selection)

    found: dict[str, Distribution] = {}
    for line in _run(command).splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-")):
            continue
        requirement, _, marker = line.partition(";")
        name, _, version = requirement.strip().partition("==")
        for machine in MACHINES:
            if marker.strip() and not Marker(marker).evaluate(
                _environment(machine)
            ):
                continue
            entry = found.setdefault(name, Distribution(name, version))
            entry.machines.append(machine)
    return sorted(found.values(), key=lambda entry: entry.name)


def _wheel(lock: dict, distribution: Distribution) -> str:
    """The URL of the wheel of the distribution its lock names that one of
    the distribution's machines installs for CPython :data:`PYTHON`.
    """  # noqa: D205
    canonical = re.sub(r"[-_.]+", "-", distribution.name).lower()
    for package in lock["package"]:
        if package["name"] != canonical:
            continue
        if package["version"] != distribution.version:
            continue
        interpreter = "cp" + PYTHON.replace(".", "")
        for wheel in package.get("wheels", []):
            filename = wheel["url"].rsplit("/", 1)[1]
            _, _, _, tags = parse_wheel_filename(filename)
            for tag in tags:
                interpreters = {interpreter, "py3", "py" + PYTHON[0]}
                if tag.interpreter not in interpreters:
                    continue
                if tag.abi not in {interpreter, "abi3", "none"}:
                    continue
                platform = tag.platform
                if platform == "any" or any(
                    platform.endswith(machine)
                    and platform.startswith(("manylinux", "linux"))
                    for machine in distribution.machines
                ):
                    return wheel["url"]
    sys.exit(
        f"FAIL no installable wheel of {distribution.name} "
        f"{distribution.version} in {canonical}'s lock entry"
    )


def _metadata(url: str) -> email.message.Message:
    """The core metadata of the wheel at ``url`` (PEP 658)."""
    request = urllib.request.Request(
        url + ".metadata", headers={"User-Agent": "evoserve-licenses"}
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                text = response.read().decode("utf-8")
            return email.parser.Parser().parsestr(text, headersonly=True)
        except OSError as error:
            if attempt == 2:
                sys.exit(f"FAIL reading {url}.metadata: {error}")
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _license(metadata: email.message.Message) -> tuple[str, str]:
    """The declared license and the core metadata field it came from."""
    expression = metadata.get("License-Expression")
    if expression:
        return expression.strip(), "License-Expression"
    text = (metadata.get("License") or "").strip()
    if text and "\n" not in text and len(text) <= 80:
        return text, "License"
    classifiers = [
        value.split("::")[-1].strip()
        for value in metadata.get_all("Classifier") or []
        if value.startswith("License ::")
    ]
    if classifiers:
        return "; ".join(classifiers), "Classifier"
    if text:
        return text.splitlines()[0].strip()[:80] + " …", "License (text)"
    files = metadata.get_all("License-File") or []
    if files:
        # Only the license text the wheel carries names the license.
        return "the wheel's " + ", ".join(files), "License-File"
    return "not declared", ""


def python_inventory(environment: Environment) -> str:
    """The Markdown inventory of one locked environment."""
    with (ROOT / environment.project / "uv.lock").open("rb") as file:
        lock = tomllib.load(file)

    rows = []
    for distribution in _installed(environment):
        license_, declared = _license(_metadata(_wheel(lock, distribution)))
        machines = ", ".join(distribution.machines)
        rows.append(
            [
                distribution.name,
                distribution.version,
                license_,
                declared,
                machines,
            ]
        )

    head = ["Distribution", "Version", "License", "Declared by", "Machines"]
    if rows:
        body = f"{len(rows)} distributions.\n\n" + _table(head, rows)
    else:
        body = "No distribution."
    return _document(environment.title, environment.description, body)


# ---- Entry ---------------------------------------------------------------


def main() -> None:
    write = sys.argv[1:] == ["--write"]
    if sys.argv[1:] not in ([], ["--write"]):
        sys.exit(__doc__)

    metadata = json.loads(
        _run(
            [
                "cargo",
                "metadata",
                "--format-version=1",
                "--all-features",
                "--locked",
            ]
        )
    )
    documents = {
        f"{program.name}.md": rust_inventory(program, metadata)
        for program in PROGRAMS
    }
    documents.update(
        {
            f"{environment.name}.md": python_inventory(environment)
            for environment in ENVIRONMENTS
        }
    )

    stale = []
    for name, text in documents.items():
        path = INVENTORY / name
        if write:
            INVENTORY.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        elif not path.is_file() or path.read_text() != text:
            stale.append(path.relative_to(ROOT).as_posix())

    if write:
        print(f"wrote {len(documents)} inventories to docs/licenses")
    elif stale:
        sys.exit(
            "FAIL the license inventory differs from the locks: "
            + ", ".join(stale)
            + " (tools/release/licenses.py --write)"
        )
    else:
        print(f"ok    {len(documents)} license inventories match the locks")


if __name__ == "__main__":
    main()
