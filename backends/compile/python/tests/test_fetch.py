"""Pinned sources: what a pin states, staged copies, and importing packages.

A pin of Python sources states which of its directories are packages, and a
build imports them from its own staged copy of the files under their own names
(``fetch.load``). A pin of native sources states its include roots
(``fetch.includes``) and its library (``fetch.library``), per machine where its
files differ. A header set of a locked distribution is used where the
distribution installs it (``fetch.installed``). These tests stage small trees
of their own and read the packaged pins and their manifests; no pin is
fetched.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import platform
import sys

import pytest
from evoserve_compile import fetch

#: The prefix of the packages these tests stage, which no other module uses.
PREFIX = "evoserve_staged_"


@pytest.fixture
def staged(tmp_path):
    """A staged tree whose packages name one another as top-level modules."""
    first = tmp_path / "vendor" / "src" / f"{PREFIX}first"
    second = tmp_path / "vendor" / "src" / f"{PREFIX}second"
    loose = tmp_path / "vendor" / "tools" / f"{PREFIX}loose"
    for directory in (first, second, loose):
        directory.mkdir(parents=True)

    # The first package imports a module of the second, which comes later.
    (first / "__init__.py").write_text(
        f"from {PREFIX}second.value import VALUE\n"
    )
    (second / "__init__.py").write_text("")
    (second / "value.py").write_text("VALUE = 7\n")
    # A directory the pin lists no `__init__.py` of: a namespace package.
    (loose / "tool.py").write_text("NAME = 'tool'\n")

    yield tmp_path

    for name in [name for name in sys.modules if name.startswith(PREFIX)]:
        del sys.modules[name]


def pin(*packages: str) -> fetch.Pin:
    return fetch.Pin(
        name="staged",
        sha256="0" * 64,
        origin=fetch.Distribution("staged"),
        packages=packages,
    )


def test_a_pins_packages_import_from_the_staged_copy(staged):
    path = list(sys.path)

    fetch.load(
        pin(
            f"vendor/src/{PREFIX}first",
            f"vendor/src/{PREFIX}second",
            f"vendor/tools/{PREFIX}loose",
        ),
        staged,
    )

    first = sys.modules[f"{PREFIX}first"]
    assert first.VALUE == 7
    assert first.__file__ == str(
        staged / "vendor" / "src" / f"{PREFIX}first" / "__init__.py"
    )
    tool = importlib.import_module(f"{PREFIX}loose.tool")
    assert tool.NAME == "tool"
    assert sys.path == path


def test_a_package_the_process_already_imported_is_refused(staged):
    (staged / "vendor" / "src" / "json").mkdir()

    with pytest.raises(fetch.FetchError, match="already imported"):
        fetch.load(pin("vendor/src/json"), staged)


@pytest.mark.parametrize(
    "declared",
    [one for one in fetch.pins().values() if one.manifest is None],
    ids=lambda one: one.name,
)
def test_a_packaged_manifest_is_the_pins_and_holds_its_include_directories(
    declared, tmp_path
):
    # The manifest is refused unless its digest is the one the pin names.
    files = fetch.manifest(declared, tmp_path)
    if not declared.include:
        return

    # Every include directory holds files of the pin.
    for directory in fetch.includes(declared, tmp_path):
        relative = directory.relative_to(tmp_path).as_posix()
        assert any(name.startswith(f"{relative}/") for name in files), relative


def test_a_pin_without_include_directories_is_refused(tmp_path):
    with pytest.raises(fetch.FetchError, match="no include directory"):
        fetch.includes(pin(), tmp_path)


def test_a_locked_distribution_is_used_where_it_installs_a_path():
    found = fetch.installed("urllib3", "urllib3/__init__.py")

    assert found.is_file()
    with pytest.raises(fetch.FetchError, match="installs no"):
        fetch.installed("urllib3", "urllib3/absent")
    with pytest.raises(fetch.FetchError, match="has no"):
        fetch.installed("evoserve-absent-distribution", "include")


@pytest.fixture
def machine(monkeypatch):
    """Sets the machine the pins are read for, as `platform.machine` names."""

    def set_machine(name: str) -> None:
        monkeypatch.setattr(platform, "machine", lambda: name)
        fetch.pins.cache_clear()

    yield set_machine
    fetch.pins.cache_clear()


@pytest.mark.parametrize("name", ["aarch64", "x86_64"])
def test_a_pin_stated_per_machine_is_the_machines_own(machine, name, tmp_path):
    machine(name)

    nccl = fetch.pin("nccl")
    # The machine's packaged manifest verifies against the machine's identity,
    # and the library and the include roots the pin states are its files.
    files = fetch.manifest(nccl, tmp_path)
    assert nccl.library in files
    tree = nccl.directory(tmp_path)
    assert fetch.library(nccl, tree) == tree / nccl.library
    for root in fetch.includes(nccl, tree):
        relative = root.relative_to(tree).as_posix()
        assert any(file.startswith(f"{relative}/") for file in files)


def test_a_machine_a_pin_states_nothing_for_has_no_such_pin(machine):
    machine("riscv64")

    with pytest.raises(fetch.FetchError, match="aarch64"):
        fetch.pin("nccl")
    # A pin whose files are the same everywhere is every machine's.
    assert fetch.pin("deepep").include == ("deep_ep/include",)


def test_a_pin_without_a_library_refuses_to_name_one(tmp_path):
    with pytest.raises(fetch.FetchError, match="states no library"):
        fetch.library(fetch.pin("deepep"), tmp_path)


def test_a_compile_job_only_reads_the_cache_and_records_what_it_misses(
    tmp_path, monkeypatch
):
    """A compile job records what the cache of pins lacks and writes nothing.

    A process that only reads the cache records each pinned file the cache
    lacks, its published manifest first, and fails the fetch without writing
    the cache or fetching anything; a staged file is the build's own copy,
    never a link to the cached file.
    """
    listing = b"%s  data/file.h\n" % (
        hashlib.sha256(b"pinned\n").hexdigest().encode()
    )
    source = fetch.Pin(
        name="published",
        sha256=hashlib.sha256(listing).hexdigest(),
        # A documentation address (RFC 5737): a fetch that reached the network
        # would fail rather than record a miss.
        origin=fetch.Files("http://198.51.100.1/unreachable/"),
        manifest="checksums.txt",
    )
    cache = tmp_path / "pins"
    misses = tmp_path / "misses"
    monkeypatch.setattr(fetch, "_misses", None)
    fetch.read_only(misses)

    with pytest.raises(fetch.FetchError, match="only reads"):
        fetch.fetch(source, cache, ["data/file.h"])
    assert not cache.exists(), "a reading process wrote the cache"

    # The manifest provisioned: the file it lists is the next miss.
    (cache / source.sha256).mkdir(parents=True)
    (cache / source.sha256 / "checksums.txt").write_bytes(listing)
    with pytest.raises(fetch.FetchError, match="only reads"):
        fetch.fetch(source, cache, ["data/file.h"])

    recorded = [json.loads(line) for line in misses.read_text().splitlines()]
    assert recorded == [
        {"pin": "published", "files": []},
        {"pin": "published", "files": ["data/file.h"]},
    ]

    # The file provisioned: it is used from the cache, and staged as a copy.
    cached = cache / source.sha256 / "data" / "file.h"
    cached.parent.mkdir()
    cached.write_bytes(b"pinned\n")
    assert fetch.fetch(source, cache, ["data/file.h"]) == cache / source.sha256
    staged = tmp_path / "staged"
    fetch.stage(source, cache, staged, ["data/file.h"])
    (staged / "data" / "file.h").write_bytes(b"changed by the build\n")
    assert cached.read_bytes() == b"pinned\n"
