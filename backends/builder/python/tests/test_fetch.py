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
from hlse_compile import fetch

#: The prefix of the packages these tests stage, which no other module uses.
PREFIX = "hlse_staged_"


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
        fetch.installed("hlse-absent-distribution", "include")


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


@pytest.mark.parametrize("pin_name", ["trtllm-gen-fmha", "trtllm-gen-bmm"])
def test_trtllm_pins_are_declared_in_toml_manifests(pin_name):
    declared = fetch.pin(pin_name)
    assert declared.manifest == "checksums.txt"
    assert declared.listing == ""
    assert len(declared.sha256) == 64
    assert isinstance(declared.origin, fetch.Files)
    assert declared.origin.base.startswith("https://")
    assert declared.origin.base.endswith("/")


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


class _Flaky:
    """A repository whose connections break partway through a file's body.

    Each request for a file is answered with the whole file's length, and the
    first ``breaks`` of them end the connection after ``cut`` bytes of the body;
    a request with a ``Range`` is answered with that range (206).
    """

    def __init__(self, files: dict[str, bytes], breaks: int, cut: int):
        import http.server
        import threading

        self.requests: list[str | None] = []
        flaky = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def do_GET(self):
                body = files[self.path.lstrip("/")]
                wanted = self.headers.get("Range")
                flaky.requests.append(wanted)
                start = int(wanted[len("bytes=") : -1]) if wanted else 0
                rest = body[start:]
                self.send_response(206 if wanted else 200)
                self.send_header("Content-Length", str(len(rest)))
                self.end_headers()
                if breaks > len(flaky.requests) - 1:
                    self.wfile.write(rest[:cut])
                    self.wfile.flush()
                    self.close_connection = True
                    self.connection.shutdown(2)
                    return
                self.wfile.write(rest)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def test_a_file_whose_connection_breaks_is_resumed_until_it_verifies(
    tmp_path, monkeypatch
):
    """A transient network error never fails a pin's provisioning.

    A connection that breaks while a file's body streams, as a truncated
    download does (``IncompleteRead``), is asked again for the rest of the
    file, after a pause, until the file is whole and verifies against the
    manifest's digest.
    """
    import time

    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    body = bytes(range(256)) * 4096
    repository = _Flaky({"lib/kernel.so": body}, breaks=2, cut=100_000)
    try:
        pin = fetch.Pin(
            name="flaky", sha256="0" * 64, origin=fetch.Files(repository.base)
        )
        digest = hashlib.sha256(body).hexdigest()
        pin.origin.fetch(pin, tmp_path, {"lib/kernel.so": digest}, 1)
    finally:
        repository.close()

    assert (pin.directory(tmp_path) / "lib/kernel.so").read_bytes() == body
    # Each break is followed by one request for the rest of the file.
    first, *resumed = repository.requests
    assert first is None
    assert len(resumed) == 2
    assert all(wanted.startswith("bytes=") for wanted in resumed)


def test_filtered_header_rejects_missing_markers():
    """Missing table markers fail loudly instead of truncating."""
    from hlse_compile import trtllm

    with pytest.raises(ValueError, match="missing expected marker"):
        trtllm.filtered_header("namespace x { }\n", [])
    with pytest.raises(ValueError, match="missing closing"):
        trtllm.filtered_header(
            "static constexpr size_t tllmGenBatchedGemmListLen = 0;\n", []
        )


def test_place_uses_digest_named_part_file_and_resumes_across_restarts(
    tmp_path,
):
    """Interrupted downloads keep ``.<digest>.part`` for restart resume."""
    body = b"abcdefghij" * 20_000
    digest = hashlib.sha256(body).hexdigest()
    target = tmp_path / "lib" / "blob.bin"
    part = target.parent / f".{digest}.part"

    # First attempt writes the first half and aborts (simulating process kill).
    half = len(body) // 2

    def interrupted_write(staged):
        assert staged == part
        staged.write_bytes(body[:half])
        raise RuntimeError("simulated interruption")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        fetch._place(target, interrupted_write, digest, "test-url")

    assert part.is_file()
    assert part.read_bytes() == body[:half]
    assert not target.exists()

    # Second attempt resumes from the digest-named partial file and cleans up.
    seen_offset = []

    def resumed_write(staged):
        assert staged == part
        seen_offset.append(staged.stat().st_size)
        with staged.open("ab") as stream:
            stream.write(body[half:])

    fetch._place(target, resumed_write, digest, "test-url")
    assert seen_offset == [half]
    assert target.read_bytes() == body
    assert not part.exists()

    # Digest mismatch removes the corrupt partial file.
    bad_target = tmp_path / "lib" / "bad.bin"
    bad_part = bad_target.parent / f".{digest}.part"
    with pytest.raises(fetch.FetchError, match="has sha256"):
        fetch._place(
            bad_target,
            lambda staged: staged.write_bytes(b"corrupt"),
            digest,
            "bad-url",
        )
    assert not bad_part.exists()
    assert not bad_target.exists()


def test_place_keeps_lock_inode_and_serializes_concurrent_same_digest_targets(
    tmp_path,
):
    """Concurrent same-digest writers serialize on one persistent lock inode."""
    import concurrent.futures
    import threading
    import time

    body = b"shared-content-block-" * 4096
    digest = hashlib.sha256(body).hexdigest()
    out_dir = tmp_path / "shared"
    lock_path = out_dir / f".{digest}.lock"
    active_lock = threading.Lock()
    active_writers = 0
    max_concurrent = 0
    observed_inodes: set[int] = set()

    def place_one(index: int) -> None:
        nonlocal active_writers, max_concurrent
        target = out_dir / f"file_{index}.bin"

        def slow_write(staged):
            nonlocal active_writers, max_concurrent
            with active_lock:
                active_writers += 1
                max_concurrent = max(max_concurrent, active_writers)
                observed_inodes.add(lock_path.stat().st_ino)
            try:
                # Split the write so any flock bypass overlaps immediately.
                mid = len(body) // 2
                staged.write_bytes(body[:mid])
                time.sleep(0.005)
                with staged.open("ab") as stream:
                    stream.write(body[mid:])
            finally:
                with active_lock:
                    active_writers -= 1

        fetch._place(target, slow_write, digest, f"worker-{index}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(place_one, i) for i in range(16)]
        for future in futures:
            future.result()

    assert max_concurrent == 1, f"flock did not serialize: {max_concurrent}"
    assert len(observed_inodes) == 1, f"lock inode churned: {observed_inodes}"
    assert lock_path.is_file()
    assert not (out_dir / f".{digest}.part").exists()
    for i in range(16):
        assert (out_dir / f"file_{i}.bin").read_bytes() == body
