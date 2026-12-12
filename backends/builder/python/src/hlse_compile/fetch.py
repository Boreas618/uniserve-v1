"""Pinned third-party sources: fetch, verify, cache and stage them.

A kernel package that builds against code it does not own -- TensorRT-LLM's
trtllm-gen kernel libraries, DeepEP's dispatch and combine kernels, NCCL's
device-API headers, FlashInfer's MegaMoE kernel -- names that code by a **pin**
instead of carrying a copy. Every pin is one data file of this package,
``pins/<name>.toml``, and is addressed the same way:

- its identity is the sha256 of a **manifest**, one ``<sha256>  <path>`` line
  per file;
- the manifest is either published beside the files (trtllm-gen's
  ``checksums.txt``, named by the pin's ``manifest``) or kept in this package
  (``pins/<name>.sha256``);
- every file is verified against the manifest before it is used, and kept in
  the compile cache's store of pins under ``<identity>/<path>``, so a cached
  file is reused offline and a file that does not verify is fetched again.

What differs between pins is only where a file comes from, the pin's
``[origin]``: a repository that serves each file under a base URL (``files``),
one archive whose own sha256 is pinned (``archive``, ``archive_sha256``), or a
distribution this environment's lock installs (``distribution``).

A pin of Python sources states the directories among its files that are
packages a build imports under their own names (``packages``), and
:func:`load` imports them from a build's staged copy of the files.

A header set that a distribution of this environment's lock installs (ATen's
headers in ``torch``, CUTLASS in ``flashinfer-python``) is used where the
distribution installs it (:func:`installed`) rather than pinned again: the
lock fixes the distribution's content by its wheel's hash, and the package
that includes it names the distribution in its manifest's ``[toolchain]
packages``.

A pin of C++ sources states what a compilation against it is given, so no
build restates the layout of a tree it does not own: the directories of its
files that are include roots (``include``, :func:`includes`), the shared
library among its files a module that calls it links against (``library``,
:func:`library`; the module then needs the library by the soname the file
states), and how upstream compiles its sources (``[compile]``, options of a
translation unit of :class:`hlse_compile.cuda.Unit`, each with its
provenance in the data file).

A pin whose files differ between machines, as a native library does, states
its identity and origin per machine (``[machine.<name>]``, by the name
:func:`platform.machine` gives), each with its own packaged manifest
``pins/<name>.<machine>.sha256``; a machine the pin states nothing for has no
such pin.

The cache is the compile cache's: a build is passed its root in its request
(:attr:`hlse_compile.request.Request.cache`), and ``python -m hlse_compile
provision PIN --cache DIR`` fills it. A compile job runs a package's code, and
the cache is shared by every compile job of the host, so a job only reads it
(:func:`read_only`): a file it lacks is a miss, which the job records and fails
with, and the compile cache provisions what the job missed, running nothing of
the package, and runs the job again. Every file a job uses is therefore one
``provision`` verified when it wrote it, and none a job can change after
another verified it.
"""

from __future__ import annotations

import ast
import concurrent.futures
import dataclasses
import fcntl
import functools
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.resources
import importlib.util
import json
import os
import platform
import shutil
import sys
import tempfile
import time
import tomllib
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import patch_ng
import urllib3

#: How a file is asked for: a reset connection or a server error is asked for
#: again, with a growing pause, and a refusal of the file (another 4xx) is the
#: repository's response, which asking again repeats.
RETRIES = urllib3.Retry(
    total=5, backoff_factor=1, status_forcelist=(500, 502, 503, 504)
)

#: The seconds one request may take to connect, and to deliver each read.
TIMEOUT = urllib3.Timeout(connect=30, read=120)

#: The seconds one file's fetch goes on through transient network errors: a
#: connection that breaks while the body streams, a read that times out, or a
#: server that keeps failing past :data:`RETRIES`. Each such error resumes the
#: body from the bytes already written (an HTTP range request), or fetches it
#: again where the server serves no range, after a pause that grows from one
#: second to :data:`PAUSE_MAX`; only an error that persists this long fails the
#: fetch, so a transient one never fails a start or an update.
PATIENCE = 900.0

#: The longest pause between two attempts of one file's fetch.
PAUSE_MAX = 30.0


class FetchError(RuntimeError):
    """A pinned source cannot be fetched, verified or staged."""


#: The file this process records each miss of the cache in, one JSON object a
#: line (``{"pin": name, "files": [path, ...]}``, no files for the pin's
#: published manifest alone), when it only reads the cache (:func:`read_only`);
#: ``None`` for a process that writes the cache (``provision``).
_misses: Path | None = None


def read_only(misses: Path) -> None:
    """Makes this process a reader of the cache of pins alone.

    From now on a pinned file the cache lacks, or holds with other content
    than its manifest states, is a miss: it is appended to ``misses`` and the
    fetch fails, so the compile cache, which reads ``misses`` once the
    process ended, can provision it and run the process again.
    """
    global _misses
    _misses = misses


def _miss(
    misses: Path, source: Pin, cache: Path, names: Iterable[str]
) -> FetchError:
    """Records in ``misses`` a miss of ``names`` of ``source`` (its
    published manifest alone when none) and returns the error the fetch fails
    with.
    """  # noqa: D205
    names = sorted(names)
    with misses.open("a") as record:
        record.write(json.dumps({"pin": source.name, "files": names}) + "\n")
    what = f"{len(names)} files" if names else "the manifest"
    return FetchError(
        f"{what} of the {source.name} pin are not in the cache of pins at "
        f"{source.directory(cache)}, which a compile job only reads; the "
        "compile cache provisions them and runs the job again"
    )


@dataclasses.dataclass(frozen=True)
class Pin:
    """One pinned source, as its data file states it."""

    #: The name packages and the command line use.
    name: str
    #: The sha256 of the manifest, which identifies the pin and names its cache
    #: directory.
    sha256: str
    #: Where the files come from.
    origin: Files | Archive | Distribution
    #: The manifest's name in the origin, for a manifest published beside the
    #: files; ``None`` keeps it in this package as ``pins/<name>.sha256``.
    manifest: str | None = None
    #: The directories of the pin's files that are Python packages, each
    #: imported under its directory's name (:func:`load`).
    packages: tuple[str, ...] = ()
    #: The file name of a packaged manifest in ``pins/``: ``<name>.sha256``,
    #: or ``<name>.<machine>.sha256`` for a pin stated per machine.
    listing: str = ""
    #: The directories of the pin's files that are include roots
    #: (:func:`includes`).
    include: tuple[str, ...] = ()
    #: The pin's shared library a module that calls it links against
    #: (:func:`library`), a manifest path; ``None`` for a pin with none.
    library: str | None = None
    #: How upstream compiles the pin's sources: the options of a translation
    #: unit of :class:`hlse_compile.cuda.Unit`.
    compile: dict[str, Any] = dataclasses.field(default_factory=dict)

    def directory(self, cache: Path) -> Path:
        """The pin's cache directory, content-addressed by its manifest."""
        return cache / self.sha256


@dataclasses.dataclass(frozen=True)
class Files:
    """A repository serving each file of the manifest at ``<base><path>``."""

    base: str

    def fetch(
        self, pin: Pin, cache: Path, wanted: dict[str, str], jobs: int
    ) -> None:
        workers = max(1, jobs)
        failures: list[str] = []
        with (
            urllib3.PoolManager(
                num_pools=workers,
                maxsize=workers,
                retries=RETRIES,
                timeout=TIMEOUT,
            ) as http,
            concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool,
        ):

            def one(name: str, digest: str) -> None:
                url = self.base + name
                _place(
                    pin.directory(cache) / name,
                    lambda staged: _download(url, staged, http=http),
                    digest,
                    url,
                )

            futures = [
                pool.submit(one, name, digest)
                for name, digest in wanted.items()
            ]
            for future in concurrent.futures.as_completed(futures):
                try:
                    future.result()
                except FetchError as error:
                    failures.append(str(error))
        if failures:
            raise FetchError(
                f"{len(failures)} of {len(wanted)} files did not verify:\n"
                + "\n".join(failures[:10])
            )


@dataclasses.dataclass(frozen=True)
class Archive:
    """One zip archive (a wheel, say) whose own sha256 is pinned.

    The manifest's paths are members of it. The archive is read once and not
    kept: only the files the manifest lists enter the cache.
    """

    url: str
    sha256: str

    def fetch(
        self, pin: Pin, cache: Path, wanted: dict[str, str], jobs: int
    ) -> None:
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache, prefix=".") as scratch:
            archive = Path(scratch) / "archive.zip"
            _download(self.url, archive)
            _verified(archive, self.sha256, self.url)
            with zipfile.ZipFile(archive) as members:
                for name, digest in wanted.items():
                    try:
                        data = members.read(name)
                    except KeyError:
                        raise FetchError(
                            f"{self.url} has no member {name}"
                        ) from None
                    _place(
                        pin.directory(cache) / name,
                        lambda staged, data=data: staged.write_bytes(data),
                        digest,
                        f"{self.url}!{name}",
                    )


@dataclasses.dataclass(frozen=True)
class Distribution:
    """A distribution this environment's lock installs.

    The manifest's paths are relative to its installation root
    (``site-packages``); the manifest's digests fix its content, so a
    distribution of another version that changed a pinned file is refused.
    """

    name: str

    def fetch(
        self, pin: Pin, cache: Path, wanted: dict[str, str], jobs: int
    ) -> None:
        installed = _distribution(self.name)
        root = Path(installed.locate_file(""))
        for name, digest in wanted.items():
            if not (root / name).is_file():
                raise FetchError(
                    f"{self.name} {installed.version} has no {name}"
                )
            _place(
                pin.directory(cache) / name,
                lambda staged, name=name: shutil.copyfile(root / name, staged),
                digest,
                f"{self.name} {installed.version}: {name}",
            )


def _distribution(name: str) -> importlib.metadata.Distribution:
    """The installed distribution ``name``, refused when it is absent."""
    try:
        return importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        raise FetchError(
            f"{sys.executable} has no {name} distribution"
        ) from None


def installed(distribution: str, path: str) -> Path:
    """Where a distribution of this environment's lock installs ``path``.

    ``path`` is relative to the distribution's installation root
    (``site-packages``), such as ``torch/include`` of ``torch``: a header set a
    package compiles against in place. A distribution the environment lacks,
    or one that installs no such path, is refused.
    """
    found = _distribution(distribution)
    located = Path(found.locate_file(path))
    if not located.exists():
        raise FetchError(f"{distribution} {found.version} installs no {path}")
    return located


def _origin(stated: dict[str, str]) -> Files | Archive | Distribution:
    if "files" in stated:
        return Files(stated["files"])
    if "archive" in stated:
        return Archive(stated["archive"], stated["archive_sha256"])
    return Distribution(stated["distribution"])


@functools.cache
def _declared() -> dict[str, dict[str, Any]]:
    """Every pin's data file, by the pin's name."""
    declared = importlib.resources.files(__package__).joinpath("pins")
    return {
        entry.name.removesuffix(".toml"): tomllib.loads(entry.read_text())
        for entry in declared.iterdir()
        if entry.name.endswith(".toml")
    }


def _pin(name: str, stated: dict[str, Any], machine: str) -> Pin | None:
    """The pin a data file states for ``machine``, or ``None`` when it states
    its files per machine and none for this one.
    """  # noqa: D205
    listing = f"{name}.sha256"
    machines = stated.get("machine")
    if machines is not None:
        if machine not in machines:
            return None
        stated = {**stated, **machines[machine]}
        listing = f"{name}.{machine}.sha256"
    return Pin(
        name=name,
        sha256=stated["sha256"],
        origin=_origin(stated["origin"]),
        manifest=stated.get("manifest"),
        packages=tuple(stated.get("packages", ())),
        listing=listing,
        include=tuple(stated.get("include", ())),
        library=stated.get("library"),
        compile=dict(stated.get("compile", {})),
    )


def _ast_string_value(expr: ast.expr | None) -> str | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    # Extract the static default from `os.environ.get("ENV_VAR", "default")`
    # without consulting the host environment so pinned metadata stays pure.
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "get"
        and len(expr.args) == 2
        and isinstance(expr.args[0], ast.Constant)
        and isinstance(expr.args[0].value, str)
        and isinstance(expr.args[1], ast.Constant)
        and isinstance(expr.args[1].value, str)
    ):
        return expr.args[1].value
    return None


def _ast_string_constants(
    source: Path, class_name: str | None = None
) -> dict[str, str]:
    """Read top-level or class-level string constants from a Python file.

    Uses AST parsing to avoid importing modules (such as ``flashinfer``) whose
    top-level package pulls in runtime dependencies outside the minimal compile
    environment.
    """
    tree = ast.parse(source.read_text(), filename=str(source))
    nodes = tree.body
    if class_name is not None:
        nodes = []
        for item in tree.body:
            if isinstance(item, ast.ClassDef) and item.name == class_name:
                nodes = item.body
                break
    values: dict[str, str] = {}
    for stmt in nodes:
        name: str | None = None
        value: ast.expr | None = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(
            stmt.target, ast.Name
        ):
            name, value = stmt.target.id, stmt.value
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            name, value = stmt.targets[0].id, stmt.value
        resolved = _ast_string_value(value)
        if name is not None and resolved is not None:
            values[name] = resolved
    return values


def _flashinfer_trtllm_pins() -> dict[str, Pin]:
    """Resolve trtllm-gen artifact pins from locked ``flashinfer-python``."""
    artifacts = installed("flashinfer-python", "flashinfer/artifacts.py")
    loader = installed("flashinfer-python", "flashinfer/jit/cubin_loader.py")
    repo = _ast_string_constants(loader).get("FLASHINFER_CUBINS_REPOSITORY")
    if not repo:
        raise FetchError(
            f"{loader} does not define FLASHINFER_CUBINS_REPOSITORY"
        )
    if not repo.endswith("/"):
        repo += "/"
    paths = _ast_string_constants(artifacts, "ArtifactPath")
    hashes = _ast_string_constants(artifacts, "CheckSumHash")
    resolved: dict[str, Pin] = {}
    for pin_name, attr in (
        ("trtllm-gen-fmha", "TRTLLM_GEN_FMHA"),
        ("trtllm-gen-bmm", "TRTLLM_GEN_BMM"),
    ):
        rel = paths.get(attr)
        digest = hashes.get(attr)
        if not rel or not digest:
            raise FetchError(
                f"{artifacts} does not define ArtifactPath.{attr} / "
                f"CheckSumHash.{attr}"
            )
        base = repo + rel.lstrip("/")
        if not base.endswith("/"):
            base += "/"
        resolved[pin_name] = Pin(
            name=pin_name,
            sha256=digest,
            origin=Files(base),
            manifest="checksums.txt",
        )
    return resolved


@functools.cache
def pins() -> dict[str, Pin]:
    """Every pin this package declares for this machine, by name."""
    found = {
        name: _pin(name, stated, platform.machine())
        for name, stated in _declared().items()
    }
    resolved = {name: one for name, one in found.items() if one is not None}
    resolved.update(_flashinfer_trtllm_pins())
    return resolved


def pin(name: str) -> Pin:
    """The pin of a name, or a refusal naming the known ones."""
    try:
        return pins()[name]
    except KeyError:
        machines = _declared().get(name, {}).get("machine")
        if machines is not None:
            raise FetchError(
                f"the {name} pin states no files for {platform.machine()}; "
                f"its machines are {sorted(machines)}"
            ) from None
        raise FetchError(
            f"no pin {name!r}; the pins are {sorted(pins())}"
        ) from None


def library(source: Pin, tree: Path) -> Path:
    """The pin's shared library under ``tree``, which a module that calls it
    links against; a refusal for a pin that states none.

    ``tree`` holds the pin's files under their manifest paths, as for
    :func:`includes`: the pin's cache directory (``source.directory(cache)``,
    filled by :func:`fetch`) or a build's staged copy.
    """  # noqa: D205
    if source.library is None:
        raise FetchError(f"the {source.name} pin states no library")
    return tree / source.library


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_manifest(text: str, where: str) -> dict[str, str]:
    """A manifest's files: each path with its sha256."""
    files: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, name = line.partition(" ")
        name = name.strip()
        if not name or len(digest) != 64:
            raise FetchError(f"{where}: cannot read the line {line!r}")
        files[name] = digest
    if not files:
        raise FetchError(f"{where}: the manifest lists no file")
    return files


def _download(
    url: str,
    destination: Path,
    *,
    http: urllib3.PoolManager | None = None,
) -> None:
    """Fetches ``url`` into ``destination`` whole.

    Each request follows the :data:`RETRIES` policy, and a transient error
    (:class:`urllib3.exceptions.HTTPError`: a connection broken or timed out
    while the body streams, retries exhausted) resumes the body where it broke,
    for :data:`PATIENCE` seconds. A response the repository gives (a status
    other than a success) fails at once: asking again repeats it.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + PATIENCE
    pause = 1.0

    def run_with(client: urllib3.PoolManager) -> None:
        nonlocal pause
        while True:
            try:
                _transfer(client, url, destination)
                return
            except urllib3.exceptions.HTTPError as error:
                if time.monotonic() + pause > deadline:
                    raise FetchError(
                        f"fetching {url}: {error}, for {PATIENCE:.0f} s"
                    ) from error
                written = (
                    destination.stat().st_size if destination.exists() else 0
                )
                print(
                    f"fetching {url} broke ({error}); resuming at {written}"
                    f" bytes in {pause:.0f} s",
                    file=sys.stderr,
                )
                time.sleep(pause)
                pause = min(pause * 2, PAUSE_MAX)

    if http is not None:
        run_with(http)
    else:
        with urllib3.PoolManager(retries=RETRIES, timeout=TIMEOUT) as owned:
            run_with(owned)


#: Bytes written between stderr progress heartbeats during streaming downloads.
_PROGRESS_STEP_BYTES = 1 << 20


def _part_path(destination: Path, digest: str) -> Path:
    """Deterministic content-digest partial file path beside ``destination``."""
    return destination.parent / f".{digest}.part"


def _lock_path(destination: Path, digest: str) -> Path:
    """Advisory lock file serializing writers for ``digest``."""
    return destination.parent / f".{digest}.lock"


def _transfer(http: urllib3.PoolManager, url: str, destination: Path) -> None:
    """One request of ``url`` that continues ``destination`` from its length.

    A file with bytes already written asks for the rest (``Range``): a partial
    response (206) appends to them, a whole one (200, a server that serves no
    range) writes the file again, and 416 (the range starts at the end) leaves
    a complete file as it is; whatever the bytes, the caller verifies them
    against the manifest's digest before the file is used.
    """
    written = destination.stat().st_size if destination.exists() else 0
    headers = {"Range": f"bytes={written}-"} if written else {}
    response = http.request("GET", url, headers=headers, preload_content=False)
    try:
        if written and response.status == 416:
            return
        if response.status == 206 and written:
            mode = "ab"
            total = written
        elif response.status == 200:
            mode = "wb"
            total = 0
        else:
            raise FetchError(f"fetching {url}: HTTP {response.status}")
        next_report = total + _PROGRESS_STEP_BYTES
        with destination.open(mode) as stream:
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                stream.write(chunk)
                total += len(chunk)
                if total >= next_report:
                    print(
                        f"fetching {destination.name}: {total} bytes",
                        file=sys.stderr,
                        flush=True,
                    )
                    next_report = total + _PROGRESS_STEP_BYTES
        print(
            f"fetched {destination.name}: {total} bytes",
            file=sys.stderr,
            flush=True,
        )
    finally:
        response.release_conn()


def _verified(path: Path, digest: str, where: str) -> None:
    actual = sha256_of_file(path)
    if actual != digest:
        path.unlink(missing_ok=True)
        raise FetchError(
            f"{where} has sha256 {actual}, the manifest says {digest}"
        )


def _place(
    path: Path, write: Callable[[Path], None], digest: str, where: str
) -> None:
    """Writes one cached file through ``write``, verified before it is visible.

    The in-progress file is named deterministically by its expected content
    digest (``.<digest>.part``) under a persistent advisory file lock
    (``.<digest>.lock``) so interrupted downloads resume across process restarts
    instead of starting over in random temporary files, while concurrent writers
    targeting the same digest always serialize on the same lock inode and never
    corrupt the shared partial file. The partial file is removed after atomic
    placement or on digest mismatch, and preserved on transient interruption for
    resume; the lock file is kept in place (never unlinked while active).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = _part_path(path, digest)
    lock_file = _lock_path(path, digest)
    with lock_file.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            if path.is_file() and sha256_of_file(path) == digest:
                staged.unlink(missing_ok=True)
                return
            write(staged)
            _verified(staged, digest, where)
            with staged.open("rb") as handle:
                os.fsync(handle.fileno())
            staged.replace(path)
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def manifest(source: Pin, cache: Path, offline: bool = False) -> dict[str, str]:
    """The pin's files with their sha256, from a manifest verified by the pin.

    A packaged manifest is read from ``pins/``; a published one is cached as
    ``<identity>/<manifest>`` and fetched when the cache holds no verifying
    copy.
    """
    if source.manifest is None:
        packaged = importlib.resources.files(__package__).joinpath(
            "pins", source.listing
        )
        data = packaged.read_bytes()
        if hashlib.sha256(data).hexdigest() != source.sha256:
            raise FetchError(
                f"{packaged} is not the manifest the {source.name} pin names "
                f"({source.sha256})"
            )
        return parse_manifest(data.decode(), str(packaged))

    path = source.directory(cache) / source.manifest
    if not (path.is_file() and sha256_of_file(path) == source.sha256):
        if _misses is not None:
            raise _miss(_misses, source, cache, [])
        if offline:
            raise FetchError(
                f"{source.name} is not cached at {source.directory(cache)}"
            )
        if not isinstance(source.origin, Files):
            raise FetchError(
                f"{source.name} publishes its manifest, and only a repository "
                "of files publishes one"
            )
        url = source.origin.base + source.manifest
        _place(path, lambda staged: _download(url, staged), source.sha256, url)
    return parse_manifest(path.read_text(), str(path))


def cached(source: Pin, cache: Path, files: dict[str, str]) -> set[str]:
    """The files of ``files`` the cache already holds and verifies."""
    root = source.directory(cache)
    return {
        name
        for name, digest in files.items()
        if (root / name).is_file() and sha256_of_file(root / name) == digest
    }


def fetch(
    source: Pin,
    cache: Path,
    names: Iterable[str] | None = None,
    jobs: int = 1,
    offline: bool = False,
) -> Path:
    """Makes the cache hold verified copies of a pin's files.

    ``names`` are manifest paths, every file of the pin when ``None``; ``jobs``
    files are fetched at once. Returns the pin's cache directory.
    """
    files = manifest(source, cache, offline)
    selected = list(files) if names is None else list(names)
    unknown = [name for name in selected if name not in files]
    if unknown:
        raise FetchError(
            f"the {source.name} pin has no {', '.join(unknown[:5])}"
        )
    wanted = {name: files[name] for name in selected}
    missing = {
        name: digest
        for name, digest in wanted.items()
        if name not in cached(source, cache, {name: digest})
    }
    if missing:
        if _misses is not None:
            raise _miss(_misses, source, cache, missing)
        # A local installation is no network fetch: offline does not refuse it.
        if offline and not isinstance(source.origin, Distribution):
            raise FetchError(
                f"{len(missing)} {source.name} files are not cached at "
                f"{source.directory(cache)}"
            )
        source.origin.fetch(source, cache, missing, jobs)
    return source.directory(cache)


def stage(
    source: Pin,
    cache: Path,
    out: Path,
    names: Iterable[str],
) -> list[str]:
    """Stages cached files of a pin into ``out`` under their manifest paths.

    A staged file is a copy of the build's own, never a link to the cached
    one: a build writes its own directories, and a link would let it change the
    file the cache holds for every other build, as a patch of the staged copy
    would.
    """
    staged: list[str] = []
    for name in names:
        cached_file = source.directory(cache) / name
        if not cached_file.is_file():
            raise FetchError(
                f"{name} is not in the {source.name} cache; fetch it first"
            )
        destination = out / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.unlink(missing_ok=True)
        shutil.copyfile(cached_file, destination)
        staged.append(name)
    return staged


def load(source: Pin, tree: Path) -> None:
    """Imports the pin's packages from a staged copy of its files.

    ``tree`` holds the pin's files under their manifest paths (:func:`stage`).
    Each of the pin's ``packages`` is imported under its directory's name: the
    standard path finder looks for it with that directory's parent as its only
    location, and every package enters :data:`sys.modules` before any of them
    runs, so their imports of one another (sources that name their siblings as
    top-level modules) resolve to the staged copy. Nothing is added to the
    interpreter's search path. A directory whose ``__init__.py`` the pin does
    not list is a namespace package: the modules the pin lists import without
    the package code it leaves out.

    A name the process has already imported is refused, since that module is
    not the staged copy.
    """
    found = []
    for package in source.packages:
        directory = tree / package
        name = directory.name
        if name in sys.modules:
            imported = getattr(sys.modules[name], "__file__", None)
            raise FetchError(
                f"the {source.name} pin's package {name} is already imported "
                f"from {imported}"
            )
        spec = importlib.machinery.PathFinder.find_spec(
            name, [str(directory.parent)]
        )
        if spec is None:
            raise FetchError(
                f"the {source.name} pin's package {package} is not staged "
                f"under {tree}"
            )
        found.append((spec, importlib.util.module_from_spec(spec)))

    # Every package is entered before any runs: a package's code may import
    # a sibling that comes later in the list.
    for spec, module in found:
        sys.modules[spec.name] = module
    for spec, module in found:
        spec.loader.exec_module(module)


def includes(source: Pin, tree: Path) -> list[Path]:
    """The include directories of a pin's files under ``tree``, in its order.

    ``tree`` holds the pin's files under their manifest paths: the pin's cache
    directory (:func:`fetch`) or a build's staged copy (:func:`stage`). A pin
    that states no include directory holds no header set and is refused.
    """
    if not source.include:
        raise FetchError(
            f"the {source.name} pin states no include directory of its files"
        )
    return [tree / directory for directory in source.include]


def apply_patch(root: Path, patch: Path) -> None:
    """Applies a unified diff to files under ``root``.

    The diff names files as ``a/<path>`` and ``b/<path>`` relative to ``root``.
    A pinned source is known byte for byte, so a diff that does not apply is a
    wrong pin or a wrong patch, and the build refuses it.
    """
    parsed = patch_ng.fromfile(str(patch))
    if not parsed or not parsed.apply(strip=1, root=str(root)):
        raise FetchError(
            f"{patch} does not apply to the pinned files under {root}"
        )


def describe(
    source: Pin, cache: Path, files: dict[str, str]
) -> dict[str, object]:
    """What a caller needs to know about a pin."""
    return {
        "pin": source.name,
        "sha256": source.sha256,
        "cache": str(source.directory(cache)),
        "files": len(files),
        "cached": len(cached(source, cache, files)),
    }
