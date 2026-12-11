"""The toolchain description: what this environment compiles with.

The compile cache reads this description once per environment, by running
``hlse-compile toolchain --json``, and hands the part a build needs
back to every compilation in its request (:mod:`hlse_compile.request`),
so a compile script never looks a compiler up itself.

Every entry is resolved through a declared mechanism, never by guessing a path:

- the Python distributions of this environment, and the versions of the two
  Python compilers among them (Triton and the CuTe DSL), through
  :mod:`importlib.metadata`;
- the compile driver itself (this package) as the digest of its files, read
  through :mod:`importlib.resources`: a module is stored under the driver it
  was built through, so an edited driver or pin is another identity;
- the built-in kernel package's shared sources (the ``hlse_kernels``
  library of ``backends/builder/python/kernels``, which its kernel sources
  import and compile against) as the digest of their files, read the same
  way, so an edit of what a source imports or includes is another identity
  too, and as the directory of the C ABI headers the library ships, which
  every native compilation includes;
- the CUDA toolkit of the release this environment's lock fixes (the release
  of the locked ``nvidia-cuda-runtime`` distribution, such as ``13.0``),
  through the ``cudart-<release>`` and ``cuda-<release>`` pkg-config modules
  NVIDIA's distribution packages register; nvcc's own version is read from the
  macros it predefines (``__CUDACC_VER_MAJOR__`` and its two siblings), not from
  the text of ``--version``;
- cuDNN of the release this environment's lock fixes (the major release of the
  locked ``nvidia-cudnn-cu13`` distribution), as the host's distribution package
  installs it on the default search paths: the host C++ compiler finds its
  header, whose macros state the version, and resolves its library, the file
  the serving process's loader opens by the same search;
- the host C++ compiler, the program ``c++`` names on this host's search path,
  resolved once to the file it runs.

A toolchain this host lacks is described as missing, with the reason, rather
than failing the description: a host without a CUDA toolkit still compiles
Triton packages, and only a build that needs the missing toolchain fails.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import importlib.metadata
import importlib.resources
import json
import pathlib
import re
import shutil
import subprocess
import sys
import sysconfig
import urllib.parse
from importlib.resources.abc import Traversable
from typing import Any

#: The distribution whose release fixes the CUDA toolkit this environment
#: compiles with: the CUDA runtime the locked compilers and libraries are built
#: against.
CUDA_RUNTIME = "nvidia-cuda-runtime"

#: The distributions of the two Python compilers.
TRITON = "triton"
CUTE_DSL = "nvidia-cutlass-dsl"

#: The distribution whose major release fixes the cuDNN this environment
#: compiles against, and the header and library of that release's distribution
#: package.
CUDNN = "nvidia-cudnn-cu13"
CUDNN_HEADER = "cudnn_version.h"
CUDNN_LIBRARY = "libcudnn.so"

#: The program that names the host C++ compiler, as POSIX systems install it.
HOST_COMPILER = "c++"

#: The kernel packages' shared sources, a library this environment installs.
KERNELS = "hlse_kernels"

#: The directory of that library which holds its C ABI headers.
INCLUDE = "include"

#: The self-digested editable packages whose full source trees are already
#: hashed directly by ``driver``/``drivers`` and ``kernels``.
_SELF_DIGESTED_PACKAGES = ("hlse_compile", KERNELS)

#: Per-compiler-kind driver file classifications inside ``hlse_compile``.
#: Any file not listed here (and not under ``pins/``) is included in every kind
#: so newly added shared helpers fail closed rather than escaping cache keys.
_COMMON_DRIVER_FILES = frozenset(
    {"__init__.py", "__main__.py", "request.py", "targets.toml", "toolchain.py"}
)
_TRITON_DRIVER_FILES = frozenset({"triton.py"})
_CUDA_SHARED_DRIVER_FILES = frozenset({"cuda.py", "pdl.py", "fetch.py"})
_CUTE_DSL_DRIVER_FILES = frozenset({"cute_dsl.py"})
_NVCC_DRIVER_FILES = frozenset({"trtllm.py"})
_KNOWN_DRIVER_FILES = (
    _COMMON_DRIVER_FILES
    | _TRITON_DRIVER_FILES
    | _CUDA_SHARED_DRIVER_FILES
    | _CUTE_DSL_DRIVER_FILES
    | _NVCC_DRIVER_FILES
)

#: Pattern matching a uv/pip long-path POSIX ``/bin/sh`` exec wrapper whose
#: second line names the virtual environment's interpreter.
_SH_EXEC_RE = re.compile(
    rb"^'''exec' ['\"]([^'\"]+)['\"] \"\$0\" \"\$@\"\r?\n' '''(?:\r?\n|$)"
)


@dataclasses.dataclass(frozen=True)
class HostCompiler:
    """The host C++ compiler used by nvcc (``-ccbin``) and host C++ builds."""

    path: str
    version: str


@dataclasses.dataclass(frozen=True)
class Cuda:
    """The CUDA toolkit a build compiles CUDA C++ with.

    Every path is absolute. ``version`` is nvcc's release and build, such as
    ``13.0.48``: the version a CUDA package declares in its manifest.
    """

    version: str
    root: str
    nvcc: str
    include: str
    lib: str
    #: The driver API's link-time stub (``libcuda.so``): a module that calls
    #: the driver directly links against it, and the serving process loads the
    #: driver's own library.
    stubs: str


@dataclasses.dataclass(frozen=True)
class Cudnn:
    """The cuDNN a module that calls it compiles and links against.

    ``version`` is the header's release, such as ``9.12.0``; ``include`` holds
    its headers and ``lib`` its library, both directories of the default
    search paths the distribution package installs into, so a module links the
    library by its soname and the serving process's loader finds the same file.
    """

    version: str
    include: str
    lib: str


@dataclasses.dataclass(frozen=True)
class Kernels:
    """The kernel packages' shared sources, as this environment installs them.

    ``include`` is absolute: the directory of the C ABI headers generated from
    the operator crate's call structures (``hlse_<operator>.h`` and the
    ``hlse_abi.h`` they share), which a native compilation passes as an
    include directory. ``digest`` covers those headers with the rest of the
    library's files; ``python_digest`` covers only the Python modules imported
    by Triton kernels, excluding C ABI headers.
    """

    #: The SHA-256 of every file in the library, in hex.
    digest: str
    include: str
    #: The SHA-256 of the library's non-header Python files, in hex.
    python_digest: str = ""


@dataclasses.dataclass(frozen=True)
class Toolchain:
    """This environment's toolchains, as the compile cache reads them.

    A toolchain is either available, with what a build needs of it, or
    missing, with the reason (:func:`available` and :func:`missing`): the
    serialized form is ``{"available": ...}`` or ``{"missing": "..."}``.
    """

    #: The interpreter of this environment, which runs every compilation.
    interpreter: str
    #: The SHA-256 of the compile driver's files, in hex.
    driver: str
    #: The kernel packages' shared sources (:class:`Kernels`).
    kernels: dict[str, Any]
    #: Every installed distribution by its normalized name (PEP 503), with its
    #: version.
    distributions: dict[str, str]
    triton: dict[str, Any]
    cute_dsl: dict[str, Any]
    cuda: dict[str, Any]
    cudnn: dict[str, Any]
    host_compiler: dict[str, Any]
    #: The SHA-256 of what this environment installs beside the compilers
    #: (:func:`installed`), in hex.
    installed: str = ""
    #: Per-compiler-kind digests of the compile driver's relevant files, keyed
    #: by source kind name (``triton``, ``cute_dsl``, ``cuda``).
    drivers: dict[str, str] = dataclasses.field(default_factory=dict)

    def to_json(self) -> str:
        """The description as the compile cache reads it."""
        return json.dumps(dataclasses.asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Toolchain:
        """The description a build request carries back."""
        return cls(**data)

    def require_cuda(self) -> Cuda:
        """The CUDA toolkit, or a refusal naming why this host has none."""
        return Cuda(**_require(self.cuda, "the CUDA toolkit"))

    def require_cudnn(self) -> Cudnn:
        """cuDNN, or a refusal naming why this host has none."""
        return Cudnn(**_require(self.cudnn, "cuDNN"))

    def require_kernels(self) -> Kernels:
        """The kernel library, or a refusal naming why this host has none."""
        return Kernels(**_require(self.kernels, "the kernel library"))

    def require_host_compiler(self) -> HostCompiler:
        """The host C++ compiler, or a refusal naming why this host has none."""
        return HostCompiler(
            **_require(self.host_compiler, "the host C++ compiler")
        )


def available(value: Any) -> dict[str, Any]:
    """A toolchain entry this host has."""
    return {"available": value}


def missing(reason: str) -> dict[str, Any]:
    """A toolchain entry this host lacks, with the reason."""
    return {"missing": reason}


def _require(entry: dict[str, Any], what: str) -> Any:
    if "available" in entry:
        return entry["available"]
    raise SystemExit(f"{what} is missing on this host: {entry['missing']}")


def normalized(name: str) -> str:
    """A distribution name as PEP 503 normalizes it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def distributions() -> dict[str, str]:
    """Every installed distribution, by normalized name, with its version."""
    return {
        normalized(one.metadata["Name"]): one.version
        for one in importlib.metadata.distributions()
    }


def _editable_source_roots() -> dict[str, tuple[pathlib.Path, pathlib.Path]]:
    """Map self-digested editable packages to ``(src_dir, project_dir)``.

    Both ``hlse_compile`` and ``hlse_kernels`` are hashed by their full
    source contents in ``driver``/``drivers`` and ``kernels``, so their
    absolute checkout paths in editable ``.pth`` and ``direct_url.json`` files
    must not change the cache identity when a sysroot moves directories.
    """
    roots: dict[str, tuple[pathlib.Path, pathlib.Path]] = {}
    for pkg in _SELF_DIGESTED_PACKAGES:
        try:
            raw_dir = importlib.resources.files(pkg)
            pkg_dir = pathlib.Path(str(raw_dir)).resolve()
        except (ModuleNotFoundError, TypeError, OSError):
            continue
        src_dir = pkg_dir.parent
        roots[pkg] = (src_dir, src_dir.parent)
    return roots


def _normalize_pth(
    path: pathlib.Path,
    editable_roots: dict[str, tuple[pathlib.Path, pathlib.Path]],
) -> bytes:
    """Return canonical bytes for a ``.pth`` file.

    A ``.pth`` file belonging to one of the self-digested editable packages
    that contains only the single resolved ``src`` path (no ``import`` hook and
    no extra lines) normalizes to ``editable:<pkg>``; every other ``.pth`` file
    is hashed verbatim so executable hooks always alter the environment digest.
    """
    raw = path.read_bytes()
    expected = editable_roots.get(path.stem)
    if expected is None:
        return raw
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw
    line = text.rstrip("\r\n")
    if "\n" in line or "\r" in line or not line:
        return raw
    if line.startswith(("import ", "import\t")):
        return raw
    try:
        if pathlib.Path(line).resolve() == expected[0]:
            return f"editable:{path.stem}\n".encode()
    except OSError:
        return raw
    return raw


def _in_venv(candidate: pathlib.Path, venv_prefix: pathlib.Path) -> bool:
    """Whether ``candidate`` lives inside ``venv_prefix``.

    Resolves only the parent directory so a symlinked venv interpreter such as
    ``<venv>/bin/python -> /usr/bin/python3`` is still recognized as belonging
    to this virtual environment.
    """
    try:
        return candidate.parent.resolve().is_relative_to(venv_prefix)
    except OSError:
        return False


def _normalize_script(
    path: pathlib.Path, venv_prefix: pathlib.Path
) -> bytes | None:
    """Normalize the environment-local shebang of a console script, or ``None``.

    Console scripts installed into ``<venv>/bin`` embed the absolute path to
    ``<venv>/bin/python`` (either directly in ``#!...`` or via a POSIX
    ``#!/bin/sh`` ``'''exec' ...`` wrapper when the path exceeds the kernel
    shebang limit). Replacing only that venv interpreter header keeps the hash
    invariant to where the venv lives while remaining sensitive to every byte
    of the script body.
    """
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if not data.startswith(b"#!"):
        return None
    first, sep, rest = data.partition(b"\n")
    if not sep:
        return None
    first_stripped = first[2:].strip()
    if first_stripped == b"/bin/sh":
        match = _SH_EXEC_RE.match(rest)
        if match is None:
            return None
        try:
            interp = pathlib.Path(match.group(1).decode("utf-8"))
        except UnicodeDecodeError:
            return None
        if not _in_venv(interp, venv_prefix):
            return None
        return b"#!<venv>/python\n" + rest[match.end() :]

    tokens = first_stripped.split(None, 1)
    if not tokens:
        return None
    try:
        interp = pathlib.Path(tokens[0].decode("utf-8"))
    except UnicodeDecodeError:
        return None
    if not _in_venv(interp, venv_prefix):
        return None
    return b"#!<venv>/python\n" + rest


def _canonical_entry(rel_path: str, data: bytes) -> str:
    return f"{rel_path},sha256={hashlib.sha256(data).hexdigest()},{len(data)}"


def _normalize_record(
    dist: importlib.metadata.Distribution,
    dist_name: str,
    editable_roots: dict[str, tuple[pathlib.Path, pathlib.Path]],
    scripts_dir: pathlib.Path,
    venv_prefix: pathlib.Path,
) -> str:
    """Return a path- and timestamp-independent canonical form of ``RECORD``."""
    raw = dist.read_text("RECORD") or ""
    if not raw:
        return ""
    pkg_key = dist_name.replace("-", "_")
    expected_editable = editable_roots.get(pkg_key)
    try:
        base_dir = pathlib.Path(str(dist.locate_file(""))).resolve()
    except (OSError, TypeError):
        return raw
    scripts_inside_base = scripts_dir.is_relative_to(base_dir)
    out: list[str] = []
    for line in raw.splitlines():
        if not line:
            continue
        # Fast path: only inspect the filesystem for editable metadata entries
        # of self-digested packages or paths that can land in `scripts_dir`.
        rel_path = (
            next(csv.reader([line]))[0]
            if line.startswith('"')
            else line.partition(",")[0]
        )
        is_editable_entry = expected_editable is not None and (
            rel_path.endswith(".pth")
            or rel_path.endswith(".dist-info/direct_url.json")
            or rel_path.endswith(".dist-info/uv_cache.json")
        )
        maybe_script = (
            scripts_inside_base or ".." in rel_path or rel_path.startswith("/")
        )
        if not is_editable_entry and not maybe_script:
            out.append(line)
            continue

        try:
            located_raw = pathlib.Path(str(dist.locate_file(rel_path)))
            located = located_raw.parent.resolve() / located_raw.name
        except (OSError, TypeError):
            out.append(line)
            continue

        # Normalize editable `.pth` files for self-digested sysroot packages.
        if (
            is_editable_entry
            and rel_path.endswith(".pth")
            and located.is_file()
        ):
            normalized_pth = _normalize_pth(located, editable_roots)
            if normalized_pth != located.read_bytes():
                out.append(_canonical_entry(rel_path, normalized_pth))
                continue

        # Normalize editable `direct_url.json` pointing to this sysroot.
        if (
            is_editable_entry
            and rel_path.endswith(".dist-info/direct_url.json")
            and located.is_file()
        ):
            try:
                meta = json.loads(located.read_text("utf-8"))
                url = meta.get("url", "")
                if (
                    isinstance(meta, dict)
                    and meta.get("dir_info") == {"editable": True}
                    and isinstance(url, str)
                    and url.startswith("file://")
                    and pathlib.Path(
                        urllib.parse.unquote(url.removeprefix("file://"))
                    ).resolve()
                    == expected_editable[1]
                ):
                    out.append(
                        _canonical_entry(
                            rel_path,
                            f"editable-direct-url:{pkg_key}\n".encode(),
                        )
                    )
                    continue
            except (OSError, ValueError):
                pass

        # Normalize uv's editable `uv_cache.json`, stripping wall-clock mtimes
        # while retaining any build-affecting `env` entries.
        if (
            is_editable_entry
            and rel_path.endswith(".dist-info/uv_cache.json")
            and located.is_file()
        ):
            try:
                meta = json.loads(located.read_text("utf-8"))
                if isinstance(meta, dict) and set(meta) <= {
                    "timestamp",
                    "commit",
                    "tags",
                    "env",
                    "directories",
                }:
                    canonical = json.dumps(
                        {"env": meta.get("env", {})}, sort_keys=True
                    ).encode()
                    out.append(_canonical_entry(rel_path, canonical))
                    continue
            except (OSError, ValueError):
                pass

        # Normalize console-script shebangs under the environment's bin dir.
        if (
            maybe_script
            and located.is_relative_to(scripts_dir)
            and located.is_file()
        ):
            normalized_script = _normalize_script(located, venv_prefix)
            if normalized_script is not None:
                out.append(_canonical_entry(rel_path, normalized_script))
                continue

        out.append(line)
    return "\n".join(out)


def installed() -> str:
    """The SHA-256 of what this environment installs.

    Beyond each distribution's name and version: each distribution's record of
    the files it installed (``RECORD``, which states every file's digest), and
    each ``.pth`` file of the environment's site directories, which the
    interpreter executes when it starts.

    Paths that vary solely with where the environment or sysroot lives
    (console-script venv shebangs and editable pointers/timestamps for the
    already-digested ``hlse_compile`` and ``hlse_kernels`` packages)
    are canonicalized so identical environments at different sysroot paths
    produce identical cache keys. Any wheel rebuild, script-body edit, build
    env change, or ``.pth`` hook still alters the digest.
    """
    digest = hashlib.sha256()

    def framed(data: bytes) -> None:
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)

    editable_roots = _editable_source_roots()
    sys_paths = sysconfig.get_paths()
    scripts_dir = pathlib.Path(sys_paths["scripts"]).resolve()
    venv_prefix = pathlib.Path(sys.prefix).resolve()

    records = sorted(
        (
            dist_name := normalized(one.metadata["Name"]),
            one.version,
            _normalize_record(
                one, dist_name, editable_roots, scripts_dir, venv_prefix
            ),
        )
        for one in importlib.metadata.distributions()
    )
    for name, version, record in records:
        for part in (name, version, record):
            framed(part.encode())
    sites = sorted({sys_paths["purelib"], sys_paths["platlib"]})
    for site in sites:
        for path in sorted(pathlib.Path(site).glob("*.pth")):
            framed(path.name.encode())
            framed(_normalize_pth(path, editable_roots))
    return digest.hexdigest()


def _files(
    root: Traversable, prefix: str = ""
) -> list[tuple[str, Traversable]]:
    """The files under ``root`` in name order, each with its relative name.

    Python's bytecode is derived from the sources and is no input of a build.
    """
    found: list[tuple[str, Traversable]] = []
    for entry in sorted(root.iterdir(), key=lambda one: one.name):
        if entry.name == "__pycache__":
            continue
        name = f"{prefix}{entry.name}"
        if entry.is_dir():
            found.extend(_files(entry, f"{name}/"))
        else:
            found.append((name, entry))
    return found


def _update_framed(hasher: Any, name: str, data: bytes) -> None:
    hasher.update(name.encode())
    hasher.update(b"\0")
    hasher.update(len(data).to_bytes(8, "little"))
    hasher.update(data)


def driver_digests() -> tuple[str, dict[str, str]]:
    """Compute the full driver digest and per-kind scoped driver digests.

    Reads every file of ``hlse_compile`` once and hashes each file into the
    overall ``driver`` digest plus every compiler kind that can execute it.
    Unclassified files fail closed and are included in all kinds.
    """
    overall = hashlib.sha256()
    scoped = {
        "triton": hashlib.sha256(),
        "cute_dsl": hashlib.sha256(),
        "cuda": hashlib.sha256(),
    }
    for name, entry in _files(importlib.resources.files(__package__)):
        data = entry.read_bytes()
        _update_framed(overall, name, data)
        is_pin = name.startswith("pins/")
        unknown = not is_pin and name not in _KNOWN_DRIVER_FILES
        if unknown or name in _COMMON_DRIVER_FILES | _TRITON_DRIVER_FILES:
            _update_framed(scoped["triton"], name, data)
        if (
            unknown
            or is_pin
            or name
            in _COMMON_DRIVER_FILES
            | _CUDA_SHARED_DRIVER_FILES
            | _CUTE_DSL_DRIVER_FILES
        ):
            _update_framed(scoped["cute_dsl"], name, data)
        if (
            unknown
            or is_pin
            or name
            in _COMMON_DRIVER_FILES
            | _CUDA_SHARED_DRIVER_FILES
            | _NVCC_DRIVER_FILES
        ):
            _update_framed(scoped["cuda"], name, data)
    return overall.hexdigest(), {k: h.hexdigest() for k, h in scoped.items()}


def _version(distribution: str) -> dict[str, Any]:
    try:
        return available(importlib.metadata.version(distribution))
    except importlib.metadata.PackageNotFoundError:
        return missing(f"this environment has no {distribution} distribution")


def _pkg_config(module: str, variable: str) -> str:
    completed = subprocess.run(
        ["pkg-config", f"--variable={variable}", module],
        capture_output=True,
        text=True,
        check=False,
    )
    value = completed.stdout.strip()
    if completed.returncode != 0 or not value:
        raise LookupError(
            f"pkg-config states no {variable} of {module}: "
            f"{completed.stderr.strip() or 'no such variable'}"
        )
    return value


def _nvcc_version(nvcc: str) -> str:
    """The release and build of ``nvcc``, from the macros it predefines."""
    completed = subprocess.run(
        [nvcc, "-x", "cu", "-E", "-Xcompiler", "-dM", "/dev/null"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise LookupError(
            f"{nvcc} cannot preprocess: {completed.stderr.strip()}"
        )
    macros = dict(
        re.findall(
            r"^#define (__CUDACC_VER_\w+__) (\d+)$", completed.stdout, re.M
        )
    )
    try:
        return ".".join(
            macros[f"__CUDACC_VER_{part}__"]
            for part in ("MAJOR", "MINOR", "BUILD")
        )
    except KeyError as absent:
        raise LookupError(f"{nvcc} predefines no {absent}") from None


def cuda() -> dict[str, Any]:
    """The CUDA toolkit of the release this environment's lock fixes."""
    try:
        runtime = importlib.metadata.version(CUDA_RUNTIME)
    except importlib.metadata.PackageNotFoundError:
        return missing(f"this environment locks no {CUDA_RUNTIME} release")
    release = ".".join(runtime.split(".")[:2])
    try:
        root = _pkg_config(f"cudart-{release}", "cudaroot")
        lib = _pkg_config(f"cudart-{release}", "libdir")
        include = _pkg_config(f"cudart-{release}", "includedir")
        # The driver module's library directory holds the driver API's stub, in
        # the `stubs` directory NVIDIA's toolkit layout puts beside the runtime.
        stubs = f"{_pkg_config(f'cuda-{release}', 'libdir')}/stubs"
        nvcc = f"{root}/bin/nvcc"
        version = _nvcc_version(nvcc)
    except (LookupError, OSError) as error:
        return missing(
            f"no CUDA {release} toolkit registered with pkg-config "
            f"(NVIDIA's cuda-toolkit-{release.replace('.', '-')} package "
            f"provides it): {error}"
        )
    return available(
        dataclasses.asdict(
            Cuda(
                version=version,
                root=root,
                nvcc=nvcc,
                include=include,
                lib=lib,
                stubs=stubs,
            )
        )
    )


def _cudnn_distribution() -> str:
    """Derive the locked cuDNN wheel name from the locked CUDA runtime major."""
    try:
        major = importlib.metadata.version(CUDA_RUNTIME).split(".")[0]
        if major.isdigit():
            return f"nvidia-cudnn-cu{major}"
    except importlib.metadata.PackageNotFoundError:
        pass
    return CUDNN


def cudnn(compiler: dict[str, Any]) -> dict[str, Any]:
    """The cuDNN of the release the lock fixes, as the host compiler finds it.

    The header is found by preprocessing an include of it, whose line markers
    name the file and whose macros state the release; the library is the file
    the compiler driver resolves on the linker's search path.
    """
    cudnn_dist = _cudnn_distribution()
    try:
        locked = importlib.metadata.version(cudnn_dist).split(".")[0]
    except importlib.metadata.PackageNotFoundError:
        return missing(f"this environment locks no {cudnn_dist} release")
    if "available" not in compiler:
        return missing(
            f"no host C++ compiler finds cuDNN: {compiler['missing']}"
        )
    host = compiler["available"]["path"]
    preprocessed = subprocess.run(
        [host, "-x", "c++", "-E", "-dD", "-"],
        input=f"#include <{CUDNN_HEADER}>\n",
        capture_output=True,
        text=True,
        check=False,
    )
    if preprocessed.returncode != 0:
        return missing(
            f"the host compiler finds no {CUDNN_HEADER} (NVIDIA's "
            f"libcudnn{locked}-dev package provides it): "
            f"{preprocessed.stderr.strip()}"
        )
    header = re.search(
        rf'^# \d+ "(/[^"]*)/{re.escape(CUDNN_HEADER)}"',
        preprocessed.stdout,
        re.M,
    )
    macros = dict(
        re.findall(
            r"^#define (CUDNN_(?:MAJOR|MINOR|PATCHLEVEL)) (\d+)$",
            preprocessed.stdout,
            re.M,
        )
    )
    resolved = subprocess.run(
        [host, f"-print-file-name={CUDNN_LIBRARY}"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if header is None or len(macros) != 3:
        return missing(f"{CUDNN_HEADER} states no cuDNN release")
    version = ".".join(
        macros[f"CUDNN_{part}"] for part in ("MAJOR", "MINOR", "PATCHLEVEL")
    )
    if macros["CUDNN_MAJOR"] != locked:
        return missing(
            f"the host's cuDNN is {version}, and this environment's lock fixes "
            f"release {locked}"
        )
    # The driver prints the bare name for a library its search does not find.
    if not resolved.startswith("/"):
        return missing(
            f"the host compiler resolves no {CUDNN_LIBRARY} (NVIDIA's "
            f"libcudnn{locked}-dev package provides it)"
        )
    return available(
        dataclasses.asdict(
            Cudnn(
                version=version,
                include=header.group(1),
                lib=str(pathlib.Path(resolved).resolve().parent),
            )
        )
    )


def kernels() -> dict[str, Any]:
    """The kernel library: its full/Python digests and C ABI headers dir."""
    try:
        root = importlib.resources.files(KERNELS)
        include = root / INCLUDE
        overall = hashlib.sha256()
        python_only = hashlib.sha256()
        header_prefix = f"{INCLUDE}/"
        for name, entry in _files(root):
            data = entry.read_bytes()
            _update_framed(overall, name, data)
            if not name.startswith(header_prefix):
                _update_framed(python_only, name, data)
        return available(
            dataclasses.asdict(
                Kernels(
                    digest=overall.hexdigest(),
                    include=str(include),
                    python_digest=python_only.hexdigest(),
                )
            )
        )
    except ModuleNotFoundError:
        return missing(
            f"this environment has no {KERNELS} library "
            "(backends/builder/python/kernels)"
        )


def _probe_host_compiler_version(host: str) -> str | None:
    """Reads the host C++ compiler's version from its predefined macros."""
    macros = subprocess.run(
        [host, "-x", "c++", "-dM", "-E", "-"],
        input="",
        capture_output=True,
        text=True,
        check=False,
    )
    if macros.returncode == 0:
        version_match = re.search(
            r'^#define __VERSION__ "([^"]+)"$', macros.stdout, re.M
        )
        if version_match is not None:
            flavor = (
                "clang"
                if re.search(r"^#define __clang__\b", macros.stdout, re.M)
                else "gcc"
                if re.search(r"^#define __GNUC__\b", macros.stdout, re.M)
                else "c++"
            )
            return f"{flavor} {version_match.group(1)}"
    banner = subprocess.run(
        [host, "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    if banner.returncode == 0:
        first = next(
            (
                line.strip()
                for line in banner.stdout.splitlines()
                if line.strip()
            ),
            "",
        )
        if first:
            return first
    return None


def host_compiler() -> dict[str, Any]:
    """The host C++ compiler, resolved to its executable path and version."""
    found = shutil.which(HOST_COMPILER)
    if found is None:
        return missing(f"no {HOST_COMPILER} on this host's search path")
    resolved = str(pathlib.Path(found).resolve())
    version = _probe_host_compiler_version(resolved)
    if version is None:
        return missing(f"{resolved} did not report a compiler version")
    return available(
        dataclasses.asdict(HostCompiler(path=resolved, version=version))
    )


def describe() -> Toolchain:
    """This environment's toolchains."""
    compiler = host_compiler()
    overall_driver, scoped_drivers = driver_digests()
    return Toolchain(
        interpreter=sys.executable,
        driver=overall_driver,
        drivers=scoped_drivers,
        kernels=kernels(),
        distributions=distributions(),
        triton=_version(TRITON),
        cute_dsl=_version(CUTE_DSL),
        cuda=cuda(),
        cudnn=cudnn(compiler),
        host_compiler=compiler,
        installed=installed(),
    )
