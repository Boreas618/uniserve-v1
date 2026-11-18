"""The kernel packages as the kernel checks reach them, outside a build.

A check reaches a package of ``crates/ops/kernels/<op>/<backend>/`` in two
ways, each through the package's own files or the Build Server's interface:

- its kernel source, imported in this process from the package's ``src/``
  directory by its location (:func:`source_module`), so the kernels are
  decorated in the session's Triton mode (``tests/python/kernels/conftest.py``);
- a built module, resolved at the session's Build Server
  (:mod:`uniserve_testing.builds`), which builds it when its store holds none
  (:class:`Modules`).

A native module's call structure is declared by the C ABI headers the operator
crate generates into the kernel library (``uniserve_kernels``'s ``include/``,
``ops::abi``), each ending with the structure's size and every field offset as
Rust lays it out, asserted; a check's ctypes mirror of a call is held to those
assertions (:func:`assert_abi_layout`).
"""

from __future__ import annotations

import ctypes
import dataclasses
import importlib.machinery
import importlib.resources
import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any

from uniserve_testing.builds import BuildServer


def package_source(tree: Path, name: str) -> ModuleType | None:
    """The kernel source ``name`` of the kernel package ``tree`` (``crates/kernels/src``), whose
    sources lie beside their kernels, one directory per operator module, imported from its
    directory as ``source_module`` imports one; ``None`` when no directory of the package holds
    it.
    """  # noqa: D205
    found = sorted(tree.glob(f"*/{name}.py"))
    if not found:
        return None
    spec = importlib.machinery.PathFinder.find_spec(name, [str(found[0].parent)])
    if spec is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_module(package: Path, name: str) -> ModuleType:
    """The module ``name`` of a package's source directory, imported from it.

    A kernel package is a directory, which the Build Server installs by its
    location, not an installed distribution. The module is found in
    ``package / "src"`` alone, by the rule the Build Server's driver imports a
    package's kernel module by when it states a launch
    (``uniserve_build_server.triton.launches``: the standard path finder over
    the source directory, nothing added to the search path), and is executed
    here: every ``@triton.jit`` function it defines takes the mode Triton is
    in now.

    Raises:
        LookupError: When the source directory holds no such module.
    """
    source = package / "src"
    spec = importlib.machinery.PathFinder.find_spec(name, [str(source)])
    if spec is None:
        raise LookupError(f"{source} holds no module {name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclasses.dataclass(frozen=True)
class AbiLayout:
    """A call structure's size and field offsets, in bytes, as its generated
    header asserts them.
    """  # noqa: D205

    size: int
    offsets: dict[str, int]


#: The kernel library and its directory of generated C ABI headers.
KERNEL_LIBRARY = "uniserve_kernels"
ABI_HEADERS = "include"


def abi_layout(structure: str) -> AbiLayout:
    """The size and field offsets the generated ABI header of the installed
    kernel library asserts for the C structure ``structure``.

    The headers are the ones every native module is compiled against; their
    ``static_assert(sizeof(...) == ...)`` and ``static_assert(offsetof(...,
    field) == ...)`` lines state the layout the operator crate passes.

    Raises:
        LookupError: When no generated header asserts the structure's size.
    """  # noqa: D205
    size = re.compile(rf"static_assert\(sizeof\({structure}\) == (\d+),")
    offset = re.compile(
        rf"static_assert\(offsetof\({structure}, (\w+)\) == (\d+),"
    )
    headers = importlib.resources.files(KERNEL_LIBRARY) / ABI_HEADERS
    for header in sorted(headers.iterdir(), key=lambda one: one.name):
        if not header.name.endswith(".h"):
            continue
        text = header.read_text()
        stated = size.search(text)
        if stated is not None:
            return AbiLayout(
                size=int(stated.group(1)),
                offsets={
                    field: int(value) for field, value in offset.findall(text)
                },
            )
    raise LookupError(f"no generated ABI header asserts {structure}'s size")


def assert_abi_layout(mirror: Any, structure: str) -> None:
    """Assert that the ctypes structure ``mirror`` has the size and every
    field offset the generated header asserts for ``structure``: a stale mirror
    would hand the module a call it reads at other offsets.
    """  # noqa: D205
    layout = abi_layout(structure)
    fields = [field for field, *_ in mirror._fields_]
    assert fields == list(layout.offsets), (
        f"the check's {mirror.__name__} has the fields {fields}, and the "
        f"generated header asserts {list(layout.offsets)} for {structure}"
    )
    assert ctypes.sizeof(mirror) == layout.size, (
        f"the check's {mirror.__name__} is {ctypes.sizeof(mirror)} bytes, and "
        f"the generated header asserts {layout.size} for {structure}"
    )
    for field, offset in layout.offsets.items():
        stated = getattr(mirror, field).offset
        assert stated == offset, (
            f"the check's {mirror.__name__}.{field} is at {stated}, and the "
            f"generated header asserts {offset} for {structure}"
        )


def abi_enumerator(name: str) -> int:
    """The number of the enumerator ``name`` of a generated ABI header of
    the installed kernel library, such as ``UNISERVE_DTYPE_BF16``.

    The headers' enumerations are the numbers a call structure's fields carry
    (an element type, ``ops::abi::code``; a phase, a layout, a normalization
    branch, a direction), each enumerator its enumeration's name and its
    variant in capitals, so a check passes the operator crate's number rather
    than a copy of it.

    Raises:
        LookupError: When no generated header states the enumerator.
    """  # noqa: D205
    enumerator = re.compile(
        rf"^\s*{re.escape(name)} = (-?\d+),$", flags=re.MULTILINE
    )
    headers = importlib.resources.files(KERNEL_LIBRARY) / ABI_HEADERS
    for header in sorted(headers.iterdir(), key=lambda one: one.name):
        if not header.name.endswith(".h"):
            continue
        stated = enumerator.search(header.read_text())
        if stated is not None:
            return int(stated.group(1))
    raise LookupError(f"no generated ABI header states the enumerator {name}")


class Modules:
    """Built modules of the kernel packages, resolved at a Build Server.

    A package is installed at the server the first time a module of it is
    asked for, and resolving a module names its files in the server's store,
    the server building the module first when its store holds none.
    """

    def __init__(self, server: BuildServer, kernels: Path, target: str) -> None:
        """``server`` is the session's Build Server, ``kernels`` the package
        tree and ``target`` what every module is built for.
        """  # noqa: D205
        self._server = server
        self._kernels = kernels
        self._target = target
        self._revisions: dict[tuple[str, str], int] = {}

    def __call__(self, op: str, backend: str, key: str) -> Path:
        """The directory holding the module of descriptor ``key`` of
        ``op``'s ``backend`` package.

        Raises:
            RuntimeError: When the server cannot install the package or
                resolve the module, with its reason.
        """  # noqa: D205
        revision = self._revisions.get((op, backend))
        if revision is None:
            installed = self._server.install(self._kernels / op / backend)
            revision = installed.revision
            self._revisions[(op, backend)] = revision
        resolved = self._server.resolve(
            op, backend, revision, key=key, target=self._target
        )
        return resolved.directory
