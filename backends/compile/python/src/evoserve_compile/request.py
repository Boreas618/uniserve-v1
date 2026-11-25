"""The compile request: everything one compilation is given.

The compile cache (``backends/compile``) compiles one kernel source with one set
of constants for one target by running ``python -m evoserve_compile compile``
with this request as a JSON object on standard input, in a workspace directory
that holds the source's files (:mod:`evoserve_compile.__main__`). The request is
the whole interface: a compilation reads no environment variable and looks
nothing up, so what it builds is a function of the request and of the files the
workspace holds, which is what the cache's key digests.

- the source: its kind (``triton``, ``cute_dsl`` or ``cuda``), the module the
  compilation imports from the workspace (a Triton program's kernel module, or
  the build module ``build`` of a CuTe DSL or CUDA source) and, for Triton, the
  ``@triton.jit`` function it compiles;
- the constants, by name: the values ``module(source, constants)`` was called
  with, each an integer, a float, a boolean, a name, a list of integers, or a
  type (``{"type": "*bf16", "aligned": true}``) for a Triton argument's launch
  type;
- the target, with the hardware facts of its architecture (``targets.toml``),
  so a source states requirements rather than hardware facts;
- the output directory, the number of compiler processes the compilation may
  run (the compile jobs' limit), the cache of pinned third-party sources
  (:mod:`evoserve_compile.fetch`) with the file its misses are recorded in,
  and the toolchain description the cache read
  (:class:`evoserve_compile.toolchain.Toolchain`).
"""

from __future__ import annotations

import dataclasses
import importlib.resources
import json
import pathlib
import tomllib
from typing import IO, Any

from evoserve_compile.toolchain import Toolchain


@dataclasses.dataclass(frozen=True)
class Target:
    """What a module is compiled for, as the compile cache describes it.

    ``name`` is the target's name, such as ``sm_100a``, and what ``str()``
    gives, so a command line states ``-arch={target}``.
    """

    name: str
    #: The code generator's backend, ``cuda``.
    backend: str
    #: The compute capability as one number: ``100`` for 10.0.
    capability: int
    #: Whether the target is the architecture-specific instruction set of
    #: exactly its capability, which a device of that capability is built for.
    specific: bool
    #: The threads of a warp.
    warp_size: int
    #: The architecture families whose code runs on this target, most specific
    #: first, such as ``("sm_100a", "sm_100f")``.
    families: tuple[str, ...]
    #: The largest shared memory one block may opt into, in bytes.
    shared_memory: int
    #: Whether the target has tensor memory (``tcgen05``).
    tensor_memory: bool
    #: Whether the target has the asynchronous warpgroup matrix instructions
    #: (``wgmma``).
    warpgroup_mma: bool
    #: Whether a kernel may launch dependent grids (programmatic dependent
    #: launch).
    dependent_launch: bool
    #: Whether the tensor cores take FP8 operands.
    fp8: bool
    #: The 32-bit columns of tensor memory one multiprocessor has, for a
    #: target with tensor memory (``None`` otherwise).
    tensor_memory_columns: int | None = None

    def __str__(self) -> str:
        return self.name

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Target:
        return cls(**{**data, "families": tuple(data["families"])})

    @classmethod
    def named(cls, name: str) -> Target:
        """The target ``name`` with its facts, for a compilation outside a
        cache: the same description, ``targets.toml``, a request is passed.
        """  # noqa: D205
        described = tomllib.loads(
            importlib.resources.files(__package__)
            .joinpath("targets.toml")
            .read_text()
        )
        if name not in described:
            raise SystemExit(
                f"no target {name!r}; the targets are {sorted(described)}"
            )
        return cls.from_json({"name": name, **described[name]})


@dataclasses.dataclass(frozen=True)
class Request:
    """One compilation: one source with one set of constants for one target."""

    #: The source's kind: ``triton``, ``cute_dsl`` or ``cuda``.
    kind: str
    #: The cache key the module is stored under, which a log names it by.
    key: str
    #: The module the compilation imports from the workspace: a Triton
    #: program's kernel module, or a CuTe DSL or CUDA source's build module.
    module: str
    #: The ``@triton.jit`` function a Triton program compiles; ``None`` for
    #: another kind.
    kernel: str | None
    #: The constants the source is compiled with, by name.
    fields: dict[str, Any]
    #: The workspace the source's files are written into, the compilation's
    #: working directory.
    package: pathlib.Path
    #: The directory the compilation writes the module's files into.
    output: pathlib.Path
    target: Target
    #: How many compiler processes the compilation may run at once.
    jobs: int
    #: The cache of pinned third-party sources, which the compilation only
    #: reads (:func:`evoserve_compile.fetch.read_only`).
    cache: pathlib.Path
    #: The file the compilation records each pinned file the cache lacks in,
    #: which the compile cache provisions before it runs the compilation again.
    misses: pathlib.Path
    toolchain: Toolchain

    @classmethod
    def read(cls, stream: IO[str]) -> Request:
        """The request the compile cache wrote to ``stream``."""
        data = json.load(stream)
        return cls(
            **{
                **data,
                "package": pathlib.Path(data["package"]),
                "output": pathlib.Path(data["output"]),
                "cache": pathlib.Path(data["cache"]),
                "misses": pathlib.Path(data["misses"]),
                "target": Target.from_json(data["target"]),
                "toolchain": Toolchain.from_json(data["toolchain"]),
            }
        )

    def field(self, name: str) -> Any:
        """One constant, or a refusal naming the constant the call lacks."""
        try:
            return self.fields[name]
        except KeyError:
            raise SystemExit(
                f"{self.key}: the source was compiled with no constant {name}"
            ) from None

    def tuned(self, data: str) -> dict[str, Any]:
        """The configuration the source's tuning data holds for its constants.

        Tuning data is a TOML file among the source's files, ``data`` relative
        to the workspace: an array of ``[[configuration]]`` tables in the order
        a compilation tries them. A table may name ``constants``, values as the
        request's constants spell them; the compilation takes the first table
        whose ``constants`` its constants all equal (a table naming none fits
        every compilation), and the table's other keys are its configuration.
        A compilation no table fits is refused.
        """
        try:
            tables = tomllib.loads((self.package / data).read_text())
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise SystemExit(f"the tuning data {data}: {error}") from None
        for table in tables.get("configuration", []):
            wanted = table.get("constants", {})
            if all(
                self.fields.get(name) == value for name, value in wanted.items()
            ):
                return {
                    name: value
                    for name, value in table.items()
                    if name != "constants"
                }
        raise SystemExit(
            f"the tuning data {data} has no configuration of {self.key}"
        )
