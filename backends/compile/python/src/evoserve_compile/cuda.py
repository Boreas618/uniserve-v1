"""The CUDA compile driver: nvcc from the request's toolchain description.

Every CUDA package's module is compiled here, one way:

- a package that declares its compilation in its request is compiled by
  :func:`build` from the request alone, with no code of its own;
- a package whose compilation is computed from what it compiles against (a
  vendor's kernel table it selects from, a launcher another compiler exports,
  a pinned source tree) keeps a build module, ``src/build.py``, whose
  ``compile(request)`` decides its translation units, their definitions and
  include directories, and hands them to this module's routines instead of
  writing a command line.

The routines are this module's stable interface:

- :class:`Unit`: one translation unit and what it is compiled with;
- :func:`native`: compile units into objects and link them into the module's
  ``module.so``, a native library launched through its C entries;
- :func:`cubin`: compile one unit into ``module.cubin`` and write its launch
  metadata from a :class:`Kernel`, refusing a kernel launched with
  programmatic dependent launch that breaks its dependency-wait contract
  (:mod:`evoserve_compile.pdl`);
- :func:`objects` and :func:`link`: the two steps of :func:`native`, for a
  build that links objects it made otherwise (a CuTe DSL export) or links
  several modules;
- :func:`scratch`: the build's directory for intermediates;
- :func:`includes` and :func:`library`: the include directories every native
  compile gets, and where the toolchain description states a library.

Every compilation runs the nvcc of the request's toolchain description at
``-O3`` for the request's target, compiles position-independent host code
with the include directories every native compile gets, runs at most the
request's ``jobs`` compiler processes at once, keeps its intermediates in a
scratch directory of the output the compile cache does not publish, and prints
each command and the compiler's whole output into the build's log; a failed
step refuses the build, naming it.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import json
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Collection, Iterator, Mapping, Sequence

from evoserve_compile import pdl
from evoserve_compile.request import Request

#: The optimization level of every unit.
OPTIMIZATION = "-O3"

#: The name ``ops`` loads a native module by, and a cubin module and its
#: launch metadata by.
MODULE_SO = "module.so"
MODULE_CUBIN = "module.cubin"
METADATA = "metadata.json"

#: The nvcc option making each form of a unit's output: an object, a cubin,
#: or the PTX the cubin is assembled from.
FORMS = {"object": "-c", "cubin": "-cubin", "ptx": "-ptx"}

#: The value of a definition: an integer, a boolean (defined as 1 or 0), the
#: text of a token sequence such as an enumerator's name, or ``None`` for a
#: macro defined without a value.
Definition = int | bool | str | None


@dataclasses.dataclass(frozen=True)
class Unit:
    """One translation unit and what it is compiled with.

    ``standard`` is the C++ standard as nvcc spells it (``c++17``);
    ``definitions`` are its preprocessor definitions by macro name;
    ``includes`` are include directories searched after the ones every native
    compile gets (:func:`includes`). ``cuda`` compiles a file as CUDA whatever
    its extension says, for a vendor's unit named ``.cpp``;
    ``relaxed_constexpr`` lets device code call constexpr host functions, as
    CuTe's host helpers need; ``host_contraction = False`` compiles host code
    with every floating-point operation rounded.

    The last three state how a pinned source's upstream compiles it (a pin's
    ``[compile]``, :class:`evoserve_compile.fetch.Pin`):
    ``extended_lambda`` admits ``__device__`` lambdas in host code;
    ``register_usage_level`` is ptxas's register usage level (0 to 10, higher
    trading occupancy for fewer spills), ptxas's own default when ``None``;
    ``suppressed`` are the front end's diagnostics, by number, the sources
    are known to raise.
    """

    source: pathlib.Path
    standard: str
    definitions: Mapping[str, Definition] = dataclasses.field(
        default_factory=dict
    )
    includes: Sequence[pathlib.Path] = ()
    cuda: bool = False
    relaxed_constexpr: bool = False
    host_contraction: bool = True
    extended_lambda: bool = False
    register_usage_level: int | None = None
    suppressed: Sequence[int] = ()


@dataclasses.dataclass(frozen=True)
class Kernel:
    """The kernel of a cubin module, as its launch metadata states it.

    ``signature`` maps each parameter the kernel takes at a launch, in its
    parameter order, to its type as a module's signature spells one (``*bf16``,
    ``i32``); ``shared`` is a block's dynamic shared memory in bytes;
    ``num_ctas`` is the 1-D thread-block cluster size (1 when unclustered).

    ``pdl`` launches the kernel with programmatic dependent launch on a target
    that has it. ``constant`` names the pointer parameters such a kernel may
    read before its ``griddepcontrol.wait``: those holding model parameters or
    constant tables, which no kernel of a step writes. Every other pointer
    parameter holds data the step produces, which the kernel reads only after
    the wait (:mod:`evoserve_compile.pdl`). It is the compile driver's
    knowledge alone; the launch metadata does not record it.
    """

    name: str
    warps: int
    signature: Mapping[str, str]
    shared: int = 0
    pdl: bool = False
    num_ctas: int = 1
    constant: Collection[str] = frozenset()

    def __post_init__(self) -> None:
        # A build module states the declaration as any collection of names;
        # one naming no pointer parameter (a misspelling, a scalar) refuses
        # the build rather than silently declaring nothing.
        constant = frozenset(self.constant)
        named = sorted(
            parameter
            for parameter in constant
            if not self.signature.get(parameter, "").startswith("*")
        )
        if named:
            raise SystemExit(
                f"{self.name}: a constant parameter is a pointer parameter of "
                f"its signature, which {', '.join(named)} is not"
            )
        object.__setattr__(self, "constant", constant)


@dataclasses.dataclass(frozen=True)
class Library:
    """Where the toolchain description states one library a module links."""

    #: The directories its headers are in, when they are not the toolkit's.
    includes: tuple[pathlib.Path, ...]
    #: The directories the linker finds it in.
    directories: tuple[pathlib.Path, ...]
    #: Its name as the linker spells it (``-l<name>``).
    name: str


def includes(request: Request) -> list[pathlib.Path]:
    """The include directories every native compile gets: the kernel
    library's C ABI headers, generated from the operator crate (``ops::abi``),
    which declare each operator's call structure and the enumerations a
    package reads.
    """  # noqa: D205
    return [pathlib.Path(request.toolchain.require_kernels().include)]


def library(request: Request, name: str) -> Library:
    """Where the request's toolchain description states the library ``name``
    (the names a request's toolchain description states).

    ``cuda`` is the driver API, linked against the toolkit's stub so the
    serving process loads the driver's own library; ``cublasLt`` is a library
    of the toolkit; ``cudnn`` is the distribution package the description
    names, whose library the serving process's loader finds by the same
    default search.
    """  # noqa: D205
    cuda = request.toolchain.require_cuda()
    if name == "cuda":
        return Library((), (pathlib.Path(cuda.stubs),), "cuda")
    if name == "cublasLt":
        return Library((), (pathlib.Path(cuda.lib),), "cublasLt")
    if name == "cudnn":
        cudnn = request.toolchain.require_cudnn()
        return Library(
            (pathlib.Path(cudnn.include),), (pathlib.Path(cudnn.lib),), "cudnn"
        )
    raise SystemExit(
        f"{name!r} is no library the toolchain description states; the "
        "libraries are cuda, cublasLt and cudnn"
    )


@contextlib.contextmanager
def scratch(request: Request) -> Iterator[pathlib.Path]:
    """A directory for the build's intermediates, removed when it ends: a dot
    directory of the request's output, which the compile cache does not publish.
    """  # noqa: D205
    with tempfile.TemporaryDirectory(dir=request.output, prefix=".") as made:
        yield pathlib.Path(made)


def definition(name: str, value: Definition) -> str:
    """The ``-D`` argument defining ``name`` as ``value``."""
    if value is None:
        return f"-D{name}"
    if isinstance(value, bool):
        return f"-D{name}={int(value)}"
    if isinstance(value, int | str):
        return f"-D{name}={value}"
    raise SystemExit(
        f"the definition {name} = {value!r} is no integer, boolean or token"
    )


def compile_command(
    request: Request,
    unit: Unit,
    output: pathlib.Path,
    *,
    form: str = "object",
) -> list[str]:
    """The nvcc command compiling ``unit`` into ``output`` in ``form``
    (:data:`FORMS`): an object, a cubin, or PTX.
    """  # noqa: D205
    command = [
        request.toolchain.require_cuda().nvcc,
        FORMS[form],
        OPTIMIZATION,
        f"-std={unit.standard}",
        f"-arch={request.target}",
    ]
    if unit.cuda:
        command += ["-x", "cu"]
    if unit.relaxed_constexpr:
        command.append("--expt-relaxed-constexpr")
    if unit.extended_lambda:
        command.append("--extended-lambda")
    if unit.register_usage_level is not None:
        level = unit.register_usage_level
        command.append(f"--ptxas-options=--register-usage-level={level}")
    if unit.suppressed:
        numbers = ",".join(str(number) for number in unit.suppressed)
        command.append(f"--diag-suppress={numbers}")
    if form == "object":
        # Disable STB_GNU_UNIQUE so static locals in header-only C++ templates
        # stay isolated per dlopen'd module across live-update generations and
        # do not pin unloaded libraries with implicit NODELETE.
        command += ["-Xcompiler", "-fPIC,-fno-gnu-unique"]
        if not unit.host_contraction:
            command += ["-Xcompiler", "-ffp-contract=off"]
    command += [f"-I{one}" for one in [*includes(request), *unit.includes]]
    command += [
        definition(name, value) for name, value in unit.definitions.items()
    ]
    command += ["-o", str(output), str(unit.source)]
    return command


def run(request: Request, steps: Sequence[tuple[list[str], str]]) -> None:
    """Run each ``(command, what)`` step, the request's ``jobs`` at once.

    Each command and its whole output are printed into the build's log when it
    ends, so concurrent steps do not interleave; the first step that failed
    refuses the build, naming what it was.
    """

    def one(step: tuple[list[str], str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            step[0], capture_output=True, text=True, check=False
        )

    with concurrent.futures.ThreadPoolExecutor(max(1, request.jobs)) as pool:
        completed = list(pool.map(one, steps))
    failed = None
    for (command, what), result in zip(steps, completed, strict=True):
        print(" ".join(command), file=sys.stderr)
        print(result.stdout, end="", file=sys.stderr)
        print(result.stderr, end="", file=sys.stderr, flush=True)
        if result.returncode != 0 and failed is None:
            failed = f"{what} failed with {result.returncode}"
    if failed is not None:
        raise SystemExit(failed)


def objects(
    request: Request, units: Sequence[Unit], directory: pathlib.Path
) -> list[pathlib.Path]:
    """Compile each unit into an object in ``directory``; the objects, in the
    units' order.
    """  # noqa: D205
    made = [
        directory / f"{index}-{unit.source.name}.o"
        for index, unit in enumerate(units)
    ]
    run(
        request,
        [
            (compile_command(request, unit, output), f"compiling {unit.source}")
            for unit, output in zip(units, made, strict=True)
        ],
    )
    return made


def link(
    request: Request,
    linked: Sequence[pathlib.Path],
    output: pathlib.Path,
    *,
    standard: str,
    libraries: Sequence[str] = (),
    shared: Sequence[pathlib.Path] = (),
) -> None:
    """Link objects into the shared library ``output`` with the named
    libraries (:func:`library`), the shared library files ``shared`` and the
    CUDA runtime.

    nvcc compiles a registration stub of its own into every shared library it
    links, with the optimization, the standard and the position independence
    the link states, so those are the units' (``standard``): a module linked
    from objects is then the module one nvcc command would have compiled.

    A file of ``shared``, such as a pin's library
    (:func:`evoserve_compile.fetch.library`), is found by the linker in
    its own directory by its exact name, after the objects that call it, so
    the module needs it by the soname the file states.
    """  # noqa: D205
    found = [library(request, name) for name in libraries]
    with scratch(request) as link_scratch:
        # Export only `evoserve_*` C ABI entries so internal C++ symbols never
        # interpose across concurrent module generations in one engine process.
        exports = link_scratch / "exports.map"
        exports.write_text(
            "{\n  global:\n    evoserve_*;\n  local:\n    *;\n};\n"
        )
        command = [
            request.toolchain.require_cuda().nvcc,
            "--shared",
            OPTIMIZATION,
            f"-std={standard}",
            f"-arch={request.target}",
            "-Xcompiler",
            "-fPIC,-fno-gnu-unique",
            "-Xlinker",
            f"--version-script={exports}",
            "-Xlinker",
            "-Bsymbolic",
            *[str(one) for one in linked],
            *[
                f"-L{directory}"
                for one in found
                for directory in one.directories
            ],
            *[f"-l{one.name}" for one in found],
            *[f"-L{file.parent}" for file in shared],
            *[f"-l:{file.name}" for file in shared],
            "-lcudart",
            "-o",
            str(output),
        ]
        run(request, [(command, f"linking {output.name}")])


def native(
    request: Request, units: Sequence[Unit], libraries: Sequence[str] = ()
) -> None:
    """Compile ``units`` and link them with the named libraries into the
    request's ``module.so``; a unit that names a library's headers gets them
    (:func:`library`).
    """  # noqa: D205
    headers = [
        directory
        for name in libraries
        for directory in library(request, name).includes
    ]
    standards = {unit.standard for unit in units}
    if len(standards) != 1:
        raise SystemExit(
            f"the units of one module are written in one C++ standard, not "
            f"{sorted(standards)}"
        )
    with scratch(request) as directory:
        made = objects(
            request,
            [
                dataclasses.replace(unit, includes=[*unit.includes, *headers])
                for unit in units
            ],
            directory,
        )
        link(
            request,
            made,
            request.output / MODULE_SO,
            standard=standards.pop(),
            libraries=libraries,
        )


def cubin(request: Request, unit: Unit, kernel: Kernel) -> None:
    """Compile ``unit`` into ``module.cubin`` and write its launch metadata.

    The metadata is what ``ops`` reads of a cubin module
    (``ops::CubinMetadata``): the kernel's symbol, its warps, one block per
    cluster, its dynamic shared memory, an ordinary launch without global or
    profile scratch, and its signature in parameter order; it also records the
    definitions the unit was compiled with, the module's compile constants.

    A kernel launched with programmatic dependent launch is also compiled to
    PTX, with the same options, and refused when its entry breaks the
    dependency-wait contract (:func:`evoserve_compile.pdl.check`), naming
    each offending instruction, its line in that PTX and the parameter it
    reaches.
    """
    output = request.output
    dependent = bool(kernel.pdl and request.target.dependent_launch)
    with scratch(request) as directory:
        ptx = directory / f"{kernel.name}.ptx"
        steps = [
            (
                compile_command(
                    request, unit, output / MODULE_CUBIN, form="cubin"
                ),
                f"compiling {unit.source}",
            )
        ]
        if dependent:
            steps.append(
                (
                    compile_command(request, unit, ptx, form="ptx"),
                    f"compiling {unit.source} to PTX",
                )
            )
        run(request, steps)
        if dependent:
            violations = pdl.check(
                ptx.read_text(), kernel.name, kernel.signature, kernel.constant
            )
            if violations:
                raise SystemExit(
                    f"{kernel.name} breaks the dependency-wait contract of "
                    f"programmatic dependent launch in {unit.source}:\n"
                    + "\n".join(f"  {violation}" for violation in violations)
                )
    metadata = {
        "name": kernel.name,
        "num_warps": kernel.warps,
        "num_ctas": kernel.num_ctas,
        "shared": kernel.shared,
        "launch_pdl": dependent,
        "launch_cooperative_grid": False,
        "global_scratch_size": 0,
        "global_scratch_align": 1,
        "profile_scratch_size": 0,
        "profile_scratch_align": 1,
        "signature": dict(kernel.signature),
        "definitions": dict(unit.definitions),
    }
    (output / METADATA).write_text(json.dumps(metadata, indent=2) + "\n")
