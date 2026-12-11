"""The CUDA compile driver: nvcc from the request's toolchain description.

Every CUDA package's module keeps a build module whose ``compile(request)``
decides its translation units, their definitions and include directories, and
hands them to this module's routines instead of writing a command line.

The routines are this module's stable interface:

- :class:`Unit`: one translation unit and what it is compiled with;
- :func:`native`: compile units into objects and link them into the module's
  ``module.so``, a native library launched through its C entries;
- :func:`cubin`: compile one unit into ``module.cubin`` and write its launch
  metadata from a :class:`Kernel`;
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

On a target that launches dependent grids, every compilation keeps the PTX
nvcc assembles the unit from, and every kernel of it that waits on its
predecessors (``griddepcontrol.wait``) is held to the dependency-wait contract
of programmatic dependent launch (:mod:`hlse_compile.pdl`): a kernel that
breaks it refuses the build, naming each offending instruction, its line in
that PTX and the parameter it reaches. The PTX is the one the compilation
already produces, so the check costs no second compile.

A kernel may read before its wait a pointer it declares upstream
(``HLSE_PDL_UPSTREAM(predecessor, parameter)``): data that a launch two or
more places before it produced, complete once its named predecessor, the
kernel launched directly before it on its stream, releases its dependents
only after its own wait (``HLSE_PDL_TRIGGER_AFTER_WAIT``). The module is
refused unless that predecessor's release after its wait is verified on PTX
(:class:`Ordering`). The predecessor is either a kernel of the module's own
units, or a kernel of another module that the module's build states as one
of :func:`native`'s or :func:`cubin`'s ``predecessors``. Such a predecessor
unit is compiled to PTX alone, is linked into nothing, and adds nothing to
the module but the verification. Its contract:

- the build states the unit as the predecessor's own module compiles it:
  the same source file, shipped among the module's files so a change to it
  rebuilds the module, with the same definitions;
- the build states one unit for every variant (set of definitions) that the
  host launches directly before the dependent kernel, and the predecessor
  is verified only when every stated variant that defines it states its
  release after its wait and keeps it on every path; a variant that states
  it and breaks it refuses the build;
- the host launches the dependent kernel directly after one of those
  variants on the same stream, which the caller of the dependent kernel
  documents: the check reads neither the host's launch order nor the
  definitions the predecessor's module is actually built with;
- on a target without dependent launch no predecessor unit is compiled,
  since no kernel starts before its predecessor ends.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence

from hlse_compile import pdl
from hlse_compile.request import Request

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
    ``[compile]``, :class:`hlse_compile.fetch.Pin`):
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
    that has it; the pointers such a kernel reads before its
    ``griddepcontrol.wait`` are declared in its source
    (``HLSE_PDL_CONSTANT``, :mod:`hlse_compile.pdl`).
    """

    name: str
    warps: int
    signature: Mapping[str, str]
    shared: int = 0
    pdl: bool = False
    num_ctas: int = 1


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
    package reads, beside the shared kernel headers (``hlse_pdl.h``, the
    declaration of a dependent kernel's constant pointers).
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
    """A directory for the build's intermediates, removed when it ends.

    Prefers the confined child's local ``TMPDIR`` when present so nvcc
    ``--keep`` outputs, staged vendor trees, and object files stay off shared
    network filesystems; falls back to a dot directory of ``request.output``,
    which the compile cache does not publish.
    """
    tmpdir = os.environ.get("TMPDIR")
    base: pathlib.Path = (
        pathlib.Path(tmpdir)
        if tmpdir and pathlib.Path(tmpdir).is_dir()
        else request.output
    )
    with tempfile.TemporaryDirectory(dir=base, prefix=".") as made:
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
    keep: pathlib.Path | None = None,
) -> list[str]:
    """The nvcc command compiling ``unit`` into ``output`` in ``form``
    (:data:`FORMS`): an object, a cubin, or PTX; with ``keep``, one that also
    keeps its intermediates, the PTX among them, in that directory.
    """  # noqa: D205
    cuda = request.toolchain.require_cuda()
    host = request.toolchain.require_host_compiler()
    command = [
        cuda.nvcc,
        f"-ccbin={host.path}",
        FORMS[form],
        OPTIMIZATION,
        f"-std={unit.standard}",
        f"-arch={request.target}",
    ]
    if unit.cuda:
        command += ["-x", "cu"]
    if keep is not None:
        command += ["--keep", f"--keep-dir={keep}"]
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
    """Run each ``(command, what)`` step, at most ``request.jobs`` at once.

    Each command and its output are printed atomically when it finishes so
    concurrent logs never interleave. On the first failing step, unstarted
    steps are skipped (fail-fast) and the build is refused naming that step.
    """
    cancelled = threading.Event()
    log_lock = threading.Lock()
    failed: str | None = None

    def one(
        step: tuple[list[str], str],
    ) -> tuple[list[str], str, subprocess.CompletedProcess | None]:
        command, what = step
        if cancelled.is_set():
            return command, what, None
        result = subprocess.run(
            command, capture_output=True, text=True, check=False
        )
        if result.returncode != 0:
            cancelled.set()
        return command, what, result

    with concurrent.futures.ThreadPoolExecutor(max(1, request.jobs)) as pool:
        futures = [pool.submit(one, step) for step in steps]
        for future in concurrent.futures.as_completed(futures):
            command, what, result = future.result()
            if result is None:
                continue
            with log_lock:
                print(" ".join(command), file=sys.stderr)
                print(result.stdout, end="", file=sys.stderr)
                print(result.stderr, end="", file=sys.stderr, flush=True)
            if result.returncode != 0 and failed is None:
                failed = f"{what} failed with {result.returncode}"
    if failed is not None:
        raise SystemExit(failed)


def kept(
    request: Request, keep: pathlib.Path, suffix: str
) -> pathlib.Path | None:
    """The file of the request's target a compilation kept in ``keep`` whose
    name ends in ``suffix`` (``ptx``, the PTX; ``cpp1.ii``, the preprocessed
    device source), or ``None`` for a unit with no device code.

    A compilation into an object, which also compiles host code, tags each
    device file with its virtual architecture
    (``<stem>.compute_100a.ptx``); one into a cubin compiles device code
    alone and does not (``<stem>.ptx``).
    """  # noqa: D205
    name = request.target.name
    if not name.startswith("sm_"):
        raise SystemExit(f"expected an sm_* CUDA target, got {name!r}")
    architecture = f"compute_{name.removeprefix('sm_')}"
    found = sorted(keep.glob(f"*.{architecture}.{suffix}"))
    if not found and not any(keep.glob("*.compute_*")):
        found = sorted(keep.glob(f"*.{suffix}"))
    if len(found) > 1:
        raise SystemExit(
            f"the compilation kept several {suffix} files of {architecture} "
            f"in {keep}: {[one.name for one in found]}"
        )
    return found[0] if found else None


@dataclasses.dataclass
class Ordering:
    """The launch order a module's kernels state (:func:`dependence`)."""

    #: The predecessors each kernel names for its upstream pointers.
    required: dict[str, set[str]] = dataclasses.field(default_factory=dict)
    #: The kernels whose statement that they release their dependents after
    #: their wait holds, by their PTX and their unqualified names.
    verified: set[str] = dataclasses.field(default_factory=set)

    def add(self, other: Ordering) -> None:
        """Gather ``other``'s statements into this one."""
        for name, predecessors in other.required.items():
            self.required.setdefault(name, set()).update(predecessors)
        self.verified |= other.verified

    def refuse(self, module: str) -> None:
        """Refuse a module one of whose kernels names an upstream pointer's
        predecessor that the module does not define with a verified release
        after its wait (:func:`hlse_compile.pdl.released`).
        """  # noqa: D205
        missing = [
            f"  {name} reads before its wait what it states its predecessor "
            f"{predecessor} ordered, but {module} defines no {predecessor} "
            "whose release after its wait the check verified "
            "(HLSE_PDL_TRIGGER_AFTER_WAIT)"
            for name, predecessors in sorted(self.required.items())
            for predecessor in sorted(predecessors)
            if predecessor not in self.verified
        ]
        if missing:
            raise SystemExit(
                "the dependency-wait contract of programmatic dependent "
                "launch is broken:\n" + "\n".join(missing)
            )


def dependence(
    ptx: pathlib.Path,
    source: pathlib.Path,
    kernels: Mapping[str, Mapping[str, str] | None],
    preprocessed: pathlib.Path | None = None,
    owned: Sequence[pathlib.Path] = (),
) -> Ordering:
    """Refuse the build when a kernel of ``ptx`` breaks the dependency-wait
    contract (:func:`hlse_compile.pdl.check`), naming each offending
    instruction, its line in that PTX and the parameter it reaches; the
    kernels' launch-order statements otherwise.

    A kernel that states it releases its dependents after its wait is held
    to it (:func:`hlse_compile.pdl.released`) and, when it holds, is
    verified; a kernel that names an upstream pointer requires its named
    predecessor to be verified, which the caller decides over the whole
    module (:meth:`Ordering.refuse`).

    ``kernels`` are the entries checked, each with its parameters' types when
    the build states them (a cubin module's signature), else ``None``: its
    parameters are then named as its definition in ``preprocessed``, the
    unit's preprocessed device source, names them. With ``owned``, such a
    kernel is checked only when its definition lies in one of those
    directories: a kernel a third-party header defines (a pinned source, a
    distribution's data tree) keeps its vendor's contract, which this
    repository does not state.
    """  # noqa: D205
    text = ptx.read_text()
    device = preprocessed.read_text() if preprocessed is not None else None
    roots = [root.resolve() for root in owned]
    refused = []
    ordering = Ordering()
    try:
        for name, types in kernels.items():
            if types is None and device is not None and roots:
                file = pdl.defined_in(text, name, device)
                if file is not None:
                    path = (source.parent / file).resolve()
                    if not any(path.is_relative_to(root) for root in roots):
                        continue
            violations = pdl.check(text, name, types, device)
            predecessors, triggers = pdl.ordering(text, name)
            if predecessors:
                ordering.required[name] = predecessors
            if triggers:
                unreleased = pdl.released(text, name)
                violations.extend(unreleased)
                if not unreleased:
                    ordering.verified |= {name, pdl.unqualified(name) or name}
            if violations:
                refused.append(
                    f"{name} breaks the dependency-wait contract of "
                    f"programmatic dependent launch in {source} ({ptx}):\n"
                    + "\n".join(f"  {violation}" for violation in violations)
                )
    finally:
        pdl.clear_caches()
    if refused:
        raise SystemExit("\n".join(refused))
    return ordering


def released_by(predecessors: Sequence[pathlib.Path]) -> Ordering:
    """The kernels of the PTX files ``predecessors`` whose statement that
    they release their dependents after their wait holds
    (:func:`hlse_compile.pdl.released`); a statement that does not hold
    refuses the build.

    A kernel the files define several times (one predecessor compiled with
    several sets of definitions) is verified only when every definition of it
    states and keeps that release: each is a variant its own module may
    launch.
    """  # noqa: D205
    defined: dict[str, int] = {}
    stated: dict[str, int] = {}
    refused = []
    try:
        for ptx in predecessors:
            text = ptx.read_text()
            for name in pdl.entries(text):
                defined[name] = defined.get(name, 0) + 1
                _, triggers = pdl.ordering(text, name)
                if not triggers:
                    continue
                unreleased = pdl.released(text, name)
                if unreleased:
                    refused.append(
                        f"{name} breaks its release after its wait in {ptx}:\n"
                        + "\n".join(
                            f"  {violation}" for violation in unreleased
                        )
                    )
                    continue
                stated[name] = stated.get(name, 0) + 1
    finally:
        pdl.clear_caches()
    if refused:
        raise SystemExit(
            "the dependency-wait contract of programmatic dependent launch "
            "is broken:\n" + "\n".join(refused)
        )
    ordering = Ordering()
    for name, count in defined.items():
        if stated.get(name, 0) == count:
            ordering.verified |= {name, pdl.unqualified(name) or name}
    return ordering


#: Source file suffixes that nvcc delegates directly to the host C/C++
#: compiler when ``Unit.cuda`` is false (no device PTX is emitted).
_HOST_ONLY_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cxx"})


def _needs_device_keep(unit: Unit, dependent: bool) -> bool:
    """Whether compiling ``unit`` on a dependent-launch target can emit device
    PTX that :func:`dependence` must verify.
    """  # noqa: D205
    if not dependent:
        return False
    if unit.cuda:
        return True
    return unit.source.suffix.lower() not in _HOST_ONLY_SUFFIXES


def objects(
    request: Request,
    units: Sequence[Unit],
    directory: pathlib.Path,
    predecessors: Sequence[Unit] = (),
) -> list[pathlib.Path]:
    """Compile each unit into an object in ``directory``; the objects, in the
    units' order.

    On a target that launches dependent grids, each unit's kernels that wait
    on their predecessors are held to the dependency-wait contract
    (:func:`dependence`): a native module's entry may launch any of them with
    programmatic dependent launch, and the PTX states no parameter's type, so
    each is checked with every 64-bit parameter taken for a pointer and its
    parameters named as its definition in the unit's preprocessed device
    source names them. A kernel defined outside the package's sources and the
    shared kernel headers is a third party's and is not checked.

    ``predecessors`` are units of other modules whose kernels the module's
    kernels name as the predecessor of an upstream pointer
    (``HLSE_PDL_UPSTREAM``), each with the definitions its own module compiles
    it with, once for every variant launched directly before them: each is
    compiled to PTX alone, linked into nothing, and its kernels' release after
    their wait is verified there (:func:`released_by`).
    """  # noqa: D205
    made = [
        directory / f"{index}-{unit.source.name}.o"
        for index, unit in enumerate(units)
    ]
    dependent = request.target.dependent_launch
    keeps = [
        directory / f"{index}-{unit.source.name}.keep"
        if _needs_device_keep(unit, dependent)
        else None
        for index, unit in enumerate(units)
    ]
    for keep in keeps:
        if keep is not None:
            keep.mkdir()
    # Without dependent launch no kernel starts before its predecessor ends,
    # so no predecessor's release is verified.
    checked = predecessors if dependent else ()
    stated = [
        directory / f"predecessor-{index}-{unit.source.stem}.ptx"
        for index, unit in enumerate(checked)
    ]
    run(
        request,
        [
            (
                compile_command(request, unit, output, keep=keep),
                f"compiling {unit.source}",
            )
            for unit, output, keep in zip(units, made, keeps, strict=True)
        ]
        + [
            (
                compile_command(request, unit, output, form="ptx"),
                f"compiling the predecessor {unit.source}",
            )
            for unit, output in zip(checked, stated, strict=True)
        ],
    )
    # A kernel's predecessor may be another unit's, or another module's
    # compiled here to PTX: the launch-order statements are decided over the
    # whole module.
    ordering = released_by(stated)
    for unit, keep in zip(units, keeps, strict=True):
        ptx = kept(request, keep, "ptx") if keep is not None else None
        if ptx is not None:
            waiting = pdl.entries(ptx.read_text())
            preprocessed = kept(request, keep, "cpp1.ii")
            ordering.add(
                dependence(
                    ptx,
                    unit.source,
                    dict.fromkeys(waiting),
                    preprocessed,
                    [request.package, *includes(request)],
                )
            )
    ordering.refuse(request.module)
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
    (:func:`hlse_compile.fetch.library`), is found by the linker in
    its own directory by its exact name, after the objects that call it, so
    the module needs it by the soname the file states.
    """  # noqa: D205
    found = [library(request, name) for name in libraries]
    with scratch(request) as link_scratch:
        # Export only `hlse_*` C ABI entries so internal C++ symbols never
        # interpose across concurrent module generations in one engine process.
        exports = link_scratch / "exports.map"
        exports.write_text("{\n  global:\n    hlse_*;\n  local:\n    *;\n};\n")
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
    request: Request,
    units: Sequence[Unit],
    libraries: Sequence[str] = (),
    predecessors: Sequence[Unit] = (),
) -> None:
    """Compile ``units`` and link them with the named libraries into the
    request's ``module.so``; a unit that names a library's headers gets them
    (:func:`library`). ``predecessors`` are other modules' units whose kernels
    the module's kernels read upstream pointers after (:func:`objects`).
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
            predecessors,
        )
        link(
            request,
            made,
            request.output / MODULE_SO,
            standard=standards.pop(),
            libraries=libraries,
        )


def cubin(
    request: Request,
    unit: Unit,
    kernel: Kernel,
    predecessors: Sequence[Unit] = (),
) -> None:
    """Compile ``unit`` into ``module.cubin`` and write its launch metadata.

    The metadata is what ``ops`` reads of a cubin module
    (``ops::CubinMetadata``): the kernel's symbol, its warps, one block per
    cluster, its dynamic shared memory, an ordinary launch without global or
    profile scratch, and its signature in parameter order; it also records the
    definitions the unit was compiled with, the module's compile constants.

    A kernel launched with programmatic dependent launch is held to the
    dependency-wait contract (:func:`dependence`) with the parameter types its
    signature states. A cubin module holds one kernel, so the predecessor an
    upstream pointer of it names is another module's: ``predecessors`` are
    that module's units, stated as for :func:`native` (:func:`objects`).
    """
    output = request.output
    dependent = bool(kernel.pdl and request.target.dependent_launch)
    with scratch(request) as directory:
        keep = directory if dependent else None
        command = compile_command(
            request, unit, output / MODULE_CUBIN, form="cubin", keep=keep
        )
        # Without dependent launch no kernel starts before its predecessor
        # ends, so no predecessor's release is verified. The predecessors'
        # PTX lies apart from the PTX the compilation keeps.
        checked = predecessors if dependent else ()
        apart = directory / "predecessors"
        if checked:
            apart.mkdir()
        stated = [
            apart / f"{index}-{one.source.stem}.ptx"
            for index, one in enumerate(checked)
        ]
        run(
            request,
            [(command, f"compiling {unit.source}")]
            + [
                (
                    compile_command(request, one, path, form="ptx"),
                    f"compiling the predecessor {one.source}",
                )
                for one, path in zip(checked, stated, strict=True)
            ],
        )
        if keep is not None:
            ptx = kept(request, keep, "ptx")
            if ptx is None:
                raise SystemExit(
                    f"the compilation of {unit.source} kept no PTX"
                )
            ordering = released_by(stated)
            ordering.add(
                dependence(ptx, unit.source, {kernel.name: kernel.signature})
            )
            ordering.refuse(request.module)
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
