"""The Triton compile driver: a kernel to its cubin and metadata.

The compile cache compiles a Triton source by handing its request to
:func:`build`, and keeps what it writes into the request's output directory:
``module.cubin`` and ``metadata.json``, the metadata ``triton.compile`` itself
recorded for the module, with the launch signature and the compile-time
definitions (the values bound to the kernel's constexprs) added. Triton's own
AOT tool expresses neither clusters nor PDL nor global scratch
(``triton/tools/compile.py``), so the module is compiled through
``triton.compile`` on the request's target, which needs no GPU.

A Triton source writes no build code. Its kernel is a ``@triton.jit`` function
of the request's module, whose parameter list states the names and the order of
its arguments, and the constants the kernel package called ``module`` with
state everything the list does not, by the names Triton's launch takes them by
(``kernel[grid](..., num_warps=8)``):

- each argument's launch type, ``{"type": "*bf16", "aligned": true}``, an
  aligned argument being one Triton may assume a multiple of sixteen
  (``tt.divisibility``);
- each compile-time parameter's value; a value stated as a type
  (``{"type": "fp32"}``) is that Triton type;
- ``triton.compile``'s options by their own names (``num_warps``,
  ``num_stages``, ``num_ctas``, ``maxnreg``, and ``enable_fp_fusion``, false
  for a kernel whose products and sums round separately as eager operations
  round them).

The kernel's ``PDL`` parameter is its programmatic dependent launch: the
module's launch carries the attribute exactly when the constant is true and the
target has dependent launch.
"""

from __future__ import annotations

import importlib
import json
import pathlib
from collections.abc import Mapping
from typing import Any

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

from hlse_compile.request import Request, Target

#: The kernel parameter that carries the programmatic dependent launch.
DEPENDENT_LAUNCH_PARAMETER = "PDL"

#: The divisor an aligned argument is attributed with.
ALIGNMENT = 16

#: The options of ``triton.compile`` a constant may state, by Triton's names.
OPTIONS = frozenset(
    {"num_warps", "num_stages", "num_ctas", "maxnreg", "enable_fp_fusion"}
)


def recorded(value: Any) -> Any:
    """A compile-time value as JSON states it in a module's metadata.

    A Triton type becomes ``{"type": <Triton's name>}`` (``fp32``,
    ``int64``); a tuple becomes an array; any other value is JSON's own.
    """
    if isinstance(value, tl.dtype):
        return {"type": str(value)}
    if isinstance(value, (list, tuple)):
        return [recorded(item) for item in value]
    return value


def compile_time(value: Any) -> Any:
    """A constant as a constexpr takes it: a type stated as ``{"type": ...}``
    is that Triton type, a list a tuple, anything else itself.
    """  # noqa: D205
    if isinstance(value, dict) and set(value) <= {"type", "aligned"}:
        return tl.dtype(value["type"])
    if isinstance(value, list):
        return tuple(value)
    return value


def stated(
    kernels: Any,
    name: str,
    fields: Mapping[str, Any],
    target: Target,
    key: str,
) -> dict[str, Any]:
    """The compilation the constants ``fields`` state for kernel ``name`` of
    the source module ``kernels``: the kernel, its signature in parameter
    order (each a Triton type, or ``"constexpr"``), the compile-time values,
    the attributes of the aligned arguments by position, and
    ``triton.compile``'s options.

    Raises:
        SystemExit: When the constants leave a parameter of the kernel
            unbound, type an argument with something other than a type, or
            name what is neither a parameter nor an option.
    """  # noqa: D205
    kernel = getattr(kernels, name, None)
    if kernel is None:
        raise SystemExit(f"{key}: the source has no kernel {name}")

    # A module launches dependently only when its kernel runs the prologue
    # that waits for the grid before it.
    dependent = bool(fields.get(DEPENDENT_LAUNCH_PARAMETER, False)) and (
        target.dependent_launch
    )

    signature: dict[str, str] = {}
    constexprs: dict[str, Any] = {}
    attributes = {}
    for position, parameter in enumerate(kernel.params):
        parameter_name = parameter.name
        if parameter_name not in fields:
            raise SystemExit(
                f"{key}: the constants give the kernel's parameter "
                f"{parameter_name} no value"
            )
        value = fields[parameter_name]

        if parameter.is_constexpr:
            signature[parameter_name] = "constexpr"
            if parameter_name == DEPENDENT_LAUNCH_PARAMETER:
                constexprs[parameter_name] = dependent
            else:
                constexprs[parameter_name] = compile_time(value)
            continue

        if not (isinstance(value, dict) and "type" in value):
            raise SystemExit(
                f"{key}: the argument {parameter_name} is stated as {value!r}, "
                f"not as its launch type"
            )
        signature[parameter_name] = value["type"]
        if value.get("aligned", False):
            attributes[(position,)] = [["tt.divisibility", ALIGNMENT]]

    taken = {parameter.name for parameter in kernel.params}
    unknown = set(fields) - taken - OPTIONS
    if unknown:
        raise SystemExit(
            f"{key}: the constants name {sorted(unknown)}, which is neither a "
            f"parameter of {name} nor an option of triton.compile"
        )

    options = {option: fields[option] for option in OPTIONS if option in fields}
    options["launch_pdl"] = dependent
    return {
        "kernel": kernel,
        "signature": signature,
        "constexprs": constexprs,
        "attributes": attributes,
        "options": options,
    }


def workspace_caches(workspace: pathlib.Path) -> None:
    """Keep Triton's own directories in the job's ``workspace``.

    Triton caches each compilation in its cache directory and, on a later
    compilation of the same source and options, returns the files it finds
    there without checking them; it also reads kernels to override from a
    directory of its own. The defaults of all of them lie in the user's home
    (``~/.triton``), which every job of the host would share: a job compiles
    from its own sources alone, so each keeps them in its workspace, which the
    compile cache removes with the job.
    """
    home = workspace / ".triton"
    triton.knobs.cache.home_dir = str(workspace)
    triton.knobs.cache.dir = str(home / "cache")
    triton.knobs.cache.dump_dir = str(home / "dump")
    triton.knobs.cache.override_dir = str(home / "override")


def build(request: Request) -> None:
    """Compile the source and constants ``request`` names into its output
    directory.
    """  # noqa: D205
    if request.kernel is None:
        raise SystemExit(f"{request.key}: a Triton source names its kernel")
    previous_cache = (
        triton.knobs.cache.home_dir,
        triton.knobs.cache.dir,
        triton.knobs.cache.dump_dir,
        triton.knobs.cache.override_dir,
    )
    workspace_caches(request.package)
    try:
        compilation = stated(
            importlib.import_module(request.module),
            request.kernel,
            request.fields,
            request.target,
            request.key,
        )
        signature = compilation["signature"]
        target = request.target
        compiled = triton.compile(
            ASTSource(
                compilation["kernel"],
                signature,
                compilation["constexprs"],
                compilation["attributes"],
            ),
            target=GPUTarget(
                target.backend, target.capability, target.warp_size
            ),
            options=compilation["options"],
        )
    finally:
        (
            triton.knobs.cache.home_dir,
            triton.knobs.cache.dir,
            triton.knobs.cache.dump_dir,
            triton.knobs.cache.override_dir,
        ) = previous_cache

    out = request.output
    (out / "module.cubin").write_bytes(compiled.asm["cubin"])
    # The compilation's metadata is the JSON member of its group, the record
    # `triton.compile` wrote of `compiled.metadata`: its own serialization
    # keeps the target as an object and the backend's field order.
    metadata = next(
        path
        for name, path in compiled.metadata_group.items()
        if name.endswith(".json")
    )
    # The module states the parameters it takes at launch, in order and with
    # their types, so the backend holds a launch's arguments to them and
    # refuses a disagreement instead of leaving it to the driver. Triton drops
    # a kernel's constexprs from its parameters, and so does this list.
    written = json.loads(pathlib.Path(metadata).read_text())
    written["signature"] = {
        name: kind for name, kind in signature.items() if kind != "constexpr"
    }
    # The values bound to the kernel's constexprs, by name: the module's
    # compile-time definitions, as the CUDA driver records a cubin's.
    written["definitions"] = {
        name: recorded(value)
        for name, value in compilation["constexprs"].items()
    }
    (out / "metadata.json").write_text(json.dumps(written))
    print(
        json.dumps(
            {"key": request.key, "target": target.name, "symbol": compiled.name}
        )
    )
