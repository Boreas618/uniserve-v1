"""The ``hlse-compile`` program: the compile cache's environment.

The compile cache (``backends/builder``) runs it as ``python -m hlse_compile``
with the shared environment's interpreter and the sysroot's sources of this
package and of ``hlse_kernels`` on ``PYTHONPATH``, for three things:

``python -m hlse_compile toolchain --json``
    prints the toolchain description (:mod:`hlse_compile.toolchain`), which
    the cache reads once and digests into every key.

``python -m hlse_compile compile``
    compiles one source with one set of constants from the request on standard
    input (:mod:`hlse_compile.request`), run as a compile job in a
    workspace that holds the source's files, so the source's modules import as
    the interpreter imports any program's own. A Triton program is compiled by
    :mod:`hlse_compile.triton`; a CuTe DSL source's build module states
    ``spec(request)``, which :mod:`hlse_compile.cute_dsl` compiles; a CUDA
    source's build module states ``compile(request)``, which calls
    :mod:`hlse_compile.cuda`'s routines.

``python -m hlse_compile provision PIN --cache DIR``
    fetches and verifies a pinned third-party source into the cache of pins
    (:mod:`hlse_compile.fetch`): what the compile cache runs for each pinned
    file a compile job missed, since a job only reads the cache.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import sys
from collections.abc import Callable

from hlse_compile.request import Request


def _compile_triton(request: Request) -> None:
    from hlse_compile import triton

    triton.build(request)


def _compile_cute_dsl(request: Request) -> None:
    from hlse_compile import cute_dsl

    cute_dsl.build(request, importlib.import_module(request.module).spec)


def _compile_cuda(request: Request) -> None:
    importlib.import_module(request.module).compile(request)


#: How each source kind is compiled, importing each heavy compiler stack lazily
#: so ``toolchain --json``, ``provision``, and unrelated compile kinds never pay
#: for unused Triton or CuTe DSL imports.
DRIVERS: dict[str, Callable[[Request], None]] = {
    "triton": _compile_triton,
    "cute_dsl": _compile_cute_dsl,
    "cuda": _compile_cuda,
}


def compile_request(request: Request) -> None:
    """Compile the source ``request`` names into its output directory."""
    driver = DRIVERS.get(request.kind)
    if driver is None:
        raise SystemExit(
            f"a {request.kind} source is not compiled through this "
            f"environment; the compiled source kinds are {sorted(DRIVERS)}"
        )
    request.output.mkdir(parents=True, exist_ok=True)
    # The job runs the package's code, and the cache of pins is every job's:
    # the job only reads it, and what it misses the compile cache provisions.
    from hlse_compile import fetch

    fetch.read_only(request.misses)
    driver(request)


def describe_toolchain(as_json: bool) -> None:
    from hlse_compile import toolchain

    described = toolchain.describe()
    if as_json:
        print(described.to_json())
        return
    print(f"interpreter    {described.interpreter}")
    print(f"driver         {described.driver}")
    for name in (
        "kernels",
        "triton",
        "cute_dsl",
        "cuda",
        "cudnn",
        "host_compiler",
    ):
        entry = getattr(described, name)
        state = entry.get("available", f"missing: {entry.get('missing')}")
        print(f"{name:<14} {state}")


def provision(options: argparse.Namespace) -> int:
    from hlse_compile import fetch

    source = fetch.pin(options.pin)
    try:
        files = fetch.manifest(source, options.cache, options.offline)
        names = list(files) if options.all else options.file
        fetch.fetch(source, options.cache, names, options.jobs, options.offline)
    except fetch.FetchError as error:
        print(f"{source.name}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(fetch.describe(source, options.cache, files), indent=2))
    return 0


def arguments(argv: list[str] | None) -> argparse.Namespace:
    from hlse_compile import fetch

    parser = argparse.ArgumentParser(
        prog="hlse-compile",
        description="the compile cache's toolchain environment",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    described = commands.add_parser(
        "toolchain", help="describe this environment's toolchains"
    )
    described.add_argument(
        "--json",
        action="store_true",
        help="print the description the compile cache reads",
    )

    commands.add_parser("compile", help="compile the request on standard input")

    provisioned = commands.add_parser(
        "provision", help="fetch a pinned source into the cache"
    )
    provisioned.add_argument(
        "pin", choices=sorted(fetch.pins()), help="the pinned source"
    )
    provisioned.add_argument(
        "--cache",
        type=pathlib.Path,
        required=True,
        help="the cache of pinned sources",
    )
    provisioned.add_argument(
        "--file",
        action="append",
        default=[],
        metavar="NAME",
        help="a file, by manifest path",
    )
    provisioned.add_argument(
        "--all", action="store_true", help="every file of the pin"
    )
    provisioned.add_argument(
        "--jobs", type=int, default=1, help="files fetched at once"
    )
    provisioned.add_argument(
        "--offline", action="store_true", help="use only the cache"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    options = arguments(argv)
    if options.command == "toolchain":
        describe_toolchain(options.json)
        return 0
    if options.command == "compile":
        compile_request(Request.read(sys.stdin))
        return 0
    return provision(options)


if __name__ == "__main__":
    raise SystemExit(main())
