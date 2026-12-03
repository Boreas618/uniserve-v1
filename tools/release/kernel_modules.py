r"""Build every CUDA kernel module that deployments request, from a source tree.

A deployment's compile cache (``<cache>/evoserve/deployments/<name>/modules``)
holds one directory per module the deployment's server compiled, whose
``.committed`` record states the build module (``"source": "cuda <module>"``),
the compile constants and the target. Those records are the configurations a
live server requests: a build module with compile constants (a multi-kernel
module, a kernel templated on its shape) is only meaningful with them, and the
tree does not state them anywhere else.

For every distinct CUDA record of the given caches this tool builds the
module from ``TREE``'s packages with ``TREE``'s compile driver, exactly as a
compile job does (the build module's ``compile(request)``: ``cuda.native``'s
objects, dependency-wait check and link, or ``cuda.cubin``), for the record's
target, and writes one JSON line per module to ``OUTPUT/modules.jsonl``:

- ``built``: the module compiled, passed the dependency-wait check and linked;
- ``failed``: it did not, with the first error of the build's output (the
  first ``error`` line nvcc printed, else the driver's refusal) in ``error``
  and the whole output in ``OUTPUT/logs/<item>.log``;
- ``absent``: the tree has no build module of the record's name (a module
  renamed or removed since the cache was written).

A record names its build module but not its package, and some names are
shared (the generic ``build``): such a record is resolved from its build log
(``<modules>/.logs/<key>.log``), which names the units the build compiled
from its staged copy (``.work/<unit>``); the package is the directory whose
build module of that name compiles all of them.

With ``--against BASE``, a previous run's ``modules.jsonl`` (the base tip's),
the tool fails exactly when a module the base built does not build from
``TREE``, which a stale record (constants a build module no longer accepts)
cannot cause; without it, when any module fails.

Each module is built by a child process of this file (``--one``) whose import
path puts ``TREE``'s compile driver and kernel headers first, run with this
interpreter, which must have the compile driver's dependencies: run the tool
with ``TREE``'s compile environment, for example

    uv run --locked --project TREE/backends/compile/python python \
        tools/release/kernel_modules.py TREE OUTPUT CACHE_MODULES...

At most ``--parallel`` modules build at once, each with ``--jobs`` compiler
processes (``MAX_JOBS`` is set to it), so at most their product of nvcc
processes run; size them to the host's memory.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

#: A unit a build compiled from its staged copy, as its build log names it.
STAGED_UNIT = re.compile(r"\.work/([\w./-]+?\.(?:cu|cpp))(?=[\s:(]|$)")

#: An error line of nvcc, the host compiler or the linker.
ERROR = re.compile(r"(?:^|\s)(?:error|fatal error)\b|: error:|^ERROR", re.I)


def build_modules(tree: pathlib.Path) -> dict[str, list[pathlib.Path]]:
    """The tree's tracked Python files under ``packages/`` and
    ``tests/packages/``, by module name: the directories each name is
    defined in.
    """  # noqa: D205
    listed = subprocess.run(
        [
            "git",
            "-C",
            str(tree),
            "ls-files",
            "--",
            "packages",
            "tests/packages",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    found: dict[str, list[pathlib.Path]] = collections.defaultdict(list)
    for name in listed:
        path = pathlib.PurePosixPath(name)
        if path.suffix == ".py":
            found[path.stem].append(tree / path.parent)
    return found


def resolve(
    module: str,
    log: pathlib.Path,
    modules: dict[str, list[pathlib.Path]],
) -> list[tuple[pathlib.Path, str]]:
    """The package directories and build modules that built the record: the
    only build module of the record's name, else those that compile every unit
    the build log names.

    A package that embeds its build file in its own code states it under the
    generic name ``build`` (``build.py`` in the compile key), so a record of
    that name may have been built by any build module of the tree
    (``<name>_build.py``); its log's units decide which.
    """  # noqa: D205
    if module == "build":
        candidates = [
            (package, name)
            for name, packages in modules.items()
            if name == "build" or name.endswith("_build")
            for package in packages
        ]
    else:
        candidates = [(package, module) for package in modules.get(module, [])]
        if len(candidates) <= 1:
            return candidates
    units = (
        set(STAGED_UNIT.findall(log.read_text(errors="replace")))
        if log.is_file()
        else set()
    )
    if not units:
        return []
    return [
        (package, name)
        for package, name in candidates
        if all((package / unit).is_file() for unit in units)
        and all(
            pathlib.PurePosixPath(unit).name
            in (package / f"{name}.py").read_text()
            for unit in units
        )
    ]


def plan(
    tree: pathlib.Path, caches: list[pathlib.Path]
) -> tuple[list[dict], list[dict]]:
    """The distinct modules the caches' CUDA records request, each resolved to
    its package in ``tree``, and the records whose module the tree lacks.
    """  # noqa: D205
    modules = build_modules(tree)
    items: dict[str, dict] = {}
    absent: dict[str, dict] = {}
    for cache in caches:
        for entry in sorted(cache.iterdir()):
            record = entry / ".committed"
            if not record.is_file():
                continue
            stated = json.loads(record.read_text())
            kind, _, module = stated["source"].partition(" ")
            if kind != "cuda":
                continue
            pins = cache.parent / "pins"
            built_by = resolve(
                module, cache / ".logs" / f"{entry.name}.log", modules
            )
            constants = json.dumps(stated["constants"], sort_keys=True)
            if not built_by:
                key = f"{module} {constants}"
                absent.setdefault(
                    key,
                    {
                        "module": module,
                        "constants": stated["constants"],
                        "target": stated["target"],
                        "status": "absent",
                    },
                )
                continue
            for package, name in built_by:
                relative = str(package.relative_to(tree))
                key = f"{relative} {name} {constants} {stated['target']}"
                items.setdefault(
                    key,
                    {
                        "package": relative,
                        "module": name,
                        "constants": stated["constants"],
                        "target": stated["target"],
                        "pins": str(pins) if pins.is_dir() else None,
                    },
                )
    return list(items.values()), list(absent.values())


def identity(item: dict) -> str:
    """A module's identity across trees: its package, build module, constants
    and target.
    """  # noqa: D205
    return json.dumps(
        [
            item.get("package"),
            item["module"],
            item["constants"],
            item["target"],
        ],
        sort_keys=True,
    )


def first_error(output: str) -> str:
    """The first error line of a build's output, else its last line."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        if ERROR.search(line):
            return line[:600]
    return lines[-1][:600] if lines else ""


def build(
    tree: pathlib.Path,
    item: dict,
    output: pathlib.Path,
    jobs: int,
    timeout: float,
) -> dict:
    """Build one module in a child process; ``item`` with its status, first
    error and seconds.
    """  # noqa: D205
    tag = hashlib.sha1(identity(item).encode()).hexdigest()[:16]
    logs = output / "logs"
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"{tag}-", dir=output) as scratch:
        command = [
            sys.executable,
            "-I",
            str(pathlib.Path(__file__).resolve()),
            "--one",
            json.dumps({**item, "tree": str(tree), "output": scratch}),
            "--jobs",
            str(jobs),
        ]
        environment = dict(os.environ, MAX_JOBS=str(jobs))
        try:
            child = subprocess.run(
                command,
                cwd=tree / item["package"],
                env=environment,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            text = child.stdout + child.stderr
            built = child.returncode == 0
        except subprocess.TimeoutExpired as expired:
            text = f"{expired.stdout or ''}{expired.stderr or ''}"
            text += f"\nthe build ran past its limit of {timeout:.0f} s"
            built = False
    seconds = round(time.monotonic() - start, 1)
    result = {**item, "status": "built" if built else "failed"}
    result["seconds"] = seconds
    if not built:
        logs.mkdir(exist_ok=True)
        (logs / f"{tag}.log").write_text(text)
        result["error"] = first_error(text)
        result["log"] = str(logs / f"{tag}.log")
    return result


def one(stated: str, jobs: int) -> None:
    """Build the module ``stated`` names (a child of :func:`build`) with its
    tree's compile driver and kernel headers.
    """  # noqa: D205
    item = json.loads(stated)
    tree = pathlib.Path(item["tree"])
    compile_root = tree / "backends" / "compile" / "python"
    sys.path[:0] = [
        str(compile_root / "src"),
        str(compile_root / "kernels" / "src"),
        str(tree / item["package"]),
    ]
    import importlib

    from evoserve_compile import request as request_module
    from evoserve_compile import toolchain

    output = pathlib.Path(item["output"])
    request = request_module.Request(
        kind="cuda",
        key="gate",
        module=item["module"],
        kernel=None,
        fields=item["constants"],
        package=tree / item["package"],
        output=output / "module",
        target=request_module.Target.named(item["target"]),
        jobs=jobs,
        cache=pathlib.Path(item["pins"] or output / "pins"),
        misses=output / "misses",
        toolchain=toolchain.describe(),
    )
    request.output.mkdir()
    importlib.import_module(item["module"]).compile(request)


def main() -> int:
    """Run the tool; its exit status is whether the gate holds."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tree", nargs="?", type=pathlib.Path)
    parser.add_argument("output", nargs="?", type=pathlib.Path)
    parser.add_argument("caches", nargs="*", type=pathlib.Path)
    parser.add_argument("--against", type=pathlib.Path)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--one", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.one is not None:
        one(arguments.one, arguments.jobs)
        return 0
    if arguments.tree is None or arguments.output is None:
        parser.error("TREE, OUTPUT and at least one CACHE_MODULES are needed")
    if not arguments.caches:
        parser.error("at least one deployment's modules directory is needed")

    tree = arguments.tree.resolve()
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    items, absent = plan(tree, [cache.resolve() for cache in arguments.caches])
    items.sort(key=lambda item: (item["package"], item["module"]))
    print(f"{len(items)} modules to build, {len(absent)} records absent")

    results = list(absent)
    with (
        (output / "modules.jsonl").open("w") as lines,
        concurrent.futures.ThreadPoolExecutor(arguments.parallel) as pool,
    ):
        for record in absent:
            lines.write(json.dumps(record) + "\n")
        futures = [
            pool.submit(
                build,
                tree,
                item,
                output,
                arguments.jobs,
                arguments.timeout,
            )
            for item in items
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            lines.write(json.dumps(result) + "\n")
            lines.flush()
            if result["status"] == "failed":
                print(
                    f"FAILED {result['package']} {result['module']} "
                    f"{json.dumps(result['constants'], sort_keys=True)}: "
                    f"{result['error']}",
                    flush=True,
                )

    counts = collections.Counter(result["status"] for result in results)
    print(
        ", ".join(
            f"{count} {status}" for status, count in sorted(counts.items())
        )
    )

    failed = [result for result in results if result["status"] == "failed"]
    if arguments.against is not None:
        base = {
            identity(json.loads(line))
            for line in arguments.against.read_text().splitlines()
            if line.strip() and json.loads(line)["status"] == "built"
        }
        regressed = [result for result in failed if identity(result) in base]
        for result in regressed:
            print(
                f"REGRESSED {result['package']} {result['module']} "
                f"{json.dumps(result['constants'], sort_keys=True)}: "
                f"{result['error']}"
            )
        print(f"{len(regressed)} modules the base built fail")
        return 1 if regressed else 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
