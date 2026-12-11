"""The packages a test serves and runs again.

A deployment is a package (``docs/configuration.md``): a Rust crate whose
``Cargo.toml`` states the package's name, which is the deployment's, and
the deployment's options in ``[package.metadata.hlse]``.
``hlse serve <package>`` starts the deployment it states; running the
same command again while the name serves is the deployment's update
(:func:`hlse_testing.admin.apply`).

A test states the options as the tree that table holds: nested mappings for
its tables, lists for its arrays (an array of tables a list of mappings),
and strings, numbers and booleans for its values, as :mod:`tomllib` reads
the file and :mod:`tomli_w` writes it. :func:`merged` composes such trees
and :func:`without` removes options from one, and :func:`write` writes one
as a package directory.
"""

from __future__ import annotations

import importlib.util
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import tomli_w

#: The package's manifest.
MANIFEST = "Cargo.toml"

#: The package's lock file: the versions its dependencies resolve at.
LOCK = "Cargo.lock"

#: A configuration tree: what a package's ``[package.metadata.hlse]``
#: states.
Config = Mapping[str, Any]

#: The ``main`` of a package that registers nothing: every package it runs
#: is built in.
EMPTY_MAIN = "fn main() {}\n"

#: The ``main`` of a deployment of the MiniMax-H3 package, which registers
#: its model and its pipeline's rules for ``MiniMaxH3ModularPipeline``.
MINIMAX_H3_MAIN = "fn main() {\n    minimax_h3::register();\n}\n"


def merged(*configs: Config) -> dict[str, Any]:
    """The configuration `configs` state together, a later one over an
    earlier one: a table two of them state holds the options of both, and an
    option two of them state, or an array, takes the later value whole.
    """  # noqa: D205
    result: dict[str, Any] = {}
    for config in configs:
        for key, value in config.items():
            earlier = result.get(key)
            if isinstance(earlier, Mapping) and isinstance(value, Mapping):
                result[key] = merged(earlier, value)
            elif isinstance(value, Mapping):
                result[key] = merged(value)
            else:
                result[key] = value
    return result


def without(config: Config, *removed: str) -> dict[str, Any]:
    """`config` less the options `removed` names, each a dotted path of
    tables to an option or a table (``moe_config.expert_order``); a path
    `config` does not state is no change.
    """  # noqa: D205
    result = merged(config)
    for path in removed:
        *tables, option = path.split(".")
        table: Any = result
        for name in tables:
            table = table.get(name)
            if not isinstance(table, dict):
                break
        else:
            table.pop(option, None)
    return result


def manifest(
    name: str,
    config: Config,
    dependencies: Mapping[str, Any] | None = None,
) -> str:
    """The ``Cargo.toml`` of the package `name` whose options are `config`
    and whose ``[dependencies]`` are `dependencies`; a repository of its
    own, outside any workspace that encloses its directory.
    """  # noqa: D205
    package: dict[str, Any] = {
        "name": name,
        "version": "0.1.0",
        "edition": "2024",
        "publish": False,
        "metadata": {"hlse": dict(config)},
    }
    tree: dict[str, Any] = {"package": package}
    if dependencies:
        tree["dependencies"] = dict(dependencies)
    tree["workspace"] = {}
    return tomli_w.dumps(tree)


def package_dir(repository: Path, name: str) -> Path:
    """Resolve a workspace SDK crate or WebAssembly package by name."""
    if name == "hlse":
        return repository / "sdk" / "hlse"
    if name == "layers":
        return repository / "packages" / "layers"
    for group in (
        "builtins",
        "kernels",
        "models",
        "protocols",
        "runners",
        "tiers",
    ):
        candidate = repository / "packages" / group / name
        if (candidate / MANIFEST).exists():
            return candidate
    direct = repository / "packages" / name
    if (direct / MANIFEST).exists():
        return direct
    test_pkg = repository / "tests" / "packages" / name
    if (test_pkg / MANIFEST).exists():
        return test_pkg
    raise FileNotFoundError(f"package {name!r} not found under {repository}")


def path_dependencies(repository: Path, *names: str) -> dict[str, Any]:
    """The ``[dependencies]`` of a deployment package pointing at the
    interface crate (``hlse``) and every workspace package in `names`.
    """  # noqa: D205
    return {
        name: {"path": str(package_dir(repository, name))}
        for name in ("hlse", *names)
    }


def minimax_h3(repository: Path) -> dict[str, Any]:
    """What a deployment of MiniMax-H3 is composed of, as :func:`write` and
    ``Deployments.serve`` take it: the interface crate and the tree's
    ``packages/models/minimax-h3`` as its ``dependencies``, the ``main`` that
    registers the package (:data:`MINIMAX_H3_MAIN`), and the tree's lock
    file as its ``lock``, so that the deployment's registry dependencies
    resolve offline at the versions the tree builds with.
    """  # noqa: D205
    return {
        "dependencies": path_dependencies(repository, "minimax-h3"),
        "main": MINIMAX_H3_MAIN,
        "lock": repository / LOCK,
    }


def minimax_h3_ulysses4() -> dict[str, Any]:
    """Base options for a four-GPU Ulysses-4 MiniMax-H3/FastH3 deployment on one
    host (a TP4 text encoder, Ulysses-4 denoiser, and temporal-unit video/audio
    decoders sharing one worker group).
    """  # noqa: D205
    return {
        "model": "FastVideo/FastVideo-FastH3-8-Step-V2",
        "served_model_name": "FastH3",
        "worker_groups": [
            {
                "id": "model",
                "ranks": ["cuda:0-3"],
                "queue_depth": 6,
                "blocks": {
                    "transformer": {
                        "sequence_parallel": {
                            "kind": "ulysses",
                            "ulysses_degree": 4,
                        }
                    },
                    "text_encoder": {"tensor_parallel_size": 4},
                    "video_decoder": {"distribution": "temporal_units"},
                    "audio_decoder": {"distribution": "temporal_units"},
                },
            }
        ],
    }


def minimax_h3_ulysses4x2_two_host() -> dict[str, Any]:
    """Base options for a two-host, eight-GPU Ulysses-4x2 FastH3 deployment
    with split ``text`` and ``flow`` worker groups across ``host-0`` and
    ``host-1``.
    """  # noqa: D205
    return {
        "model": "FastVideo/FastVideo-FastH3-8-Step-V2",
        "served_model_name": "FastH3",
        "hosts": ["host-0", "host-1"],
        "worker_groups": [
            {
                "id": "text",
                "copies": 2,
                "ranks": ["host-0/cuda:0-3", "host-1/cuda:0-3"],
                "queue_depth": 6,
                "mem_fraction_static": 0.26,
                "blocks": {
                    "text_encoder": {"tensor_parallel_size": 4},
                },
            },
            {
                "id": "flow",
                "copies": 2,
                "ranks": ["host-0/cuda:0-3", "host-1/cuda:0-3"],
                "queue_depth": 6,
                "mem_fraction_static": 0.73,
                "blocks": {
                    "transformer": {
                        "sequence_parallel": {
                            "kind": "ulysses",
                            "ulysses_degree": 4,
                            "projection": "exchange",
                        }
                    },
                    "video_decoder": {"distribution": "temporal_units"},
                    "audio_decoder": {"distribution": "temporal_units"},
                },
            },
        ],
    }


def dependencies(package: Path) -> dict[str, Any]:
    """The ``[dependencies]`` of the package in the directory `package`."""
    tree = tomllib.loads((package / MANIFEST).read_text())
    return dict(tree.get("dependencies", {}))


def read(package: Path) -> dict[str, Any]:
    """The options of the package in the directory `package`."""
    tree = tomllib.loads((package / MANIFEST).read_text())
    metadata = tree["package"].get("metadata", {})
    return dict(metadata.get("hlse", {}))


def write(
    package: Path,
    config: Config,
    *,
    dependencies: Mapping[str, Any] | None = None,
    main: str | None = None,
    lock: Path | None = None,
) -> Path:
    """Write the package of `config`'s options into the directory
    `package`, created when missing, its name the directory's: its
    manifest, with `dependencies` as its ``[dependencies]`` when given, its
    ``src/main.rs``, `main` when given and kept as it is otherwise, and its
    lock file, a copy of the file `lock` when given. Cargo keeps the
    versions a lock states for the dependencies the package has and drops
    its other entries. The directory.
    """  # noqa: D205
    package.mkdir(parents=True, exist_ok=True)
    stated = dependencies
    if stated is None and (package / MANIFEST).exists():
        # A package written again keeps the dependencies it had.
        written = tomllib.loads((package / MANIFEST).read_text())
        stated = written.get("dependencies")
    (package / MANIFEST).write_text(manifest(package.name, config, stated))
    source = package / "src" / "main.rs"
    if main is not None or not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(main if main is not None else EMPTY_MAIN)
    if lock is not None:
        (package / LOCK).write_text(lock.read_text())
    return package


def on_hosts(config: Config, hosts: Sequence[str]) -> dict[str, Any]:
    """`config`, a deployment over the hosts its ``hosts`` lists, moved to
    `hosts`, host for host by position: its ``hosts`` becomes `hosts`, and a
    rank of its ``worker_groups`` placed on its n-th host
    (``<host>/<device>``) is placed on the n-th of `hosts`.

    A checked-in package of several hosts names the hosts it was written
    for; a case serves it on the hosts it runs on.

    Raises:
        ValueError: When the two lists differ in length, or a rank names a
            host the package does not list.
    """  # noqa: D205
    stated = list(config.get("hosts", []))
    if len(stated) != len(hosts):
        raise ValueError(f"the package lists hosts {stated}, not {len(hosts)}")
    renamed = dict(zip(stated, hosts, strict=True))

    def placed(rank: str) -> str:
        host, separator, device = rank.rpartition("/")
        if not separator:
            return rank
        if host not in renamed:
            raise ValueError(f"rank {rank} lies on no host of {stated}")
        return f"{renamed[host]}/{device}"

    groups = [
        {**group, "ranks": [placed(rank) for rank in group.get("ranks", [])]}
        for group in config.get("worker_groups", [])
    ]
    moved = merged(config, {"hosts": list(hosts)})
    if groups:
        moved["worker_groups"] = groups
    return moved


def load_module(name: str, path: Path, *, register: bool = False) -> ModuleType:
    """Load a standalone Python module from `path` under `name`.

    Set `register=True` when the module defines dataclasses or other types
    that resolve postponed annotations through ``sys.modules[name]``.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
