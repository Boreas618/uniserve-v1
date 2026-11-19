"""A module root built ahead of serving, which a start reads first.

The case of ``specs/design.md`` §7 (sharing, hosts without a toolchain) and
§14.2 stage 2.

``uniserve compile <package> <root>`` starts the dense Qwen3 deployment on
the case's GPU with the compile cache's roots replaced by ``root`` alone and
ends once it serves: ``root`` then holds every module the deployment's start
loads, each a committed directory named by its key, and the ``toolchain``
record. A second deployment of the same options names ``root`` in
``compile_config.read_only_roots`` and a writable root of its own; it serves
a request, and its writable root holds no module and no compile job's log:
every module its start loaded was found in the shipped root.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from uniserve_testing import chat
from uniserve_testing.assets import CHECKPOINTS
from uniserve_testing.deployments import Deployments, runtime_directory

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3-dense"),
]

#: The deployment's served model name.
NAME = "qwen3-dense"

#: The record that makes a module directory a committed module
#: (``compile::COMMITTED``).
COMMITTED = ".committed"

#: A bound on the command, in seconds (scaled): a start that compiles every
#: kernel of the model, several minutes on one host's compile jobs.
COMPILE_S = 3600.0


def options(compile_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """The options of the dense Qwen3 deployment, with `compile_config`."""
    stated: dict[str, Any] = {
        "model": CHECKPOINTS["qwen3-dense"].model,
        "served_model_name": NAME,
        "max_model_len": 4096,
        "max_running_requests": 16,
        "kv_cache_config": {"host_gib": 8},
    }
    if compile_config is not None:
        stated["compile_config"] = compile_config
    return stated


def modules(root: Path) -> list[str]:
    """The keys of the committed modules `root` holds."""
    return sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir() and (entry / COMMITTED).is_file()
    )


def test_a_start_reads_a_root_built_ahead_and_compiles_nothing(
    deployments: Deployments,
) -> None:
    """A root `uniserve compile` built holds every module the deployment's
    start loads: a start that reads it first serves with nothing compiled
    into its own writable root.
    """  # noqa: D205
    shipped = deployments.directory / "shipped"
    package = deployments.package("qwen3-ahead", options())
    log = deployments.directory / "compile.log"
    with (
        runtime_directory(deployments.uniserve) as runtime,
        log.open("wb") as out,
    ):
        ended = subprocess.run(
            [str(deployments.uniserve), "compile", str(package), str(shipped)],
            env=deployments.environment(runtime),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            timeout=COMPILE_S * deployments.settings.time_scale,
            check=False,
        )
    assert ended.returncode == 0, log.read_text(errors="replace")[-4000:]
    built = modules(shipped)
    assert built, "the command compiled no module"
    assert (shipped / "toolchain").read_text().strip()

    local = deployments.directory / "local"
    roots = {"read_only_roots": [str(shipped)], "writable_root": str(local)}
    with deployments.serve(
        options(roots),
        name="qwen3-shipped",
    ) as server:
        reply = chat.complete(
            server.base_url,
            chat.body(NAME, "Name three prime numbers.", 16, temperature=0.0),
        )
    assert reply["usage"]["completion_tokens"] > 0, reply

    print(f"{len(built)} modules built ahead; the second start compiled none")
    assert modules(local) == []
    assert list((local / ".logs").iterdir()) == []
    # The shipped root was read, never written: it holds the modules it held.
    assert modules(shipped) == built
