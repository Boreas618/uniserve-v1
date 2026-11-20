"""A module root populated by ``uniserve serve``, reused read-only by a next.

The case of ``specs/design.md`` §7 (sharing, hosts without a toolchain) and
§14.2 stage 2.

A first ``uniserve serve`` starts the dense Qwen3 deployment on the case's GPU
with ``compile_config.read_only_roots`` empty and
``compile_config.writable_root`` set to ``shipped``, then shuts down cleanly
once serving: ``shipped`` holds every module the deployment's start loads, each
a committed directory named by its key, and the ``toolchain`` record. A second
``uniserve serve`` of the same options mounts ``shipped`` in
``compile_config.read_only_roots`` with a fresh writable root of its own; it
starts with ``compiled=0`` (finding every module in the read-only root), serves
a request, and leaves its own writable root empty with no compile job logs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from uniserve_testing import chat
from uniserve_testing.assets import CHECKPOINTS
from uniserve_testing.deployments import Deployments
from uniserve_testing.servers import Server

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

#: A bound on the first start, in seconds (scaled): a start that compiles every
#: kernel of the model, several minutes on one host's compile jobs.
COMPILE_S = 3600.0

#: The engine's compile-cache summary line for one device's start.
FOUND = re.compile(
    r"found the modules in the compile cache.*modules=(?P<modules>\d+)"
    r".*by_record=(?P<by_record>\d+)"
    r".*found_outside_record=(?P<found_outside_record>\d+)"
    r".*compiled=(?P<compiled>\d+)"
)

#: The ANSI escapes of a log's colored fields.
ESCAPES = re.compile(r"\x1b\[[0-9;]*m")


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


def found_summaries(server: Server) -> list[dict[str, str]]:
    """Every compile-cache summary line in `server`'s log, in log order."""
    assert server.log_path is not None
    text = ESCAPES.sub("", server.log_path.read_text(errors="replace"))
    return [match.groupdict() for match in FOUND.finditer(text)]


def test_a_start_reads_a_root_populated_ahead_and_compiles_nothing(
    deployments: Deployments,
) -> None:
    """A root populated by a first ``uniserve serve`` holds every module the
    deployment's start loads: a second ``uniserve serve`` that mounts it in
    ``read_only_roots`` starts with ``compiled=0`` and writes nothing to its
    own writable root.
    """  # noqa: D205
    shipped = deployments.directory / "shipped"
    populate = {"read_only_roots": [], "writable_root": str(shipped)}
    with deployments.serve(
        options(populate),
        name="qwen3-ahead",
        timeout_s=COMPILE_S,
    ) as first:
        pass
    assert first.process.returncode == 0

    built = modules(shipped)
    assert built, "the first serve compiled no module"
    assert (shipped / "toolchain").read_text().strip()

    local = deployments.directory / "local"
    reuse = {"read_only_roots": [str(shipped)], "writable_root": str(local)}
    with deployments.serve(
        options(reuse),
        name="qwen3-shipped",
    ) as server:
        reply = chat.complete(
            server.base_url,
            chat.body(NAME, "Name three prime numbers.", 16, temperature=0.0),
        )
        summaries = found_summaries(server)
    assert reply["usage"]["completion_tokens"] > 0, reply
    assert summaries, "the second start logged no compile-cache summary"
    for summary in summaries:
        loaded = int(summary["modules"])
        found_in_root = int(summary["found_outside_record"])
        assert loaded > 0, summary
        assert int(summary["compiled"]) == 0, summary
        assert int(summary["by_record"]) + found_in_root == loaded, summary

    print(
        f"{len(built)} modules populated ahead; the second start compiled none"
    )
    assert modules(local) == []
    assert list((local / ".logs").iterdir()) == []
    # The shipped root was read, never written: it holds the modules it held.
    assert modules(shipped) == built
