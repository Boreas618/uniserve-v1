"""A deployment leaves none of NCCL's shared memory on its host.

NCCL keeps parts of a communicator's host state in files of ``/dev/shm``
(``nccl-*``, about 33 MB each), some of them linked for as long as the
communicator lives, and removes them only when the communicator is destroyed
or aborted. A host whose ``/dev/shm`` fills with files nothing removes fails
every later communicator's init, so a deployment that is stopped, or that
moves to another epoch, must leave the set of NCCL files on the host as it
found it.

Qwen3-MoE serves as one worker group of two tensor ranks on the case's two
GPUs. Its engine forms the group's communicators, and once it serves it
starts its resident shadow sandbox, a process of its own whose ranks form
their own communicators (``docs/admin.md``, The shadow sandbox). Each case
reads the host's NCCL files before the deployment starts and, once it ended
(or once its previous epoch ended), finds no file it did not find then that
no living process maps: the files other processes of the host keep are
theirs, and a file a living process maps is still in use.

- A deployment stopped while its sandbox starts, its sandbox's communicators
  formed: the stop ends the sandbox with its engine.
- A deployment stopped once its sandbox is ready.
- An epoch change: the committed target ends the serving epoch's engine and
  its sandbox, and the target's own sandbox starts beside it.

Where the sandbox stands is read from the deployment's log (``started the
shadow sandbox``, ``the shadow sandbox is ready``), which is how an operator
learns it.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from evoserve_testing import admin, client, updates
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3"),
    pytest.mark.gpus(2),
]

SHM = Path("/dev/shm")
ESCAPES = re.compile(r"\x1b\[[0-9;]*m")
SANDBOX_STARTED = re.compile(r"started the shadow sandbox pid=(\d+)")
SANDBOX_READY = re.compile(r"the shadow sandbox is ready")
# How long the case waits for the sandbox to start, form its communicators
# or become ready, in seconds: it loads every rank over the serving weights
# and computes its probe suite.
SANDBOX_S = 600.0
# How often the case reads the host and the log while it waits, in seconds:
# a sandbox's start runs for seconds once its communicators formed.
POLL_S = 0.1


def nccl_files() -> set[Path]:
    """The files of NCCL's host shared memory that exist now."""
    return {path for path in SHM.iterdir() if path.name.startswith("nccl-")}


def linked_nccl_files_of(process: Path) -> set[Path]:
    """The NCCL files the process of `/proc` entry `process` maps that are
    still linked; none once it is gone.
    """  # noqa: D205
    try:
        maps = (process / "maps").read_text(errors="replace")
    except OSError:
        return set()
    mapped: set[Path] = set()
    for line in maps.splitlines():
        fields = line.split()
        # A mapping's path is its line's sixth field; an unlinked file's is
        # followed by "(deleted)".
        if len(fields) == 6 and fields[5].startswith("/dev/shm/nccl-"):
            mapped.add(Path(fields[5]))
    return mapped


def mapped_nccl_files() -> set[Path]:
    """The NCCL files any process of the host maps now."""
    mapped: set[Path] = set()
    for process in Path("/proc").iterdir():
        if process.name.isdigit():
            mapped |= linked_nccl_files_of(process)
    return mapped


def left_since(before: set[Path]) -> set[Path]:
    """The NCCL files of the host that `before` did not hold and that no
    living process maps: the ones a process that ended left behind.
    """  # noqa: D205
    return (nccl_files() - before) - mapped_nccl_files()


def log(server: Server) -> str:
    """The deployment's log, its colors removed."""
    assert server.log_path is not None
    return ESCAPES.sub("", Path(server.log_path).read_text(errors="replace"))


def wait_for(
    what: str, holds: Callable[[], bool], bound_s: float = SANDBOX_S
) -> None:
    """Wait until `holds` holds, within `bound_s` seconds."""
    deadline = time.monotonic() + bound_s
    while not holds():
        assert time.monotonic() < deadline, f"{what} within {bound_s} s"
        time.sleep(POLL_S)


def serve(deployments: Deployments, name: str):  # noqa: ANN201
    """Qwen3-MoE as one worker group of two tensor ranks, until the block
    ends.
    """  # noqa: D205
    group = {
        "id": "model",
        "ranks": ["cuda:0", "cuda:1"],
        "blocks": {"model": {"ranks": [0, 1], "tensor_parallel_size": 2}},
        "queue_depth": 2,
    }
    return deployments.serve(
        {
            "model": CHECKPOINTS["qwen3"].model,
            "served_model_name": "qwen3",
            # An epoch change commits once its target served this long.
            "update_config": {"trial": "1s"},
            **client.layout([group]),
        },
        name=name,
    )


def test_a_deployment_stopped_while_its_sandbox_starts_leaves_no_nccl_files(
    deployments: Deployments,
) -> None:
    before = nccl_files()
    with serve(deployments, "starting") as server:
        wait_for(
            "the sandbox started",
            lambda: SANDBOX_STARTED.search(log(server)) is not None,
        )
        started = SANDBOX_STARTED.search(log(server))
        assert started is not None
        sandbox = Path("/proc") / started.group(1)
        # The sandbox's communicators formed once it maps linked NCCL files
        # of its own: the stop comes then, before it computed its baseline.
        wait_for(
            "the sandbox's communicators formed",
            lambda: bool(linked_nccl_files_of(sandbox)),
        )
        assert SANDBOX_READY.search(log(server)) is None, (
            "the sandbox was ready before the stop: no starting one is stopped"
        )
    assert not SANDBOX_READY.search(log(server)), "the sandbox became ready"
    left = left_since(before)
    assert not left, f"the stopped deployment left {sorted(left)}"


def test_a_deployment_stopped_once_its_sandbox_is_ready_leaves_no_nccl_files(
    deployments: Deployments,
) -> None:
    before = nccl_files()
    with serve(deployments, "ready") as server:
        wait_for(
            "the sandbox became ready",
            lambda: SANDBOX_READY.search(log(server)) is not None,
        )
    left = left_since(before)
    assert not left, f"the stopped deployment left {sorted(left)}"


def test_an_epoch_change_leaves_none_of_the_previous_epochs_nccl_files(
    deployments: Deployments,
) -> None:
    before = nccl_files()
    with serve(deployments, "epochs") as server:
        wait_for(
            "the sandbox became ready",
            lambda: SANDBOX_READY.search(log(server)) is not None,
        )
        serving = nccl_files() - before

        admin.revision(admin.change(server, updates.epoch_change(1)))
        # The commit ends the previous epoch's engine, and its sandbox with
        # it; whatever of their files is left once they ended stays.
        wait_for(
            "the previous epoch ended",
            lambda: not (serving & mapped_nccl_files()),
        )
        left = (serving & nccl_files()) - mapped_nccl_files()
        assert not left, f"the previous epoch left {sorted(left)}"
    left = left_since(before)
    assert not left, f"the stopped deployment left {sorted(left)}"
