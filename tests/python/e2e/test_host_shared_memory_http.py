"""A deployment leaves none of NCCL's shared memory on its host.

NCCL keeps parts of a communicator's host state in files of ``/dev/shm``
(``nccl-*``, about 33 MB each), some of them linked for as long as the
communicator lives, and removes them only when the communicator is destroyed
or aborted. A host whose ``/dev/shm`` fills with files nothing removes fails
every later communicator's init, so a deployment that is stopped, or that
moves to another epoch, must leave the set of NCCL files on the host as it
found it.

Qwen3-MoE serves as one worker group of two tensor ranks on the case's two
GPUs. Its engine forms the group's communicators, and during an epoch update
its on-demand colocated sanitizer spawns a child process whose ranks form
their own communicators and tear them down cleanly on completion
(``docs/admin.md``, The sanitizer). Each case reads the host's NCCL files
before the deployment starts and, once it ended (or once its previous epoch
ended), finds no file it did not find then that no living process maps: the
files other processes of the host keep are theirs, and a file a living process
maps is still in use.

- A deployment stopped after serving leaves no unmapped NCCL files.
- An epoch change after a real warmup request runs the on-demand sanitizer on
  both epochs and commits, leaving none of the previous epoch's or sanitizer's
  NCCL files behind.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import pytest
from hlse_testing import admin, chat, client, updates
from hlse_testing.assets import CHECKPOINTS
from hlse_testing.deployments import Deployments

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3"),
    pytest.mark.gpus(2),
]

SHM = Path("/dev/shm")
# How long the case waits for an epoch to exit, in seconds.
SANITIZER_S = 600.0
# How often the case reads the host while it waits, in seconds.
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


def wait_for(
    what: str, holds: Callable[[], bool], bound_s: float = SANITIZER_S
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


def test_a_stopped_deployment_leaves_no_nccl_files(
    deployments: Deployments,
) -> None:
    before = nccl_files()
    with serve(deployments, "stopped") as server:
        chat.complete(server.base_url, chat.body("qwen3", "Hello", 8))
    left = left_since(before)
    assert not left, f"the stopped deployment left {sorted(left)}"


def test_an_epoch_change_leaves_none_of_the_previous_epochs_nccl_files(
    deployments: Deployments,
) -> None:
    before = nccl_files()
    with serve(deployments, "epochs") as server:
        # Populate ReplayBuffer with a real request so the on-demand sanitizer
        # launches, forms its own NCCL communicators, judges the epoch change,
        # and tears down cleanly.
        chat.complete(server.base_url, chat.body("qwen3", "Hello", 8))
        serving = nccl_files() - before

        admin.revision(admin.change(server, updates.epoch_change(1)))
        # The commit ends the previous epoch's engine; whatever of their files
        # is left once they ended stays.
        wait_for(
            "the previous epoch ended",
            lambda: not (serving & mapped_nccl_files()),
        )
        left = (serving & nccl_files()) - mapped_nccl_files()
        assert not left, f"the previous epoch left {sorted(left)}"
    left = left_since(before)
    assert not left, f"the stopped deployment left {sorted(left)}"
