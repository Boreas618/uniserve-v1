r"""The release's live configuration matrix, switched in place.

One serving deployment per model moves from configuration to configuration
in place.

A release shows that every supported configuration of each text model serves
correctly and at a reasonable speed without tearing the server down between
configurations: each model's deployment starts once (its weights load once)
and every further configuration is the deployment's next package, applied by
running ``evoserve serve <package>`` again (``docs/admin.md``, Packages), which
the daemon takes as an epoch, generation or program update beside the serving
engines. A plan (:data:`PLANS`) names a model and its cells in order; a cell is
one configuration: a layout (``worker_groups`` and the options that go with
it), the deployment's module (its schedule and kernel packages), and how the
cell is reached (applied, or applied and interrupted on trial, a rollback).

For each cell the driver records, as one line of ``cells.jsonl`` in the run's
directory:

- the configuration, the update's effect and result as the revision's record
  states them, the command's wall time and the switch time the update's
  ``log`` events state (``switch_ms``);
- the requests a background loop asked while the command ran, and how many
  failed (the deployment serves throughout an in-place change);
- correctness: the greedy tokens of fixed prompts, each position's five most
  likely tokens beside them, held by vLLM's near-tie rule
  (:func:`evoserve_testing.chat.assert_logprobs_close`) to the previous cell's
  on the same server and to the plan's first cell's;
- performance: one short fixed workload, a closed loop of 16 streams of 1024
  prompt tokens (the E2 cost protocol's fixed rows,
  ``artifacts/ownership/e2/prompts/fixed-1024-1024.jsonl``) and 1024 greedy
  output tokens with ``ignore_eos``, in three repetitions over distinct rows:
  output throughput per repetition, and TTFT, TPOT and ITL percentiles over
  all of them;
- the first error, when the cell failed.

A plan may span two hosts: the leader runs on this host and a follower daemon
on the peer (``--peer``, an ssh destination that mounts the repository and
the Hugging Face cache at the same paths), which joins the leader and runs
the ranks the layouts place there. The deployment names both hosts by the
addresses of the ssh connection between them, never by their host names,
which can be equal (:class:`evoserve_testing.remote.RemoteHost`). A cell that
waits on a defect being fixed elsewhere is recorded ``pending`` with that
defect and not run.

The driver holds the GPU lock files of the devices it uses for its whole life
(``specs/gpu-locks``; the peer's through an ssh process on the peer) and
refuses to start below the host memory and root-disk floors. Each host's lock
files are named by the host's ssh alias, never by its host name, which hosts
of different clusters may share: this host's by ``--lock-host`` (or the
``LOCKHOST`` environment variable), the peer's by ``--peer``.

Usage, from the repository root::

    PYTHONPATH=tests/support/src python3 tools/release/live_matrix.py run \\
        --plan qwen3-moe-host --evoserve target/release/evoserve \\
        --out artifacts/release/live-matrix/qwen3-moe-host --devices 0,1,2,3 \\
        --lock-host rank-0
    PYTHONPATH=tests/support/src python3 tools/release/live_matrix.py report \\
        artifacts/release/live-matrix

``report`` writes ``summary.md`` from every run directory's ``cells.jsonl``.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import httpx
from evoserve_testing import admin, chat, packages
from evoserve_testing.packages import merged
from evoserve_testing.remote import RemoteHost
from evoserve_testing.servers import Server, environment, launch

REPOSITORY = Path(__file__).resolve().parents[2]

#: The GPU lock files of every host (``flock -n`` for a case's whole life).
LOCKS = Path("/workspace/uniserve-v1/specs/gpu-locks")

#: The host memory every launch leaves available beside its own peak, and the
#: root disk every host keeps available, in GB: the kubelet evicts the pod
#: below about 160 GB of root disk.
MEMORY_FLOOR_GB = 300
DISK_FLOOR_GB = 300

#: How often a run that waits for its GPU locks tries them again, in seconds.
LOCK_RETRY_S = 10.0

#: The host locks of the shared GPU hosts: every engine case holds its host's
#: for its whole run, shared for an ordinary deployment and exclusively for a
#: large load, which first states its want (``host-<host>.want``) so that no
#: new shared holder overtakes it.
HOST_LOCKS = Path(
    "/workspace/uniserve-v1/artifacts/ownership/engine-integration/e2e"
)

#: The checkpoints whose load counts as large (above about 100 GB of host
#: memory at its start): their deployments take the host lock exclusively.
LARGE_LOADS = ("Flash-Next", "DeepSeek-V4")

#: A deployment's peak host memory while it loads and switches, in GB: the
#: checkpoint read through the page cache, the engines' processes, the host
#: KV tier (:data:`HOST_GIB`) and kernel compilation.
PEAK_GB = 160

#: The host KV tier each host holds, in GiB.
HOST_GIB = 32

#: The name every deployment serves its model under.
SERVED = "live"

#: The fixed rows of the E2 cost protocol, 1024 prompt tokens each, in the
#: artifacts directory (``--artifacts``: it is git-ignored, so a worktree may
#: hold none of its own).
WORKLOAD_ROWS = "ownership/e2/prompts/fixed-1024-1024.jsonl"

#: The correctness prompts, their greedy length and the ranked tokens kept at
#: each position.
PROMPTS = (
    "Name the planets of the solar system in order from the sun.",
    "Explain in two sentences why the sky is blue.",
    chat.long_prompt(12),
    chat.long_prompt(25),
)
PROBE_TOKENS = 48
TOP = 5

#: The workload: streams, requests per repetition, repetitions, output tokens.
CONCURRENCY = 16
REQUESTS = 16
REPETITIONS = 3
OUTPUT_TOKENS = 1024
WARMUP = 2

#: How long a deployment's start may take, in seconds: its checkpoint's load,
#: its kernels' compilation and its graphs' capture, and the peer's join.
START_S = 3600.0

#: The workload variants a cell runs (`Cell.load`): the fixed one every
#: comparison uses, and one sized to a deployment that holds two requests at
#: once (Qwen3.8 Flash Next on one GPU, whose weights leave its KV cache 351
#: pages), so that each update lands while requests run: (streams, requests a
#: repetition, repetitions, output tokens).
LOADS = {
    "fixed": (CONCURRENCY, REQUESTS, REPETITIONS, OUTPUT_TOKENS),
    "tp1-capacity-load": (2, 2, 3, 256),
}

#: How long one update command may run before it is interrupted, in seconds.
UPDATE_S = 3600.0

#: How long a rollback cell waits on trial before it interrupts the command,
#: in seconds: the trial lasts ``update_config.trial`` (30 s by default).
ROLLBACK_AFTER_S = 5.0


# ---------------------------------------------------------------------------
# Plans: models, layouts and cells.


@dataclasses.dataclass(frozen=True)
class Hosts:
    """The hosts a plan runs on: the leader (this host) and the peer, if any,
    each by the name its lock files know it by (the peer's is its ssh
    destination), and with a peer the deployment's ``hosts``: each host's
    entry, the address the other host reaches it at.
    """  # noqa: D205

    leader: str
    peer: str | None
    entries: tuple[str, str] | None = None

    @property
    def peer_entry(self) -> str:
        """The peer's entry in the deployment's ``hosts``, which its ranks
        name.
        """  # noqa: D205
        assert self.entries is not None, "the plan runs on one host"
        return self.entries[1]


def group(name: str, ranks: list[str], block: Mapping[str, Any]) -> dict:
    """One ``[[worker_groups]]`` table of two batches in flight per rank."""
    return {
        "id": name,
        "ranks": ranks,
        "queue_depth": 2,
        "blocks": {"model": dict(block)},
    }


def devices(host: str | None, first: int, count: int) -> str:
    """The rank entry of `count` consecutive GPUs from `first` of the node
    `host` names (an entry of the deployment's ``hosts``), or of the leader
    when `None`: a rank entry that names no host runs on the leader's.
    """  # noqa: D205
    last = first + count - 1
    span = f"cuda:{first}" if count == 1 else f"cuda:{first}-{last}"
    return span if host is None else f"{host}/{span}"


def tensor(size: int) -> Callable[[Hosts], dict]:
    """One tensor-parallel group of `size` ranks: on the leader's GPUs up to
    four, over both hosts' four GPUs each at eight.
    """  # noqa: D205

    def layout(hosts: Hosts) -> dict:
        if size <= 4:
            ranks = [devices(None, 0, size)]
        else:
            assert hosts.peer is not None, (
                "a group of eight ranks spans two hosts"
            )
            ranks = [
                devices(None, 0, 4),
                devices(hosts.peer_entry, 0, size - 4),
            ]
        return {
            "worker_groups": [
                group("model", ranks, {"tensor_parallel_size": size})
            ]
        }

    return layout


def experts(size: int) -> Callable[[Hosts], dict]:
    """An expert union of `size` one-rank schedulers that share their routed
    experts (``data_parallel_size`` with ``moe_config.expert_parallel``), on the
    leader's GPUs up to four and over both hosts at eight.
    """  # noqa: D205

    def layout(hosts: Hosts) -> dict:
        placed = [devices(None, index, 1) for index in range(min(size, 4))]
        if size > 4:
            assert hosts.peer is not None, (
                "a union of eight ranks spans two hosts"
            )
            placed += [
                devices(hosts.peer_entry, index, 1) for index in range(size - 4)
            ]
        groups = [
            group(f"model-{index}", [rank], {})
            for index, rank in enumerate(placed)
        ]
        return {
            "worker_groups": groups,
            "data_parallel_size": size,
            "moe_config": {"expert_parallel": True},
        }

    return layout


def ulysses(degree: int) -> Callable[[Hosts], dict]:
    """One group of `degree` leader GPUs whose model block is a Ulysses
    sequence split of that degree (``sequence_parallel``).
    """  # noqa: D205

    def layout(hosts: Hosts) -> dict:
        block = {
            "ranks": list(range(degree)),
            "sequence_parallel": {"kind": "ulysses", "ulysses_degree": degree},
        }
        return {
            "worker_groups": [group("model", [devices(None, 0, degree)], block)]
        }

    return layout


def replicas(size: int) -> Callable[[Hosts], dict]:
    """Two independent replicas of `size` tensor-parallel ranks each: on the
    leader's GPUs when both fit there, else one per host.
    """  # noqa: D205

    def layout(hosts: Hosts) -> dict:
        if 2 * size <= 4:
            ranks = [
                devices(None, 0, size),
                devices(None, size, size),
            ]
        else:
            assert hosts.peer is not None, (
                "replicas of four ranks take one host each"
            )
            ranks = [
                devices(None, 0, size),
                devices(hosts.peer_entry, 0, size),
            ]
        groups = [
            group(f"model-{index}", [rank], {"tensor_parallel_size": size})
            for index, rank in enumerate(ranks)
        ]
        return {"worker_groups": groups, "data_parallel_size": 2}

    return layout


#: The deployment's module: the interface crate and the packages its cells
#: register, the same dependencies in every cell, so that a cell's change of
#: the module is its ``main`` alone.
MODULE_PACKAGES = ("arrival", "priority", "disaggregation", "chunked-rms-norm")

#: The ``main`` of each module a cell serves: the built-in schedule, another
#: schedule package (a program update), the kernel package ``chunked-rms-norm``
#: covering every ``add_rms_norm`` call (a kernel generation), and the
#: ``disaggregation`` schedule (prompts on replica 0, tokens on replica 1).
MAINS = {
    "arrival": "fn main() {\n    arrival::register();\n}\n",
    "priority": "fn main() {\n    priority::register();\n}\n",
    "kernel": (
        "fn main() {\n"
        "    arrival::register();\n"
        "    chunked_rms_norm::register(1024);\n"
        "}\n"
    ),
    "disaggregation": "fn main() {\n    disaggregation::register();\n}\n",
}


@dataclasses.dataclass(frozen=True)
class Cell:
    """One configuration of a plan.

    `layout` places the ranks, `main` names the module (:data:`MAINS`), and
    `options` are further options of the cell (speculation). `rollback`
    applies the cell and interrupts the command once its update is on trial:
    the deployment returns to the previous cell, which the probes then read.
    `pending` names the defect a cell waits on; such a cell is recorded and
    not run.
    """

    name: str
    layout: Callable[[Hosts], dict]
    main: str = "arrival"
    options: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    rollback: bool = False
    pending: str | None = None
    load: str = "fixed"

    def config(self, hosts: Hosts) -> dict:
        """The cell's options over a plan's base options."""
        return merged(self.layout(hosts), self.options)


@dataclasses.dataclass(frozen=True)
class Plan:
    """A model's deployment and its cells, the first being the start."""

    model: str
    cells: tuple[Cell, ...]
    two_hosts: bool = False
    options: Mapping[str, Any] = dataclasses.field(default_factory=dict)


#: The checkpoints, pinned as the end-to-end cases pin them
#: (``tests/support/src/evoserve_testing/assets.py``).
QWEN3_DENSE = "Qwen/Qwen3-32B@9216db5781bf21249d130ec9da846c4624c16137"
QWEN3_MOE = "Qwen/Qwen3-30B-A3B@ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
QWEN36 = "Qwen/Qwen3.6-35B-A3B@345d467b117d1fd5eda9b879a5988de9ae5f47a7"
FLASH_NEXT = (
    "RadixArk/Qwen3.8-Flash-Next-NVFP4@7b719225242aacd3dbd3f9407468c2ee9a9d2594"
)

#: The GPU share of a Qwen3.6 and of a Qwen3.8 Flash Next deployment (see
#: their plans).
QWEN36_SHARE = {"mem_fraction_static": 0.85}
FLASH_SHARE = QWEN36_SHARE

#: Qwen3.6's multi-token-prediction drafter proposing three drafts.
MTP = {"speculative_config": {"num_draft_tokens": 3}}
NO_MTP = {"speculative_config": {"num_draft_tokens": 0}}


def host_cells(
    *,
    speculation: Mapping[str, Any] | None = None,
    experts_split: bool = True,
    sequence_split: bool = True,
) -> tuple[Cell, ...]:
    """A model's cells on one host's four GPUs, the deployment starting on
    one GPU: a schedule package swapped in (a program), the kernel package
    registered (a kernel generation) and removed again, a move to two ranks
    interrupted on trial (a rollback), then two and four tensor-parallel
    ranks, an expert union of four, a Ulysses split of four, two replicas of
    two ranks and prefill/decode disaggregation over them.

    `speculation` is stated in every cell but the start and the expert union,
    whose experts split across ranks take no drafter; a model without routed
    experts takes no expert union, and one whose layers keep a recurrent state
    no Ulysses split.
    """  # noqa: D205
    drafts = dict(speculation or {})
    cells = [Cell("tp1", tensor(1))]
    suffix = "-mtp" if drafts else ""
    if drafts:
        cells.append(Cell("tp1-mtp", tensor(1), options=drafts))
    cells += [
        Cell("schedule-swap", tensor(1), main="priority", options=drafts),
        Cell("kernel-update", tensor(1), main="kernel", options=drafts),
        Cell("kernel-revert", tensor(1), options=drafts),
        Cell("rollback-tp2", tensor(2), options=drafts, rollback=True),
        Cell(f"tp2{suffix}", tensor(2), options=drafts),
        Cell(f"tp4{suffix}", tensor(4), options=drafts),
        Cell(
            f"kernel-update-tp4{suffix}",
            tensor(4),
            main="kernel",
            options=drafts,
        ),
    ]
    if experts_split:
        cells.append(Cell("ep4", experts(4), options=NO_MTP if drafts else {}))
    if sequence_split:
        cells.append(Cell("ulysses4", ulysses(4)))
    cells += [
        Cell(f"replicas-2xtp2{suffix}", replicas(2), options=drafts),
        Cell(
            f"prefill-decode-2xtp2{suffix}",
            replicas(2),
            main="disaggregation",
            options=drafts,
        ),
    ]
    return tuple(cells)


def two_host_cells(
    *,
    speculation: Mapping[str, Any] | None = None,
    experts_split: bool = True,
) -> tuple[Cell, ...]:
    """A model's cells over both hosts, the deployment starting on the
    leader's four GPUs: eight tensor-parallel ranks, an expert union of
    eight, two replicas of four ranks (one per host) and prefill/decode
    disaggregation over them (prompts on the leader, tokens on the peer).
    """  # noqa: D205
    drafts = dict(speculation or {})
    suffix = "-mtp" if drafts else ""
    cells = [
        Cell(f"tp4{suffix}", tensor(4), options=drafts),
        Cell(f"tp8{suffix}", tensor(8), options=drafts),
    ]
    if experts_split:
        cells.append(Cell("ep8", experts(8), options=NO_MTP if drafts else {}))
    cells += [
        Cell(f"replicas-2xtp4{suffix}", replicas(4), options=drafts),
        Cell(
            f"prefill-decode-2xtp4{suffix}",
            replicas(4),
            main="disaggregation",
            options=drafts,
        ),
        Cell(
            f"kernel-update-tp8{suffix}",
            tensor(8),
            main="kernel",
            options=drafts,
        ),
    ]
    return tuple(cells)


#: Each model's plans: its cells on one host, and over both hosts. Qwen3.6
#: speculates with its MTP drafter wherever its experts are not split across
#: ranks, and its recurrent layers, like Qwen3.8 Flash Next's, take no Ulysses
#: split; Qwen3-32B is dense.
PLANS: dict[str, Plan] = {
    "qwen3-moe-host": Plan(QWEN3_MOE, host_cells()),
    "qwen3-moe-two-hosts": Plan(QWEN3_MOE, two_host_cells(), two_hosts=True),
    "qwen3-dense-host": Plan(QWEN3_DENSE, host_cells(experts_split=False)),
    "qwen3-dense-two-hosts": Plan(
        QWEN3_DENSE, two_host_cells(experts_split=False), two_hosts=True
    ),
    # Qwen3.6 speculates from its start: turning speculation on in place is
    # refused while the runners prepare, and an epoch that adds the drafter's
    # pages states the host KV region with another layout. Its weights take
    # 70 GB, so a move to more ranks shares each GPU's quota between both
    # epochs' weights: the deployment holds 0.85 of every GPU, as the E2
    # cost protocol's does.
    "qwen36-host": Plan(
        QWEN36,
        (
            Cell("tp1-mtp", tensor(1), options=MTP),
            Cell("schedule-swap", tensor(1), main="priority", options=MTP),
            Cell("kernel-update", tensor(1), main="kernel", options=MTP),
            Cell("kernel-revert", tensor(1), options=MTP),
            Cell("rollback-tp2", tensor(2), options=MTP, rollback=True),
            Cell("tp2-mtp", tensor(2), options=MTP),
            Cell("tp4-mtp", tensor(4), options=MTP),
            Cell(
                "kernel-update-tp4-mtp",
                tensor(4),
                main="kernel",
                options=MTP,
            ),
            Cell("replicas-2xtp2-mtp", replicas(2), options=MTP),
            Cell(
                "prefill-decode-2xtp2-mtp",
                replicas(2),
                main="disaggregation",
                options=MTP,
            ),
            Cell("ep4", experts(4), options=NO_MTP),
        ),
        options=QWEN36_SHARE,
    ),
    "qwen36-two-hosts": Plan(
        QWEN36,
        two_host_cells(speculation=MTP),
        two_hosts=True,
        options=QWEN36_SHARE,
    ),
    # Qwen3.8 Flash Next's NVFP4 checkpoint takes about 120 GB on one GPU,
    # which 0.7 of a GB200 does not hold beside the rank's scratch pool, and
    # no GPU holds a second epoch's share beside it: its one-GPU cells run on
    # a deployment of their own, its moves start from two ranks, and every
    # deployment holds 0.85 of each GPU. A model limit bounds its tensor
    # splits: the NVFP4 routed experts' products need each rank's gate and up
    # widths (2 x moe_intermediate_size 640 / ranks) to be multiples of 128,
    # so two ranks serve it and four or eight are refused when the target
    # loads (`NVFP4 routed experts require 2 * intermediate (320) ... to be
    # multiples of 128 on each rank`); expert unions hold whole experts. The
    # model card documents SGLang at `--tp 2` only.
    # Its one GPU holds two requests at once (351 KV pages beside the
    # weights): the fixed workload takes about 40 minutes a cell there, so
    # the updates are measured under the capacity load, which keeps requests
    # in flight across each of them.
    "flash-next-tp1-host": Plan(
        FLASH_NEXT,
        (
            Cell("tp1", tensor(1), load="tp1-capacity-load"),
            Cell(
                "schedule-swap",
                tensor(1),
                main="priority",
                load="tp1-capacity-load",
            ),
            Cell(
                "kernel-update",
                tensor(1),
                main="kernel",
                load="tp1-capacity-load",
            ),
            Cell("kernel-revert", tensor(1), load="tp1-capacity-load"),
        ),
        options=FLASH_SHARE,
    ),
    # Two replicas and their disaggregation are left to the Qwen plans,
    # which cover both layouts, so this plan's hold of four GPUs stays short.
    "flash-next-host": Plan(
        FLASH_NEXT,
        (
            Cell("tp2", tensor(2)),
            Cell("ep4", experts(4)),
        ),
        options=FLASH_SHARE,
    ),
    "flash-next-two-hosts": Plan(
        FLASH_NEXT,
        (
            Cell("ep4", experts(4)),
            Cell("ep8", experts(8)),
        ),
        two_hosts=True,
        options=FLASH_SHARE,
    ),
}


def base_options(plan: Plan, hosts: Hosts, settings: Settings) -> dict:
    """The options every cell of `plan` states beneath its own."""
    options: dict[str, Any] = {
        "model": plan.model,
        "served_model_name": SERVED,
        "max_model_len": 8192,
        "kv_cache_config": {"host_gib": HOST_GIB},
        "compile_config": settings.compile_config,
    }
    options["storage_config"] = {
        "transfer_calibration": str(settings.calibration)
    }
    if hosts.entries is not None:
        options["hosts"] = list(hosts.entries)
        options["admin_config"] = {"join": settings.join_port}
    return merged(options, plan.options)


# ---------------------------------------------------------------------------
# Hosts: locks, floors and the peer's daemon.


@dataclasses.dataclass
class Settings:
    """What every deployment of a run shares on its hosts."""

    evoserve: Path
    compile_config: dict
    calibration: Path | None
    join_port: int
    state: Path
    cache: Path


def gpu_processes(host: str, peer: str | None, gpus: list[int]) -> list[str]:
    """The compute processes on this host's (or `peer`'s) GPUs `gpus`, as
    ``<host> gpu <index>: pid <pid> <command>``, this host named `host`.
    """  # noqa: D205
    script = (
        "nvidia-smi --query-gpu=index,uuid --format=csv,noheader; echo --; "
        "nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader"
    )
    argv = ["bash", "-c", script]
    if peer is not None:
        argv = ["ssh", "-o", "BatchMode=yes", peer, script]
    listed = subprocess.run(
        argv, capture_output=True, text=True, check=True
    ).stdout
    devices, _, apps = listed.partition("--")
    index_of = {
        uuid.strip(): int(index)
        for index, uuid in (
            line.split(",") for line in devices.split("\n") if "," in line
        )
    }
    found = []
    for line in apps.split("\n"):
        if "," not in line:
            continue
        uuid, pid = (part.strip() for part in line.split(","))
        if index_of.get(uuid) in gpus:
            command = subprocess.run(
                (["ssh", "-o", "BatchMode=yes", peer] if peer else [])
                + ["ps", "-o", "args=", "-p", pid],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            found.append(
                f"{peer or host} gpu {index_of[uuid]}: pid {pid} "
                f"{command[:120]}"
            )
    return found


def start_failure(log: Path) -> str | None:
    """The reason the deployment's log states it did not come up (the
    daemon's ``did not come up`` line, else its first error), without the
    terminal colours.
    """  # noqa: D205
    if not log.exists():
        return None
    lines = [
        COLOURS.sub("", line)
        for line in log.read_text(errors="replace").splitlines()
    ]
    for needle in ("did not come up", " ERROR "):
        for line in lines:
            if needle in line:
                return line[:3000]
    return None


def available_gb(peer: str | None = None) -> tuple[int, int]:
    """MemAvailable and the root disk's available space of this host or
    `peer`, in GB.
    """  # noqa: D205
    script = (
        "awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; "
        "df -BG --output=avail / | tail -1 | tr -dc 0-9"
    )
    argv = ["bash", "-c", script]
    if peer is not None:
        argv = ["ssh", "-o", "BatchMode=yes", peer, script]
    memory, disk = subprocess.run(
        argv, capture_output=True, text=True, check=True
    ).stdout.split()
    return int(memory), int(disk)


def check_floors(hosts: Hosts) -> None:
    """Refuse a start that would take a host below its memory or disk floor."""
    for host in (None, hosts.peer) if hosts.peer else (None,):
        memory, disk = available_gb(host)
        name = host or hosts.leader
        if memory - PEAK_GB < MEMORY_FLOOR_GB or disk < DISK_FLOOR_GB:
            raise SystemExit(
                f"{name}: {memory} GB of memory and {disk} GB of root disk "
                f"available, below the floors ({MEMORY_FLOOR_GB} GB + "
                f"{PEAK_GB} GB, {DISK_FLOOR_GB} GB)"
            )


def take_locks(host: str, gpus: list[int]) -> list[int] | int:
    """Take this host's GPU lock files of `gpus` together: their descriptors,
    or the first GPU whose lock another case holds (every lock taken before
    it let go again).
    """  # noqa: D205
    held = []
    for gpu in gpus:
        descriptor = os.open(LOCKS / f"{host}-{gpu}.lock", os.O_RDWR)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(descriptor)
            for taken in held:
                os.close(taken)
            return gpu
        held.append(descriptor)
    return held


def take_peer_locks(
    peer: str, gpus: list[int], tag: str
) -> subprocess.Popen[str] | str:
    """Take the peer's GPU lock files of `gpus` through a process there that
    sleeps under them: the process, or why it holds none.
    """  # noqa: D205
    script = "".join(
        f"exec {9 - index}>{LOCKS}/{peer}-{gpu}.lock; "
        f"flock -n {9 - index} || {{ echo BUSY {gpu}; exit 3; }}; "
        for index, gpu in enumerate(gpus)
    )
    script += f"echo HELD; exec -a {tag} sleep 604800"
    holder = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", peer, script],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    line = holder.stdout.readline().strip()
    if line != "HELD":
        holder.wait()
        return line or "no answer"
    return holder


@contextmanager
def held_host_lock(host: str, exclusive: bool, wait: bool) -> Iterator[None]:
    """Hold `host`'s host lock until the block ends: exclusively when
    `exclusive` (a large load), after stating the want that keeps new shared
    holders out, and shared otherwise, once no want is stated, since flock
    admits a new shared holder ahead of a waiting exclusive one. Without
    `wait`, a lock that cannot be taken at once ends the run.
    """  # noqa: D205
    lock = HOST_LOCKS / f"host-{host}.lock"
    want = HOST_LOCKS / f"host-{host}.want"
    descriptor = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if exclusive:
            want.touch()
            try:
                if wait:
                    fcntl.flock(descriptor, fcntl.LOCK_EX)
                else:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(
                    f"{lock} is held: a large load takes it exclusively"
                ) from None
            finally:
                want.unlink(missing_ok=True)
        else:
            while True:
                if not want.exists():
                    try:
                        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        pass
                if not wait:
                    raise SystemExit(
                        f"{lock} is held exclusively or wanted by a large load"
                    )
                time.sleep(LOCK_RETRY_S)
        yield
    finally:
        os.close(descriptor)


@contextmanager
def held_locks(
    host: str,
    gpus: list[int],
    peer: tuple[str, list[int], str] | None,
    wait: bool,
) -> Iterator[None]:
    """Hold this host's GPU lock files of `gpus`, and with `peer` (the peer,
    its GPUs and the tag of the process that holds their locks there) the
    peer's, all together, until the block ends.

    Without `wait`, a lock another case holds ends the run. With it, every
    lock is tried together each :data:`LOCK_RETRY_S` seconds until all are
    free at once: a lock taken while another is busy is let go again, so a
    waiting run never holds part of the GPUs another case could take whole.
    """  # noqa: D205
    while True:
        taken = take_locks(host, gpus)
        if isinstance(taken, int):
            busy = f"{host}-{taken}"
        elif peer is None:
            holder = None
            break
        else:
            holder = take_peer_locks(*peer)
            if not isinstance(holder, str):
                break
            busy = f"{peer[0]} ({holder})"
            for descriptor in taken:
                os.close(descriptor)
        if not wait:
            raise SystemExit(
                f"the GPU locks of {busy} are held by another case"
            )
        time.sleep(LOCK_RETRY_S)
    try:
        yield
    finally:
        if holder is not None:
            subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    peer[0],
                    f"pkill -f '^{peer[2]}'",
                ],
                check=False,
            )
            holder.wait()
        for descriptor in taken:
            os.close(descriptor)


def calibrate(
    evoserve: Path, output: Path, visible: str, peer: str | None, reads: bool
) -> None:
    """Measure the transfer calibration of this host's (or `peer`'s) GPUs
    `visible` at `output` (``storage-server calibrate``, with NIXL's READs
    when `reads`), unless it is already there.
    """  # noqa: D205
    script = (
        f"test -s {output} || (mkdir -p {output.parent} && "
        f"CUDA_VISIBLE_DEVICES={visible} {evoserve} storage-server calibrate "
        f"--output {output}{' --reads' if reads else ''})"
    )
    argv = ["bash", "-c", script]
    if peer is not None:
        argv = ["ssh", "-o", "BatchMode=yes", peer, script]
    subprocess.run(argv, check=True, timeout=900)


def run_environment(
    settings: Settings, runtime: Path, visible: str
) -> dict[str, str]:
    """The environment of a daemon of the run on this host."""
    return environment(
        XDG_RUNTIME_DIR=str(runtime),
        XDG_STATE_HOME=str(settings.state),
        XDG_CACHE_HOME=str(settings.cache),
        CUDA_VISIBLE_DEVICES=visible,
        MAX_JOBS="8",
        CARGO_BUILD_JOBS="16",
        LANG="C.UTF-8",
    )


@contextmanager
def follower(
    settings: Settings, leader: Server, peer: str, visible: str, log: Path
) -> Iterator[None]:
    """The peer's daemon of the leader's deployment until the block ends: a
    copy of the leader's package in a runtime directory there, served with
    the run's state and cache directories, joined to the leader.
    """  # noqa: D205
    assert leader.package is not None
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", peer]
    runtime = subprocess.run(
        [*ssh, "mktemp -d /tmp/evoserve-live-XXXXXX"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    package = f"{runtime}/{leader.package.name}"
    subprocess.run([*ssh, f"mkdir -p {package}/src"], check=True)
    for relative in ("Cargo.toml", "src/main.rs", "Cargo.lock"):
        source = leader.package / relative
        if source.exists():
            subprocess.run(
                [*ssh, f"cat > {package}/{relative}"],
                input=source.read_bytes(),
                check=True,
            )
    declared = {
        "XDG_RUNTIME_DIR": runtime,
        "XDG_STATE_HOME": f"{settings.state}-{peer}",
        "XDG_CACHE_HOME": str(settings.cache),
        "CUDA_VISIBLE_DEVICES": visible,
        "MAX_JOBS": "8",
        "CARGO_BUILD_JOBS": "16",
        "LANG": "C.UTF-8",
        "PATH": os.environ["PATH"],
        # The run's shared-library search path, when it states one, reaches
        # the peer's daemon as it reaches the leader's (`environment`): its
        # directories lie on the shared file system.
        **{
            name: value
            for name, value in os.environ.items()
            if name == "LD_LIBRARY_PATH" or name.startswith("HF_")
        },
    }
    command = shlex.join(
        [
            "env",
            *(f"{key}={value}" for key, value in declared.items()),
            str(settings.evoserve),
            "serve",
            package,
        ]
    )
    with log.open("wb") as output:
        member = subprocess.Popen(
            [*ssh, command], stdout=output, stderr=subprocess.STDOUT
        )
    try:
        yield
    finally:
        leader.stop()
        try:
            member.wait(timeout=300)
        except subprocess.TimeoutExpired:
            subprocess.run(
                [*ssh, f"pkill -TERM -f 'serve {package}'"], check=False
            )
            member.wait()
        subprocess.run([*ssh, f"rm -rf {runtime}"], check=False)


# ---------------------------------------------------------------------------
# Probes: correctness, serving during a change, and the workload.


def probe(base_url: str) -> list[list[tuple[str, list[str]]]]:
    """Each correctness prompt's greedy tokens with the tokens ranked beside
    them at each position.
    """  # noqa: D205
    ranked = []
    for prompt in PROMPTS:
        response = chat.complete(
            base_url,
            chat.body(
                SERVED,
                prompt,
                PROBE_TOKENS,
                **chat.GREEDY,
                **chat.NO_THINKING,
                logprobs=True,
                top_logprobs=TOP,
            ),
        )
        ranked.append(
            [
                (token, sorted(top))
                for token, top in chat.ranked_tokens(response)
            ]
        )
    return ranked


def compare(expected: list, actual: list) -> str | None:
    """``None`` when every prompt's tokens hold to the near-tie rule, else
    the first difference.
    """  # noqa: D205
    for index, (first, second) in enumerate(zip(expected, actual, strict=True)):
        try:
            chat.assert_logprobs_close(
                [(token, set(top)) for token, top in first],
                [(token, set(top)) for token, top in second],
                f"prompt {index}",
            )
        except AssertionError as error:
            return str(error)
    return None


#: The background loop: its streams, each request's output tokens, and how
#: long it runs before the change is applied (its steady state).
BACKGROUND_STREAMS = 4
BACKGROUND_TOKENS = 128
STEADY_S = 10.0

#: The window around a switch whose new requests' TTFT is read, in seconds.
SWITCH_WINDOW_S = 5.0


class Background:
    """Streamed greedy requests on :data:`BACKGROUND_STREAMS` threads, one
    after another on each, until stopped: whether the deployment answers
    throughout a change, and how long its clients stall at the switch.

    Each request records its start and the wall-clock arrival of every
    content chunk, so the gaps a client sees can be set beside the switch
    instants the update's ``log`` events state (the daemon's clock, the same
    host's).
    """  # noqa: D205

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.failed = 0
        self.first_error: str | None = None
        self.requests: list[dict] = []
        self.started = time.time()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._run, args=(index,), daemon=True)
            for index in range(BACKGROUND_STREAMS)
        ]
        for thread in self._threads:
            thread.start()

    def _run(self, index: int) -> None:
        request = chat.stream_options(
            chat.body(
                SERVED,
                PROMPTS[index % len(PROMPTS)],
                BACKGROUND_TOKENS,
                ignore_eos=True,
                **chat.GREEDY,
                **chat.NO_THINKING,
            )
        )
        while not self._stop.is_set():
            began = time.time()
            arrivals: list[float] = []
            try:
                with httpx.stream(
                    "POST",
                    f"{self.base_url}/v1/chat/completions",
                    json=request,
                    timeout=600,
                ) as response:
                    if response.status_code != 200:
                        raise RuntimeError(
                            f"status {response.status_code}: "
                            f"{response.read()[:300]!r}"
                        )
                    for line in response.iter_lines():
                        if not line.startswith("data: ") or line.endswith(
                            "[DONE]"
                        ):
                            continue
                        chunk = json.loads(line.removeprefix("data: "))
                        for choice in chunk.get("choices", ()):
                            if (choice.get("delta") or {}).get("content"):
                                arrivals.append(time.time())
                with self._lock:
                    self.requests.append(
                        {
                            "start": began,
                            "end": time.time(),
                            "arrivals": arrivals,
                        }
                    )
            except (httpx.HTTPError, RuntimeError, ValueError) as error:
                with self._lock:
                    self.failed += 1
                    if self.first_error is None:
                        self.first_error = f"{type(error).__name__}: {error}"[
                            :500
                        ]
                time.sleep(1)

    def stop(self) -> dict:
        """End the loop once every request in flight ended; its counts."""
        self._stop.set()
        for thread in self._threads:
            thread.join()
        return {
            "ok": len(self.requests),
            "failed": self.failed,
            "first_error": self.first_error,
        }

    def stalls(
        self, applied_at: float, instants: list[tuple[float, float]]
    ) -> dict:
        """The client-side stalls: the steady state's inter-chunk gaps and
        TTFT (requests that ended before the change was applied at
        `applied_at`), and for each switch (a span of the daemon's clock from
        the update's switching phase to its next phase) the gap each request in
        flight across it saw at that instant, the p99 and largest gap of
        those requests, and the TTFT of the requests that began within
        :data:`SWITCH_WINDOW_S` of it. Times in milliseconds.
        """  # noqa: D205

        def gaps(request: dict) -> list[tuple[float, float]]:
            moments = [request["start"], *request["arrivals"]]
            return list(zip(moments, moments[1:]))

        def ms(value: float | None) -> float | None:
            return None if value is None else value * 1e3

        steady = [r for r in self.requests if r["end"] < applied_at]
        steady_gaps = [b - a for r in steady for a, b in gaps(r)[1:]]
        steady_ttft = [
            r["arrivals"][0] - r["start"] for r in steady if r["arrivals"]
        ]
        result: dict[str, Any] = {
            "steady": {
                "requests": len(steady),
                "itl_p99_ms": ms(percentile(steady_gaps, 0.99)),
                "itl_max_ms": ms(max(steady_gaps, default=None)),
                "ttft_p50_ms": ms(percentile(steady_ttft, 0.5)),
                "ttft_p99_ms": ms(percentile(steady_ttft, 0.99)),
            },
            "switches": [],
        }
        for began, ended in instants:
            across = [
                r
                for r in self.requests
                if r["start"] < ended and began < r["end"]
            ]
            # The gaps that overlap the switch: the stall a client saw there.
            at = [
                b - a
                for r in across
                for a, b in gaps(r)
                if a <= ended and began <= b
            ]
            spans = [b - a for r in across for a, b in gaps(r)[1:]]
            near = [
                r["arrivals"][0] - r["start"]
                for r in self.requests
                if r["arrivals"]
                and began - SWITCH_WINDOW_S
                <= r["start"]
                <= ended + SWITCH_WINDOW_S
            ]
            result["switches"].append(
                {
                    "switch": [began, ended],
                    "switch_s": ended - began,
                    "requests_across": len(across),
                    "stall_at_switch_max_ms": ms(max(at, default=None)),
                    "itl_p99_ms": ms(percentile(spans, 0.99)),
                    "itl_max_ms": ms(max(spans, default=None)),
                    "ttft_near_max_ms": ms(max(near, default=None)),
                    "ttft_near_p99_ms": ms(percentile(near, 0.99)),
                    "longest": longest(self.requests, began),
                }
            )
        return result


#: How many of the longest gaps around a switch a cell records.
LONGEST = 8


def longest(requests: list[dict], began: float) -> list[dict]:
    """The longest gaps of the requests within :data:`SWITCH_WINDOW_S` of a
    switch that began at `began`, each with its wall-clock span, whether it
    is a first token's wait (TTFT) or a gap between chunks, and whether its
    request began before the switch (on the side the switch moves from), so
    a stall can be set beside the engines' states and the deployment's log.
    """  # noqa: D205
    found = []
    for request in requests:
        moments = [request["start"], *request["arrivals"]]
        for index, (a, b) in enumerate(zip(moments, moments[1:])):
            if (
                began - SWITCH_WINDOW_S <= b
                and a <= began + 3 * SWITCH_WINDOW_S
            ):
                found.append(
                    {
                        "from": a,
                        "to": b,
                        "ms": (b - a) * 1e3,
                        "first_token": index == 0,
                        "request_began_before_switch": request["start"] < began,
                    }
                )
    found.sort(key=lambda gap: gap["ms"], reverse=True)
    return found[:LONGEST]


def percentile(values: list[float], fraction: float) -> float | None:
    """The `fraction` percentile of `values` by linear interpolation."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


async def stream_one(
    client: httpx.AsyncClient, base_url: str, prompt: str, tokens: int
) -> dict:
    """One streamed request of the workload: its arrival times and usage."""
    request = chat.stream_options(
        {
            "model": SERVED,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": tokens,
            "ignore_eos": True,
            **chat.GREEDY,
            **chat.NO_THINKING,
        }
    )
    start = time.perf_counter()
    arrivals: list[float] = []
    usage = None
    async with client.stream(
        "POST", f"{base_url}/v1/chat/completions", json=request
    ) as response:
        if response.status_code != 200:
            body = await response.aread()
            raise RuntimeError(f"status {response.status_code}: {body[:300]!r}")
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line.removeprefix("data: "))
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", ()):
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    arrivals.append(time.perf_counter() - start)
    end = time.perf_counter() - start
    return {"arrivals": arrivals, "latency": end, "usage": usage}


async def repetition(
    base_url: str, prompts: list[str], streams: int, tokens: int
) -> dict:
    """One closed-loop repetition of `prompts` over `streams` streams, each
    request generating `tokens` tokens.
    """  # noqa: D205
    queue: asyncio.Queue[str] = asyncio.Queue()
    for prompt in prompts:
        queue.put_nowait(prompt)
    results: list[dict] = []
    limits = httpx.Limits(max_connections=streams * 2)
    async with httpx.AsyncClient(timeout=1800, limits=limits) as client:

        async def worker() -> None:
            while not queue.empty():
                prompt = queue.get_nowait()
                results.append(
                    await stream_one(client, base_url, prompt, tokens)
                )

        began = time.time()
        start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(streams)))
        wall = time.perf_counter() - start
    # The wall-clock span, to set a slow repetition beside the deployment's
    # log.
    return {"wall_s": wall, "began": began, "requests": results}


def workload(base_url: str, rows_path: Path, load: str = "fixed") -> dict:
    """The cell's workload: warm-up, then :data:`REPETITIONS` repetitions over
    distinct rows, reduced to throughput per repetition and latency
    percentiles over every request.
    """  # noqa: D205
    rows = [
        json.loads(line)["prompt"]
        for line in rows_path.read_text().splitlines()
    ]
    streams, requests, count, tokens = LOADS[load]
    asyncio.run(
        repetition(base_url, rows[1000 : 1000 + WARMUP], streams, tokens)
    )
    repetitions = []
    for index in range(count):
        chosen = rows[index * requests : (index + 1) * requests]
        repetitions.append(
            asyncio.run(repetition(base_url, chosen, streams, tokens))
        )

    ttft, tpot, itl, throughput, prompt_tokens, output_tokens = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for done in repetitions:
        produced = 0
        for request in done["requests"]:
            usage = request["usage"] or {}
            output = usage.get("completion_tokens", 0)
            produced += output
            output_tokens.append(output)
            prompt_tokens.append(usage.get("prompt_tokens", 0))
            arrivals = request["arrivals"]
            if arrivals:
                ttft.append(arrivals[0])
                itl.extend(
                    later - earlier
                    for earlier, later in zip(arrivals, arrivals[1:])
                )
                if output > 1:
                    tpot.append(
                        (request["latency"] - arrivals[0]) / (output - 1)
                    )
        throughput.append(produced / done["wall_s"])

    def spread(values: list[float], scale: float = 1.0) -> dict:
        return {
            "p50": (percentile(values, 0.5) or 0) * scale,
            "p99": (percentile(values, 0.99) or 0) * scale,
            "min": min(values) * scale if values else None,
            "max": max(values) * scale if values else None,
        }

    return {
        "output_tok_s": {
            "median": statistics.median(throughput),
            "min": min(throughput),
            "max": max(throughput),
            "each": throughput,
            "spans": [
                [done["began"], done["began"] + done["wall_s"]]
                for done in repetitions
            ],
        },
        "ttft_ms": spread(ttft, 1e3),
        "tpot_ms": spread(tpot, 1e3),
        "itl_ms": spread(itl, 1e3),
        "requests": len(ttft),
        "load": load,
        "prompt_tokens": statistics.median(prompt_tokens)
        if prompt_tokens
        else None,
        "output_tokens": sorted(set(output_tokens)),
    }


# ---------------------------------------------------------------------------
# Updates.


def apply(server: Server, interrupt_on_trial: bool) -> dict:
    """Run ``evoserve serve`` again on the server's package: the update. With
    `interrupt_on_trial` the command is interrupted :data:`ROLLBACK_AFTER_S`
    after it printed the trial phase, which rolls the update back.

    Returns the exit status, the printed phases, the revision record and the
    command's wall time.
    """  # noqa: D205
    assert server.package is not None and server.executable is not None
    start = time.monotonic()
    process = subprocess.Popen(
        [str(server.executable), "serve", str(server.package)],
        env=dict(server.environment),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines: list[str] = []
    interrupted = False
    interrupted_at: float | None = None
    revisions = admin.state_directory(server) / "revisions"
    before = newest_revision(revisions)

    def deadline() -> None:
        process.send_signal(signal.SIGINT)

    timer = threading.Timer(UPDATE_S, deadline)
    timer.start()
    assert process.stdout is not None
    try:
        for line in process.stdout:
            lines.append(line.rstrip("\n"))
            if (
                interrupt_on_trial
                and not interrupted
                and line.strip() == "evoserve: trial"
            ):
                time.sleep(ROLLBACK_AFTER_S)
                process.send_signal(signal.SIGINT)
                interrupted = True
                interrupted_at = time.time()
        code = process.wait()
    finally:
        timer.cancel()
    wall = time.monotonic() - start

    # The revision the change wrote: the one its record line names, or, for
    # a command that ended without printing one (an interrupted command),
    # the newest revision written since it began.
    number = None
    for line in lines:
        matched = admin.RECORD_LINE.match(line)
        if matched:
            number = int(matched.group(1))
    if number is None:
        newest = newest_revision(revisions)
        number = newest if newest is not None and newest != before else None
    record = None
    if number is not None:
        stored = revisions / str(number) / "revision.toml"
        record = tomllib.loads(stored.read_text())
        record["revision"] = number
    return {
        "code": code,
        "output": lines,
        "record": record,
        "wall_s": wall,
        "interrupted": interrupted,
        "interrupted_at": interrupted_at,
    }


def newest_revision(revisions: Path) -> int | None:
    """The highest revision number the deployment's state holds."""
    numbers = [
        int(entry.name) for entry in revisions.iterdir() if entry.name.isdigit()
    ]
    return max(numbers, default=None)


#: The phases an update ends in.
ENDED_PHASES = ("committed", "rolled_back", "abandoned")


def wait_for_end(
    server: Server, revision: int, timeout_s: float = 900
) -> dict | None:
    """Wait until the update revision `revision` started logs the phase it
    ends in, and return that phase's event (its daemon time in seconds and
    fields); ``None`` when it did not end within `timeout_s`.

    An interrupted command ends before its update does: the daemon rolls the
    update back once the command's connection closed, and a change submitted
    meanwhile is refused as in progress.
    """  # noqa: D205
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            entered = admin.logs(server, "update", update=str(revision))
        except AssertionError:
            entered = []
        for event in entered:
            if event.fields.get("phase") in ENDED_PHASES:
                return {
                    "time_s": event.time / 1e9,
                    **{k: event.fields.get(k) for k in ("phase", "failure")},
                }
        time.sleep(0.5)
    return None


#: The decode replicas' import counters (``docs/configuration.md``,
#: Replicas): the imports a handoff responded ``Imported``, and ``Failed``.
IMPORTED = "evoserve_request_imports_total"
IMPORT_FAILED = "evoserve_request_import_failures_total"


def imports(server: Server) -> dict[str, float]:
    """The deployment's handoff imports so far, imported and failed. The
    scheduler reports its counters once a report period, so they are read
    after the store's latest report settled.
    """  # noqa: D205
    time.sleep(3)
    return {
        "imported": admin.counter(server, IMPORTED),
        "failed": admin.counter(server, IMPORT_FAILED),
    }


def engine_states(server: Server, since: float) -> list[dict]:
    """Every replica engine's lifecycle change since the wall-clock moment
    `since` (``log`` events of source ``engine``), with the daemon's time:
    when the target served and the previous side drained, to set the
    clients' stalls beside.
    """  # noqa: D205
    try:
        changed = admin.logs(server, "engine", after=int(since * 1e9))
    except AssertionError:
        return []
    return [
        {
            "time_s": event.time / 1e9,
            "replica": event.labels.get("replica"),
            "from": event.fields.get("from"),
            "to": event.fields.get("to"),
        }
        for event in changed
    ]


def update_phases(server: Server, revision: int) -> list[dict]:
    """The update phases revision `revision` started, as its ``log`` events
    state them (phase, switch_ms, failure).
    """  # noqa: D205
    try:
        entered = admin.logs(server, "update", update=str(revision))
    except AssertionError:
        return []
    return [
        {"time_s": event.time / 1e9}
        | {
            key: event.fields.get(key)
            for key in (
                "phase",
                "change",
                "switch_ms",
                "trial_s",
                "failure",
                "epoch_form",
            )
            if event.fields.get(key) is not None
        }
        for event in entered
    ]


#: A log line of a process of the deployment: its kind, its time of day and
#: its message, the terminal colours removed.
LOG_LINE = re.compile(
    r"^\((?P<process>\w+) pid=\d+\) (?P<level>\w+) \S+ (?P<time>[\d:]+) "
    r"\[[^]]*\] (?P<message>.*)$"
)
COLOURS = re.compile(r"\x1b\[[0-9;]*m")


def breakdown(log: Path, offset: int) -> dict:
    """Where an update's time went, from the deployment's log after byte
    `offset`: the engines' preparation of a generation (its kernels' staging,
    which loads the new module's model and profiles every bucket with it; the
    compile cache's hits and compilations; the module loads), the paired
    forwards and their compared calls by reference side, the buckets
    captured again, the switch, and for an epoch the room its target asked
    the serving engines for and when the target parked and served.
    """  # noqa: D205
    with log.open("rb") as stream:
        stream.seek(offset)
        text = stream.read().decode(errors="replace")
    found: dict[str, Any] = {
        "staged": [],
        "compile_cache": [],
        "paired_forwards": 0,
        "compared_calls": {},
        "captured_buckets": 0,
        "room_asked": [],
        "marks": {},
        "warnings": [],
    }
    marks = {
        "prepare_sent": "command=Prepare(",
        "prepared": "report=Some(Prepared(",
        "switched": "report=Some(Switched(",
        "target_parked": "report=Some(Parked(",
        "target_serving": "the update's target serves the deployment",
        "drained": "report=Some(Drained(",
        "rollback": "the update returns the deployment to the previous epoch",
        "commit": "command=Commit(",
    }
    for raw in text.splitlines():
        line = LOG_LINE.match(COLOURS.sub("", raw))
        if line is None:
            continue
        message, moment = line["message"], line["time"]
        for name, needle in marks.items():
            if needle in message:
                found["marks"].setdefault(name, moment)
        if "kernels were staged, loaded and prepared" in message:
            found["staged"].append(dict(re.findall(r"(\w+_ms)=(\d+)", message)))
        elif (
            "in the compile cache" in message or "compiling a module" in message
        ):
            found["compile_cache"].append(message[:200])
        elif "a paired forward compared" in message:
            found["paired_forwards"] += 1
        elif "a changed function was computed by both sides" in message:
            side = re.search(r'reference="(\w+)"', message)
            key = side[1] if side else "?"
            found["compared_calls"][key] = (
                found["compared_calls"].get(key, 0) + 1
            )
        elif "was captured beside the serving graphs" in message:
            found["captured_buckets"] += 1
        elif "asks the daemon for room" in message:
            found["room_asked"].append(moment)
        elif "communicator initialized" in message:
            # A collective group's shape: its size, whether every rank lies
            # on this host and whether it uses NVLink multicast, and its
            # NCCL initialization time.
            found.setdefault("communicators", []).append(
                dict(re.findall(r"(\w+)=(\S+)", message))
            )
        if line["level"] in ("WARN", "ERROR") and len(found["warnings"]) < 5:
            found["warnings"].append(f"{moment} {message[:240]}")
    return found


# ---------------------------------------------------------------------------
# A run.


def write_package(
    server_package: Path, config: dict, main: str, sysroot: Path
) -> None:
    """Write the cell's package: its options and its module's ``main``, its
    packages those of `sysroot`, the checkout the served executable was built
    in, so the module builds against the interface crate the engines serve.
    """  # noqa: D205
    dependencies = {"evoserve": {"path": str(sysroot / "sdk" / "evoserve")}}
    for name in MODULE_PACKAGES:
        dependencies[name] = {"path": str(packages.package_dir(sysroot, name))}
    packages.write(
        server_package,
        config,
        dependencies=dependencies,
        main=MAINS[main],
        lock=sysroot / packages.LOCK,
    )


def run(arguments: argparse.Namespace) -> int:
    plan = PLANS[arguments.plan]
    if arguments.cells is not None:
        chosen = set(arguments.cells.split(","))
        plan = dataclasses.replace(
            plan,
            cells=tuple(
                cell
                for index, cell in enumerate(plan.cells)
                if index == 0 or cell.name in chosen
            ),
        )
    out = Path(arguments.out).resolve()
    # The lock files name this host by its ssh alias, which no other
    # cluster's host shares: refused before the run leaves anything.
    lock_host = arguments.lock_host or os.environ.get("LOCKHOST")
    if not lock_host:
        raise SystemExit(
            "name this host's ssh alias, which names its lock files: "
            "--lock-host or LOCKHOST"
        )
    out.mkdir(parents=True, exist_ok=True)
    cells_path = out / "cells.jsonl"
    if cells_path.exists():
        # A run's records are never overwritten: earlier evidence is moved out
        # of the canonical path by hand.
        raise SystemExit(f"{cells_path} exists; move the earlier run out first")
    (out / "command").write_text(shlex.join(sys.argv) + "\n")

    # A two-host deployment names both hosts by the addresses of the ssh
    # connection between them, never by their host names, which can be equal.
    leader = lock_host
    if plan.two_hosts:
        peer = RemoteHost.of(arguments.peer, Path(arguments.evoserve).resolve())
        hosts = Hosts(leader, arguments.peer, (peer.here, peer.name))
    else:
        hosts = Hosts(leader, None)
    gpus = [int(value) for value in arguments.devices.split(",")]
    peer_gpus = [int(value) for value in arguments.peer_devices.split(",")]
    visible = ",".join(map(str, gpus))
    peer_visible = ",".join(map(str, peer_gpus))
    work = Path(arguments.work)
    local = Path(arguments.local)
    evoserve = Path(arguments.evoserve).resolve()
    # The executable's sysroot (`evoserve sysroot`), whose packages the cells'
    # modules are composed of.
    sysroot = Path(
        subprocess.run(
            [str(evoserve), "sysroot"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    rows_path = Path(arguments.artifacts) / WORKLOAD_ROWS
    if not rows_path.is_file():
        raise SystemExit(f"the workload's rows are missing: {rows_path}")

    check_floors(hosts)
    with ExitStack() as owned:
        tag = f"live-matrix-{plan.model.split('/')[1].split('@')[0]}"
        # The host lock of each host the run serves on, before its GPU
        # locks: shared, or exclusive for a large load.
        large = any(name in plan.model for name in LARGE_LOADS)
        owned.enter_context(
            held_host_lock(lock_host, large, arguments.wait_for_locks)
        )
        if hosts.peer is not None:
            owned.enter_context(
                held_host_lock(hosts.peer, large, arguments.wait_for_locks)
            )
        if not arguments.locks_held:
            owned.enter_context(
                held_locks(
                    lock_host,
                    gpus,
                    (hosts.peer, peer_gpus, tag) if hosts.peer else None,
                    arguments.wait_for_locks,
                )
            )

        # A lock file binds only the cases that take it: a process another
        # deployment left on a GPU (a server whose case ended without
        # stopping it) holds the GPU without its lock, and the deployment's
        # start would fail claiming it. The run ends at once naming it.
        occupied = gpu_processes(lock_host, None, gpus)
        if hosts.peer is not None:
            occupied += gpu_processes(lock_host, hosts.peer, peer_gpus)
        if occupied:
            failure = (
                "GPUs this run holds the locks of run other processes: "
                + ("; ".join(occupied))
            )
            record(
                cells_path,
                {
                    "cell": plan.cells[0].name,
                    "status": "failed",
                    "first_error": failure,
                },
            )
            print(failure, file=sys.stderr, flush=True)
            return 2

        # Every Transfer Server copies by a calibration of its host's GPUs at
        # one path (a two-host plan's on both hosts, with NIXL's READs),
        # named by the GPUs it measures.
        devices_name = visible.replace(",", "")
        if hosts.peer is not None:
            devices_name += "-" + peer_visible.replace(",", "")
        calibration = local / f"transfer-calibration-{devices_name}.json"
        measured = [(visible, None)]
        if hosts.peer is not None:
            measured.append((peer_visible, hosts.peer))
        threads = [
            threading.Thread(
                target=calibrate,
                args=(
                    evoserve,
                    calibration,
                    seen,
                    host,
                    hosts.peer is not None,
                ),
            )
            for seen, host in measured
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if not calibration.is_file():
            raise SystemExit(f"no transfer calibration at {calibration}")

        modules = local / "modules"
        settings = Settings(
            evoserve=evoserve,
            compile_config={
                "writable_root": str(modules),
                "read_only_roots": sorted(arguments.read_only_root),
            },
            calibration=calibration,
            join_port=arguments.join_port,
            state=work / "state" / out.name,
            cache=local / "cache",
        )
        # A Unix socket's path holds at most 107 bytes: the runtime
        # directory lies in /tmp whatever TMPDIR names.
        runtime = Path(tempfile.mkdtemp(prefix="evoserve-live-", dir="/tmp"))
        owned.callback(shutil.rmtree, runtime, True)
        base = base_options(plan, hosts, settings)
        package = work / "packages" / out.name / "live-matrix"

        first = plan.cells[0]
        write_package(
            package, merged(base, first.config(hosts)), first.main, sysroot
        )
        started = time.monotonic()
        server = launch(
            [str(evoserve), "serve", str(package)],
            out / "leader.log",
            run_environment(settings, runtime, visible),
        )
        server.package = package
        server.runtime = runtime
        owned.callback(server.stop)
        if hosts.peer is not None:
            server.wait("listening")
            owned.enter_context(
                follower(
                    settings,
                    server,
                    hosts.peer,
                    peer_visible,
                    out / "follower.log",
                )
            )
        try:
            server.wait("serving", START_S)
        except (RuntimeError, TimeoutError) as error:
            reason = start_failure(out / "leader.log") or str(error)[-3000:]
            record(
                cells_path,
                {"cell": first.name, "status": "failed", "first_error": reason},
            )
            print(
                f"the deployment did not start: {reason}",
                file=sys.stderr,
                flush=True,
            )
            return 1
        start_s = time.monotonic() - started

        reference = None
        previous = None
        failed = False
        for index, cell in enumerate(plan.cells):
            entry: dict[str, Any] = {
                "cell": cell.name,
                "model": plan.model,
                "hosts": [h for h in (hosts.leader, hosts.peer) if h],
                "entries": list(hosts.entries or ()),
            }
            if cell.pending:
                entry.update(status="pending", waits_on=cell.pending)
                record(cells_path, entry)
                continue
            if index == 0:
                entry.update(switch={"kind": "start", "wall_s": start_s})
            else:
                write_package(
                    package,
                    merged(base, cell.config(hosts)),
                    cell.main,
                    sysroot,
                )
                log_offset = (out / "leader.log").stat().st_size
                background = Background(server.base_url)
                # The loop's steady state before the change.
                time.sleep(STEADY_S)
                applied_at = time.time()
                applied = apply(server, cell.rollback)
                rec = applied["record"] or {}
                # The update ends after an interrupted command does: the
                # next change waits for it, and its end times the rollback.
                # A change refused before it began an update logs no phase.
                revision = rec.get("revision")
                began = update_phases(server, int(revision)) if revision else []
                ended = (
                    wait_for_end(server, int(revision))
                    if began and rec.get("effect") in ("epoch", "generation")
                    else None
                )
                if ended is not None:
                    # The revision's record states the result once the
                    # update ended, which an interrupted command does not
                    # wait for.
                    stored = admin.state_directory(server) / "revisions"
                    rec = tomllib.loads(
                        (stored / str(revision) / "revision.toml").read_text()
                    ) | {"revision": revision}
                entry["serving_during_switch"] = background.stop()
                # The spans a client may stall over: each switch (an epoch's
                # or a generation's, a rollback's switch back), from its
                # switching phase to its next phase, else the commit of a
                # change that takes effect at a step boundary.
                phases = (
                    update_phases(server, int(revision)) if revision else []
                )
                instants = [
                    (phase["time_s"], following["time_s"])
                    for phase, following in zip(phases, phases[1:])
                    if phase.get("phase") == "switching"
                ] or [
                    (phase["time_s"], phase["time_s"])
                    for phase in phases
                    if phase.get("phase") == "committed"
                ]
                entry["client_stalls"] = background.stalls(applied_at, instants)
                entry["switch"] = {
                    "kind": "rollback" if cell.rollback else "apply",
                    "code": applied["code"],
                    "wall_s": applied["wall_s"],
                    "effect": rec.get("effect"),
                    "result": rec.get("result"),
                    "reason": rec.get("reason"),
                    "seconds": rec.get("seconds"),
                    "revision": rec.get("revision"),
                    "phases": phases,
                    "ended": ended,
                    "interrupted_at": applied["interrupted_at"],
                    "breakdown": breakdown(out / "leader.log", log_offset),
                    "engine_states": engine_states(server, applied_at),
                }
                (out / f"{cell.name}.update.log").write_text(
                    "\n".join(applied["output"]) + "\n"
                )
                expected = "rolled_back" if cell.rollback else "converged"
                if cell.rollback and not applied["interrupted"]:
                    # A rollback is the trial's: an update that ended before
                    # its trial (abandoned) is no rollback.
                    rec = {**rec, "result": "ended before its trial"}
                if rec.get("result") != expected:
                    # The deployment serves what it served before the change
                    # (or, for a rollback that converged, the cell); every
                    # later cell states its whole package, so the plan goes
                    # on.
                    entry.update(
                        status="failed",
                        first_error=(
                            rec.get("reason")
                            or "\n".join(applied["output"][-20:])
                        )[:3000],
                    )
                    record(cells_path, entry)
                    print(
                        json.dumps(
                            {
                                key: entry.get(key)
                                for key in ("cell", "status", "first_error")
                            }
                        ),
                        flush=True,
                    )
                    failed = True
                    continue
            served = plan.cells[index - 1] if cell.rollback else cell
            entry["config"] = {
                "serves": served.name,
                "layout": served.config(hosts),
                "main": served.main,
            }

            try:
                tokens = probe(server.base_url)
                (out / f"{cell.name}.responses.json").write_text(
                    json.dumps(tokens, indent=1)
                )
                versus_previous = (
                    compare(previous, tokens) if previous is not None else None
                )
                versus_reference = (
                    compare(reference, tokens)
                    if reference is not None
                    else None
                )
                entry["correctness"] = {
                    "previous": "match"
                    if previous is not None and versus_previous is None
                    else (versus_previous or "first"),
                    "reference": "match"
                    if reference is not None and versus_reference is None
                    else (versus_reference or "first"),
                }
                if reference is None:
                    reference = tokens
                previous = tokens
                imports_before = (
                    imports(server) if served.main == "disaggregation" else None
                )
                entry["workload"] = dict(
                    zip(
                        (
                            "load",
                            "streams",
                            "requests",
                            "repetitions",
                            "tokens",
                        ),
                        (served.load, *LOADS[served.load]),
                    )
                )
                entry["performance"] = workload(
                    server.base_url, rows_path, served.load
                )
                failure = versus_previous or versus_reference
                if imports_before is not None:
                    # A handoff whose import fails computes its prompt again
                    # on the decode replica, which still responds the same
                    # tokens: the imports are judged on their own.
                    done = imports(server)
                    entry["imports"] = {
                        key: done[key] - imports_before[key] for key in done
                    }
                    if failure is None and (
                        entry["imports"]["failed"] > 0
                        or entry["imports"]["imported"] == 0
                    ):
                        failure = (
                            f"the workload's handoffs imported "
                            f"{entry['imports']['imported']:.0f} requests and "
                            f"failed {entry['imports']['failed']:.0f}"
                        )
                # A request of the background loop that failed during the
                # change is a client the change failed, whatever the tokens
                # of the fixed prompts: the cell fails with it.
                during = entry.get("serving_during_switch")
                if failure is None and during and during["failed"] > 0:
                    failure = (
                        f"{during['failed']} of "
                        f"{during['ok'] + during['failed']} requests asked "
                        f"during the change failed: {during['first_error']}"
                    )
                entry["status"] = "failed" if failure else "passed"
                if failure:
                    entry["first_error"] = failure
            except Exception as error:  # noqa: BLE001 - the cell's first error is its record
                entry.update(
                    status="failed",
                    first_error=f"{type(error).__name__}: {error}"[:3000],
                )
            record(cells_path, entry)
            print(
                json.dumps(
                    {
                        key: entry.get(key)
                        for key in ("cell", "status", "first_error")
                    }
                ),
                flush=True,
            )
            failed |= entry.get("status") == "failed"
    # A run whose deployment served but some cell failed ends with 3, so a
    # chain of runs states it.
    return 3 if failed else 0


def record(path: Path, entry: dict) -> None:
    """Append one cell's record."""
    with path.open("a") as output:
        output.write(json.dumps(entry, default=str) + "\n")


# ---------------------------------------------------------------------------
# The report.


#: The summary's columns.
COLUMNS = (
    "Run",
    "Cell",
    "Status",
    "Switch",
    "Effect",
    "Switch s (command / record)",
    "switch_ms",
    "Served during switch",
    "Client stall at switch ms (steady ITL p99 / max)",
    "vs previous",
    "vs first",
    "out tok/s",
    "TTFT ms p50 / p99",
    "TPOT ms p50 / p99",
    "ITL ms p50 / p99",
    "First error or defect waited on",
)


def verdict(value: str | None) -> str:
    """A correctness comparison as the summary states it."""
    if value in ("match", "first", None):
        return value or ""
    return "differs"


def kind(switch: dict) -> str:
    """How a cell was reached, with an interrupted update's time from the
    interrupt to the phase it ended in.
    """  # noqa: D205
    ended = switch.get("ended") or {}
    interrupted = switch.get("interrupted_at")
    if interrupted and ended.get("time_s"):
        return (
            f"{switch.get('kind', '')} ({ended.get('phase')} "
            f"{ended['time_s'] - interrupted:.1f} s after the interrupt)"
        )
    return switch.get("kind", "")


def stall(stalls: dict | None) -> str:
    """The longest client stall over each switch beside the steady state's
    inter-chunk gaps, in milliseconds.
    """  # noqa: D205
    if not stalls:
        return ""

    def number(value: float | None) -> str:
        return "–" if value is None else f"{value:.0f}"

    steady = stalls["steady"]
    switches = ", ".join(
        number(switch["stall_at_switch_max_ms"])
        for switch in stalls["switches"]
    )
    return (
        f"{switches or '–'} ({number(steady['itl_p99_ms'])} / "
        f"{number(steady['itl_max_ms'])})"
    )


def row(run_name: str, entry: dict) -> list[str]:
    """One cell's row of the summary."""
    switch = entry.get("switch") or {}
    phases = switch.get("phases") or []
    switch_ms = next(
        (
            phase["switch_ms"]
            for phase in reversed(phases)
            if phase.get("switch_ms")
        ),
        "",
    )
    during = entry.get("serving_during_switch")
    correctness = entry.get("correctness") or {}
    perf = entry.get("performance") or {}
    throughput = perf.get("output_tok_s")
    seconds = switch.get("seconds")
    recorded = "" if seconds is None else f"{seconds:.1f}"

    def pair(name: str, digits: int) -> str:
        if not perf:
            return ""
        values = perf[name]
        return f"{values['p50']:.{digits}f} / {values['p99']:.{digits}f}"

    error = entry.get("first_error") or entry.get("waits_on") or ""
    return [
        run_name,
        entry["cell"],
        entry.get("status", ""),
        kind(switch),
        str(switch.get("effect") or ""),
        f"{switch['wall_s']:.1f} / {recorded}"
        if switch.get("wall_s") is not None
        else "",
        str(switch_ms),
        f"{during['ok']} ok / {during['failed']} failed" if during else "",
        stall(entry.get("client_stalls")),
        verdict(correctness.get("previous")),
        verdict(correctness.get("reference")),
        f"{throughput['median']:.0f} "
        f"[{throughput['min']:.0f}–{throughput['max']:.0f}]"
        if throughput
        else "",
        pair("ttft_ms", 0),
        pair("tpot_ms", 2),
        pair("itl_ms", 2),
        error.replace("|", "\\|").replace("\n", " ")[:240],
    ]


def report(arguments: argparse.Namespace) -> int:
    """Write ``summary.md`` under the root from every run's records."""
    root = Path(arguments.root)
    lines = [
        "# Live configuration matrix",
        "",
        "Written by `tools/release/live_matrix.py report` from each run's "
        f"`cells.jsonl`. Workload: {REPETITIONS} repetitions of {REQUESTS} "
        f"requests over {CONCURRENCY} streams, 1024 prompt and "
        f"{OUTPUT_TOKENS} greedy output tokens with `ignore_eos`; "
        "throughput is the median repetition [min–max], latencies p50 / p99 "
        "over every request.",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + " --- |" * len(COLUMNS),
    ]
    # A cell's verdict a later reading corrects (a judgement the driver of the
    # run could not make), by run and cell: its status and why. The records
    # themselves stay as the run wrote them.
    corrections = {}
    corrected = root / "corrections.jsonl"
    if corrected.exists():
        for line in corrected.read_text().splitlines():
            fix = json.loads(line)
            corrections[(fix["run"], fix["cell"])] = fix
    for cells in sorted(root.glob("*/cells.jsonl")):
        for line in cells.read_text().splitlines():
            entry = json.loads(line)
            fix = corrections.get((cells.parent.name, entry["cell"]))
            if fix is not None:
                entry = {
                    **entry,
                    "status": f"{fix['status']} (corrected)",
                    "first_error": fix["why"],
                }
            lines.append(
                "| " + " | ".join(row(cells.parent.name, entry)) + " |"
            )
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main() -> int:
    # A run stopped with SIGTERM ends as one interrupted does: the deployment
    # it started is stopped and its GPU locks released.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser(
        "run", help="run one plan on a live deployment"
    )
    running.add_argument("--plan", choices=sorted(PLANS), required=True)
    running.add_argument(
        "--out", required=True, help="the run's directory under artifacts/"
    )
    running.add_argument(
        "--evoserve", required=True, help="the evoserve executable"
    )
    running.add_argument(
        "--devices", default="0,1,2,3", help="this host's GPUs"
    )
    running.add_argument(
        "--lock-host",
        default=None,
        help="this host's ssh alias, which names its GPU and host lock "
        "files (default: the LOCKHOST environment variable)",
    )
    running.add_argument(
        "--peer", default=None, help="the second host (ssh destination)"
    )
    running.add_argument(
        "--peer-devices", default="0,1,2,3", help="the peer's GPUs"
    )
    running.add_argument("--join-port", type=int, default=29731)
    running.add_argument(
        "--work",
        required=True,
        help="a directory both hosts mount: the package and state",
    )
    running.add_argument(
        "--local",
        required=True,
        help="a path on each host's own disk: compile root, cache",
    )
    running.add_argument(
        "--read-only-root",
        action="append",
        default=[],
        help="a compile root other runs filled, read by its modules' content",
    )
    running.add_argument(
        "--artifacts",
        default=str(REPOSITORY / "artifacts"),
        help="the artifacts directory that holds the workload's rows",
    )
    running.add_argument(
        "--wait-for-locks",
        action="store_true",
        help="wait until the GPU locks of this host (and the peer) are all "
        "free at once",
    )
    running.add_argument(
        "--locks-held",
        action="store_true",
        help="the caller holds the GPU locks for this run (a hold that "
        "spans several runs), so the run takes none",
    )
    running.add_argument(
        "--cells",
        default=None,
        help="the plan's cells to run, comma-separated (its first always "
        "starts the deployment): a setup probe's slice",
    )
    reporting = commands.add_parser(
        "report", help="write summary.md from the runs' records"
    )
    reporting.add_argument("root")
    arguments = parser.parse_args()
    if arguments.command == "run":
        if arguments.peer is None and PLANS[arguments.plan].two_hosts:
            parser.error(
                f"the plan {arguments.plan} spans two hosts: name --peer"
            )
        return run(arguments)
    return report(arguments)


if __name__ == "__main__":
    sys.exit(main())
