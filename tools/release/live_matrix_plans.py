"""Declarative models, layouts, and cells for the release live-matrix driver."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

from evoserve_testing.packages import merged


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
    # epochs' weights: the deployment holds 0.85 of every GPU, as the ownership
    # checks' cost measurement does.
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
