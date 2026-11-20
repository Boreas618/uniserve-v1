"""Writes the packages of case 5's points under packages/.

The protocol is artifacts/cases/memory/protocol.md. Qwen3.6-35B-A3B BF16 as TP1
groups with the host tier on and Mooncake as the remote store (its master on
rank-4). Two layouts:

- over two nodes, rank-0 (the leader) and rank-4, four groups (each node's GPUs
  0 and 1), each node's peer the other node's storage server through the
  cluster directory, every group computing both phases under the reference
  reclamation order `packages/reclaim`: `reference` (the fault points but the
  transfer's), and `wrong-schedule` and `wrong-reclaim`, that schedule wrapped
  by `../wrong`, which returns an illegal batch or victim with probability 0.05
  per call, its generator seeded 5;
- the handoff points on rank-0 alone, its GPU 0 the prefill group and its GPU 1
  the decode group under `pd-schedule` pinned to one prefill group: `handoff`
  (the transfer's fault points), and `wrong-route` and `wrong-all`, that
  schedule wrapped, corrupting its groups (the handoff choice), and every kind.

`restart-1` and `restart-2` are `reference` with a daemon's own option changed,
the state-holding process restarted in place by its exec.

Run from anywhere: `python3 packages.py`.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGES = HERE / "packages"
# The repository's root, as the packages' path dependencies name it from
# packages/<name>/.
ROOT = "../../../../.."
MODELS_DIR = Path(os.environ.get("UNISERVE_MODELS_DIR", "/workspace/models"))

_hosts = [
    h.strip()
    for h in os.environ.get("UNISERVE_HOSTS", "").split(",")
    if h.strip()
]
PRIMARY_HOST = os.environ.get("RANK4", _hosts[0] if _hosts else "rank-4")
LEADER_HOST = os.environ.get(
    "RANK0", _hosts[1] if len(_hosts) > 1 else "rank-0"
)
PRIMARY_ADDR = os.environ.get("RANK4_ADDR", "10.244.19.78")
MOONCAKE_ADDR = os.environ.get(
    "UNISERVE_MOONCAKE_MASTER_ADDR", f"{PRIMARY_ADDR}:50281"
)

TARGETS = (
    "pd_schedule::Targets { "
    "ttft: std::time::Duration::from_secs(2), "
    "tpot: std::time::Duration::from_millis(50), "
    "keep: 0.6 }"
)
# The disaggregating schedule: one prefill group, the first (rank-0 GPU 0).
DISAGGREGATED = f"pd_schedule::Disaggregated::new({TARGETS}, Some(1))"
RECLAIM = "reclaim::Reclaim"

# Each point's inner schedule and the kinds of `wrong::Kind` the wrapper
# corrupts (none: the schedule unwrapped).
POINTS = {
    "reference": (RECLAIM, []),
    "handoff": (DISAGGREGATED, []),
    "wrong-schedule": (RECLAIM, ["Schedule"]),
    "wrong-reclaim": (RECLAIM, ["Reclaim"]),
    "wrong-route": (DISAGGREGATED, ["Route"]),
    "wrong-all": (DISAGGREGATED, ["Schedule", "Reclaim", "Route"]),
}
# The state-holding process restarted in place: `reference` with a daemon's own
# option changed (update_config.baseline 60 -> 61 -> 62), the daemon's exec.
RESTARTS = {"restart-1": 61, "restart-2": 62}

# The groups of the two nodes, and of the handoff points on the leader alone:
# its GPU 0 the prefill group, its GPU 1 the decode group.
GROUPS = [
    f"{LEADER_HOST}/cuda:0",
    f"{LEADER_HOST}/cuda:1",
    f"{PRIMARY_HOST}/cuda:0",
    f"{PRIMARY_HOST}/cuda:1",
]
HANDOFF = [f"{LEADER_HOST}/cuda:0", f"{LEADER_HOST}/cuda:1"]
MOONCAKE = (
    f'{{ master = "{MOONCAKE_ADDR}", metadata = "P2PHANDSHAKE", '
    "segment_gib = 64 }"
)


def cargo_toml(
    name: str, inner: str, kinds: list[str], baseline: int | None = None
) -> str:
    groups = GROUPS if inner == RECLAIM else HANDOFF
    lines = [
        "# Case 5 of specs/design.md §13.5 "
        "(artifacts/cases/memory/protocol.md),",
        f"# point package {name}. Written by ../../packages.py.",
        "[package]",
        'name = "memory"',
        'version = "0.1.0"',
        'edition = "2024"',
        "publish = false",
        "",
        "[dependencies]",
        f'uniserve = {{ path = "{ROOT}/sdk/uniserve" }}',
    ]
    if inner == RECLAIM:
        lines.append(f'reclaim = {{ path = "{ROOT}/packages/reclaim" }}')
    else:
        lines.append(
            f'pd-schedule = {{ path = "{ROOT}/packages/pd-schedule" }}'
        )
    if kinds:
        lines.append('wrong = { path = "../../wrong" }')
    lines += [
        "",
        "[package.metadata.uniserve]",
        f'model_dir = "{MODELS_DIR / "Qwen3.6-35B-A3B"}"',
        'served_model_name = "Qwen3.6-35B-A3B"',
        "max_model_len = 16384",
        "mem_fraction_static = 0.85",
        f'hosts = ["{LEADER_HOST}", "{PRIMARY_HOST}"]'
        if inner == RECLAIM
        else f'hosts = ["{LEADER_HOST}"]',
        f"data_parallel_size = {len(groups)}",
        "",
        "[package.metadata.uniserve.admin_config]",
        'host = "127.0.0.1"',
        "port = 18794",
        "join = 29713",
        "",
        *(
            [
                "[package.metadata.uniserve.update_config]",
                f"baseline = {baseline}",
                "",
            ]
            if baseline
            else []
        ),
        "[package.metadata.uniserve.kv_cache_config]",
        f"mooncake = {MOONCAKE}",
        "",
        "[package.metadata.uniserve.storage_config]",
        "# Each host's own transfer calibration, measured there by serve.sh.",
        "transfer_calibration = "
        '"/var/tmp/cases-memory/transfer-calibration.json"',
        "# Every input of each host's buffer pool, replayed with its check",
        "# after the point (tools/verification/buffer-pool/scripts/replay.sh),",
        "# on the host's own disk.",
        'buffer_pool_trace = "/var/tmp/cases-memory/trace"',
    ]
    for i, ranks in enumerate(groups):
        lines += [
            "",
            "[[package.metadata.uniserve.worker_groups]]",
            f'id = "model-{i}"',
            f'ranks = ["{ranks}"]',
            "queue_depth = 2",
            "",
            "[package.metadata.uniserve.worker_groups.blocks.model]",
        ]
    lines += ["", "[workspace]", ""]
    return "\n".join(lines)


def main_rs(name: str, inner: str, kinds: list[str]) -> str:
    if kinds:
        listed = ", ".join(f"wrong::Kind::{kind}" for kind in kinds)
        schedule = (
            f"wrong::Wrong::new(\n        {inner},\n"
            f"        vec![{listed}],\n        0.05,\n        5,\n    )"
        )
    else:
        schedule = inner
    return (
        f"//! Case 5's deployment, point package {name}.\n\n"
        "fn main() {\n"
        f"    uniserve::register::schedule({schedule});\n"
        "}\n"
    )


def main() -> None:
    for name, (inner, kinds) in POINTS.items():
        directory = PACKAGES / name
        if directory.exists():
            shutil.rmtree(directory)
        (directory / "src").mkdir(parents=True)
        (directory / "Cargo.toml").write_text(cargo_toml(name, inner, kinds))
        (directory / "src" / "main.rs").write_text(main_rs(name, inner, kinds))
    inner, kinds = POINTS["reference"]
    for name, baseline in RESTARTS.items():
        directory = PACKAGES / name
        if directory.exists():
            shutil.rmtree(directory)
        (directory / "src").mkdir(parents=True)
        toml = cargo_toml(name, inner, kinds, baseline)
        (directory / "Cargo.toml").write_text(toml)
        (directory / "src" / "main.rs").write_text(main_rs(name, inner, kinds))


if __name__ == "__main__":
    main()
