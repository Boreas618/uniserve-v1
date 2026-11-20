"""Writes profiles.toml: case 5's points for `uniserve-eval run`.

The protocol is artifacts/cases/memory/protocol.md. `python3 profiles.py <tree>`
writes the profile beside this script for the export of the tree under test at
<tree>, whose copy of tools/cases/memory the paths name. Every point serves
`fixed-512.jsonl` as a closed loop of 64 streams (32 for each of the two
hosts' groups, which the leader's API serves) for 600 s, with the common
sampling, on a fresh deployment:

- `wrong-schedule`, `wrong-reclaim`, `wrong-route`, `wrong-all` (point 2): the
  schedules wrapped by `../wrong`, no change;
- `fault-<name>` (point 3), on the `reference` deployment, each fault at
  t = 120 s and again at t = 360 s;
- `slice`: `wrong-schedule` for 180 s, a short point that probes the two
  nodes' setup.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("UNISERVE_ROOT", HERE.parents[2]))
ARTIFACTS = Path(os.environ.get("UNISERVE_ARTIFACTS_DIR", REPO / "artifacts"))
PROMPTS = str(ARTIFACTS / "cases/prompts/fixed-512.jsonl")

_hosts = [
    h.strip()
    for h in os.environ.get("UNISERVE_HOSTS", "").split(",")
    if h.strip()
]
PRIMARY_HOST = os.environ.get("RANK4", _hosts[0] if _hosts else "rank-4")
LEADER_HOST = os.environ.get(
    "RANK0", _hosts[1] if len(_hosts) > 1 else "rank-0"
)

WRONG = ["wrong-schedule", "wrong-reclaim", "wrong-route", "wrong-all"]

# Each fault point: its changes, issued at 120 s and at 360 s, as
# (kind, arguments): `cancel` (streams disconnected, the order), `signal`
# (signal.sh's arguments), `update` (a package applied).
FAULTS = {
    "cancel-decode": ("cancel", (8, "oldest")),
    "cancel-transfer": ("cancel", (8, "newest")),
    "cancel-host-load": ("cancel", (8, "newest")),
    "peer-killed": ("signal", (PRIMARY_HOST, "daemon", "KILL")),
    "connector-killed": ("signal", (LEADER_HOST, "connector", "KILL")),
    "task-stopped": ("signal", (LEADER_HOST, "transfer", "STOP", "70", "CONT")),
    "daemon-stopped": ("signal", (LEADER_HOST, "daemon", "STOP", "1", "CONT")),
    "daemon-restarted": ("update", ("restart-1", "restart-2")),
    "daemon-killed": ("signal", (LEADER_HOST, "daemon", "KILL")),
    "engine-stopped": ("signal", (LEADER_HOST, "engine", "STOP", "1", "CONT")),
    "engine-killed": ("signal", (LEADER_HOST, "engine", "KILL")),
}


# The fault points served by the handoff layout: the transfer's.
HANDOFF_FAULTS = {"cancel-transfer", "task-stopped"}


def benchmark(
    point: str, tree: Path, server: str, duration: float = 600.0
) -> list[str]:
    return [
        f"[benchmarks.{point}]",
        f'server = "{server}"',
        'task = "text"',
        'model = "Qwen3.6-35B-A3B"',
        'dataset = "jsonl"',
        f'dataset_path = "{PROMPTS}"',
        "",
        f"[benchmarks.{point}.load]",
        "num_prompts = 96",
        "request_rate = inf",
        "max_concurrency = 64",
        "warmup_requests = 1",
        "seed = 42",
        f"duration_s = {duration}",
        "request_timeout_s = 3600.0",
        "",
        f"[benchmarks.{point}.sampling]",
        "temperature = 0.0",
        "top_p = 1.0",
        "sampling_seed = 42",
        "ignore_eos = true",
        "stream = true",
        "",
        f"[benchmarks.{point}.sampling.extra_body]",
        "logprobs = true",
        "top_logprobs = 5",
        "return_token_ids = true",
        "return_tokens_as_token_ids = true",
        "chat_template_kwargs = { enable_thinking = false }",
        "",
        f"[benchmarks.{point}.metrics]",
        'output_throughput = "higher"',
        "",
        f"[benchmarks.{point}.provenance]",
        f'tree = "{tree.name}"',
        "",
    ]


def server(name: str, tree: Path) -> list[str]:
    case = f"{tree}/tools/cases/memory"
    return [
        f"[servers.{name}]",
        'host = "127.0.0.1"',
        "port = 18794",
        "ready_fd = true",
        f'command = ["{case}/serve.sh", "serve", "{case}/packages/{name}"]',
        "",
        f"[servers.{name}.environment]",
        f'UNISERVE_TREE = "{tree}"',
        "",
    ]


def faults(point: str, kind: str, arguments: tuple, tree: Path) -> list[str]:
    case = f"{tree}/tools/cases/memory"
    out: list[str] = []
    for index, at in enumerate((120.0, 360.0)):
        out += [
            f"[[benchmarks.{point}.changes]]",
            f'name = "{kind}-{index}"',
            f"at_s = {at}",
        ]
        if kind == "cancel":
            out += [
                f"cancel = {arguments[0]}",
                f'cancel_order = "{arguments[1]}"',
            ]
        elif kind == "signal":
            command = [f"{case}/signal.sh", *arguments]
            out.append(
                "command = [" + ", ".join(f'"{c}"' for c in command) + "]"
            )
        else:
            command = [
                f"{case}/serve.sh",
                "serve",
                f"{case}/packages/{arguments[index]}",
            ]
            out.append(
                "command = [" + ", ".join(f'"{c}"' for c in command) + "]"
            )
        out.append("")
    return out


def main() -> None:
    tree = Path(sys.argv[1]).resolve()
    lines = [
        "# Case 5's points (artifacts/cases/memory/protocol.md); written by",
        "# profiles.py for the tree",
        f"# {tree}.",
        'root = "."',
        "",
    ]
    for name in ["reference", "handoff", *WRONG]:
        lines += server(name, tree)
    for name in WRONG:
        lines += benchmark(name, tree, name)
    # A short point of the setup: the deployment of every kind of illegal value.
    lines += benchmark("slice", tree, "wrong-schedule", 180.0)
    for name, (kind, arguments) in FAULTS.items():
        point = f"fault-{name}"
        # The transfer's faults are the handoff points' (rank-0's two groups).
        on = "handoff" if name in HANDOFF_FAULTS else "reference"
        lines += benchmark(point, tree, on)
        lines += faults(point, kind, arguments, tree)
    (HERE / "profiles.toml").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
