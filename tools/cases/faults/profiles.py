"""Writes profiles.toml: the fault experiment's points for `evoserve-eval`.

`python3 profiles.py` writes `profiles.toml` beside this script (protocol.md):

- `control`: the deployment `plugin/base` serving the load for `CONTROL_S`
  with no fault, whose outputs are every other point's reference;
- `plugin-slice`, `plugin-run`: from `plugin/base`, cycles that mount a
  faulting plugin (`cycle.py`): one of each kind, and `RUNS` of each;
- `deadline-slice`, `deadline-run`: from `deadline/base`, one and `RUNS`
  cycles of the schedule whose call runs to its wall-clock deadline;
- `remote-<target>-slice`, `remote-<target>-run`: the two-host deployment
  `remote/base` under the load, the process `target` of the second host
  killed (`kill.py`) once, `KILL_AT_S` into the load.

Every point leaves the deployment without a request for `QUIET_S` after its
warm-up and after its load (`load.quiet_s`), when what it holds at rest is
read (`run_point.sh` samples it once a second). Paths come from the
environment at run time (`run_point.sh` sets them): `E5_WORK` holds the
packages and the deployment's caches, `E5_STATE` is the point's fresh state
directory, `E5_PROMPTS` the prompt rows, `E5_BIN` the binaries under test,
`E5_PEER` the second host and `E5_PEER_RUNTIME` its daemon's runtime
directory.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

DEV = "/workspace/dev/uniserve-v1"
WORK = "${E5_WORK:-" + DEV + "/target/agents/e4e5/faults}"
PROMPTS = "${E5_PROMPTS:-" + DEV + "/artifacts/cases/prompts/fixed-512.jsonl}"
EVOSERVE = "${E5_BIN}/evoserve"
PORT = 18812

#: The deployment's caches (its compile environment and modules, the module
#: builds), on the serving host's own disk: the shared file system refuses
#: the compile environment's large files.
CACHE = "/var/tmp/evoserve-e4e5"

#: The first cycle's start after the load's, and the steady serving between
#: two cycles, in seconds.
FIRST_AT_S = 30.0
SETTLE_S = 15.0

#: How long a cycle holds after its change converged, by kind: the plugin
#: faults 5 s after its first call; a call that loops runs to its 5 s
#: deadline; a schedule that decides nothing is a stall after the base's 30 s
#: starvation bound. Each holds 5 s beyond what its fault and its fallback take.
HOLD_S = {
    "trap": 10.0,
    "fuel": 10.0,
    "handler": 10.0,
    "deadline": 15.0,
    "stall": 45.0,
}

#: Cycles of each kind in a run, and of the stall, whose cycles each hold 45 s.
RUNS = 10
STALL_RUNS = 3

#: The control's length, in seconds.
CONTROL_S = 300.0

#: The rests around a load, in seconds.
QUIET_S = 20.0

#: The streams of the closed loop.
STREAMS = 64

#: The two-host points: the load's length and when the kill comes.
REMOTE_S = 180.0
KILL_AT_S = 60.0

#: The processes of the second host a remote point kills, by the command
#: line pattern `kill.py` matches among the processes of the deployment's
#: daemon there: the engine (main process), the Transfer Server (the storage
#: server's child) and the daemon itself.
TARGETS = {
    "engine": r"engine --launch",
    "transfer": r"storage-server child",
    "daemon": r"evoserve serve ",
}


def toml(value: object) -> str:
    """A TOML value: JSON's spelling of strings, numbers, booleans and arrays
    is TOML's.
    """  # noqa: D205
    return json.dumps(value)


def server(name: str, package: str) -> list[str]:
    return [
        f"[servers.{name}]",
        'host = "127.0.0.1"',
        f"port = {PORT}",
        'ready_path = "/health"',
        f"command = {toml([EVOSERVE, 'serve', f'{WORK}/packages/{package}'])}",
        "",
        f"[servers.{name}.environment]",
        'CUDA_DEVICE_ORDER = "PCI_BUS_ID"',
        'CUDA_VISIBLE_DEVICES = "${CUDA_VISIBLE_DEVICES:-0}"',
        'HF_HUB_OFFLINE = "1"',
        f'XDG_CACHE_HOME = "{CACHE}/cache"',
        'XDG_STATE_HOME = "${E5_STATE}"',
        'MAX_JOBS = "8"',
        'CARGO_BUILD_JOBS = "16"',
        "",
    ]


def point(
    name: str,
    server_name: str,
    duration_s: float,
    changes: list[list[str]],
    streams: int = STREAMS,
) -> list[str]:
    lines = [
        f"[benchmarks.{name}]",
        f'server = "{server_name}"',
        'task = "text"',
        'model = "Qwen3.6-35B-A3B"',
        'dataset = "jsonl"',
        f'dataset_path = "{PROMPTS}"',
        "",
        f"[benchmarks.{name}.load]",
        "num_prompts = 96",
        "request_rate = inf",
        f"max_concurrency = {streams}",
        "warmup_requests = 1",
        "seed = 42",
        f"duration_s = {duration_s}",
        f"settle_s = {SETTLE_S if changes else 0.0}",
        f"quiet_s = {QUIET_S}",
        "request_timeout_s = 3600.0",
        "",
        f"[benchmarks.{name}.sampling]",
        "temperature = 0.0",
        "top_p = 1.0",
        "sampling_seed = 42",
        "ignore_eos = true",
        "stream = true",
        "",
        f"[benchmarks.{name}.sampling.extra_body]",
        "logprobs = true",
        "top_logprobs = 5",
        "return_token_ids = true",
        "return_tokens_as_token_ids = true",
        "chat_template_kwargs = { enable_thinking = false }",
        "",
        f"[benchmarks.{name}.metrics]",
        'output_throughput = "higher"',
        "",
        f"[benchmarks.{name}.provenance]",
        'experiment = "E5 faults"',
        'protocol = "tools/cases/faults/protocol.md"',
        "",
    ]
    for change in changes:
        lines += [f"[[benchmarks.{name}.changes]]", *change, ""]
    return lines


def cycles(packages: str, kinds: list[str]) -> list[list[str]]:
    """One cycle of each of `kinds` in order, each mounting the package of
    its kind from the set `packages`, variants `a` and `b` in turn within a
    kind, and each run `SETTLE_S` after the one before it ended, named by its
    kind and its number among the cycles of that kind.
    """  # noqa: D205
    changes = []
    counts: dict[str, int] = {}
    previous = None
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1
        number = counts[kind]
        name = f"{kind}-{number:02d}"
        variant = "a" if number % 2 == 1 else "b"
        timing = (
            [f"at_s = {FIRST_AT_S}"]
            if previous is None
            else [f'after = "{previous}"', f"delay_s = {SETTLE_S}"]
        )
        previous = name
        command = [
            "python3",
            "tools/cases/faults/cycle.py",
            "--evoserve",
            EVOSERVE,
            "--package",
            f"{WORK}/packages/{packages}/{kind}-{variant}",
            "--hold-s",
            str(HOLD_S[kind]),
        ]
        changes.append(
            [f'name = "{name}"', *timing, f"command = {toml(command)}"]
        )
    return changes


def kill(target: str) -> list[list[str]]:
    """The one change of a remote point: the second host's `target` killed."""
    command = [
        "python3",
        "tools/cases/faults/kill.py",
        "--host",
        "${E5_PEER}",
        "--marker",
        "XDG_RUNTIME_DIR=${E5_PEER_RUNTIME}",
        "--pattern",
        TARGETS[target],
    ]
    return [
        [
            f'name = "kill-{target}"',
            f"at_s = {KILL_AT_S}",
            f"command = {toml(command)}",
        ]
    ]


def main() -> None:
    plugin_kinds = ["trap", "fuel", "handler", "stall"]
    run_kinds = (
        ["trap"] * RUNS
        + ["fuel"] * RUNS
        + ["handler"] * RUNS
        + ["stall"] * STALL_RUNS
    )
    lines = [
        "# The fault experiment's points",
        "# (tools/cases/faults/protocol.md), written by profiles.py.",
        'root = "../../.."',
        "",
        *server("plugin", "plugin/base"),
        *server("deadline", "deadline/base"),
        *server("remote", "remote/base"),
        *point("control", "plugin", CONTROL_S, []),
        *point(
            "plugin-slice", "plugin", FIRST_AT_S, cycles("plugin", plugin_kinds)
        ),
        *point("plugin-run", "plugin", FIRST_AT_S, cycles("plugin", run_kinds)),
        *point(
            "deadline-slice",
            "deadline",
            FIRST_AT_S,
            cycles("deadline", ["deadline"]),
        ),
        *point(
            "deadline-run",
            "deadline",
            FIRST_AT_S,
            cycles("deadline", ["deadline"] * RUNS),
        ),
    ]
    for target in TARGETS:
        for kind in ("slice", "run"):
            lines += point(
                f"remote-{target}-{kind}", "remote", REMOTE_S, kill(target)
            )
    (HERE / "profiles.toml").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
