"""Writes profiles.toml: the hot-update experiment's points for `evoserve-eval`.

`python3 profiles.py` writes `profiles.toml` beside this script (protocol.md):

- `control-base`, `control-kernel`: the load for 300 s with no update, from the
  packages `base` and `kernel`;
- `scheduler-slice`, `scheduler-run`: 2 and 20 scheduler cycles;
- `kernel-slice`, `kernel-run`: 2 and 20 kernel cycles.

Paths come from the environment at run time (`run_point.sh` sets them):
`E3_WORK` holds the packages (`packages.py`) and the deployment's caches,
`E3_STATE` is the point's fresh state directory, `E3_PROMPTS` the prompt rows.
The profile's root is the repository, where the binaries and `cycle.py` lie.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: The shared work tree of the case studies on the cluster's file system.
DEV = "/workspace/dev/uniserve-v1"
WORK = "${E3_WORK:-" + DEV + "/target/agents/cases/updates}"
PROMPTS = "${E3_PROMPTS:-" + DEV + "/artifacts/cases/prompts/fixed-512.jsonl}"
HF_HUB_CACHE = DEV + "/target/agents/u8/hf-cache-ac981e"
EVOSERVE = "target/release/evoserve"
PORT = 18797

#: The first cycle's start after the load's, and the steady serving between
#: two cycles, in seconds (protocol.md section 3).
FIRST_AT_S = 30.0
SETTLE_S = 15.0

#: The serving held between a cycle's switch and its rollback, in seconds.
HOLD_S = 10.0

#: The control runs' length, in seconds.
CONTROL_S = 300.0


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
        # Ready once the client API serves. With `ready_fd` the harness
        # would subscribe to the store's events and poll them once a
        # second, which reads every span ring each time (protocol.md,
        # section 3); cycle.py reads the store itself.
        'ready_path = "/health"',
        f"command = {toml([EVOSERVE, 'serve', f'{WORK}/packages/{package}'])}",
        "",
        f"[servers.{name}.environment]",
        'CUDA_DEVICE_ORDER = "PCI_BUS_ID"',
        'CUDA_VISIBLE_DEVICES = "${CUDA_VISIBLE_DEVICES:-0}"',
        f'HF_HUB_CACHE = "{HF_HUB_CACHE}"',
        'HF_HUB_OFFLINE = "1"',
        f'XDG_CACHE_HOME = "{WORK}/cache"',
        'XDG_STATE_HOME = "${E3_STATE}"',
        'MAX_JOBS = "8"',
        'CARGO_BUILD_JOBS = "16"',
        "",
    ]


def point(
    name: str, server_name: str, duration_s: float, changes: list[list[str]]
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
        "max_concurrency = 64",
        "warmup_requests = 1",
        "seed = 42",
        f"duration_s = {duration_s}",
        f"settle_s = {SETTLE_S if changes else 0.0}",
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
        'experiment = "E3 hot updates"',
        'protocol = "tools/cases/updates/protocol.md"',
        "",
    ]
    for change in changes:
        lines += [f"[[benchmarks.{name}.changes]]", *change, ""]
    return lines


def cycles(kind: str, count: int) -> list[list[str]]:
    """`count` cycles of `kind`, each a `command` change run after the one
    before it ended.
    """  # noqa: D205
    command = [
        "python3",
        "tools/cases/updates/cycle.py",
        "--kind",
        kind,
        "--evoserve",
        EVOSERVE,
        "--hold-s",
        str(HOLD_S),
    ]
    if kind == "scheduler":
        command += [
            "--to",
            f"{WORK}/packages/schedule",
            "--back",
            f"{WORK}/packages/base",
        ]
    else:
        command += ["--to", f"{WORK}/packages/kernel"]

    changes = []
    for index in range(1, count + 1):
        timing = (
            [f"at_s = {FIRST_AT_S}"]
            if index == 1
            else [f'after = "{kind}-{index - 1:02d}"', f"delay_s = {SETTLE_S}"]
        )
        stated = [f'name = "{kind}-{index:02d}"', *timing]
        stated.append(f"command = {toml(command)}")
        if kind == "kernel":
            # Requests that meet the trial may have run on the kernel package.
            stated.append('trial_configuration = "kernel"')
        changes.append(stated)
    return changes


def main() -> None:
    lines = [
        "# The hot-update experiment's points",
        "# (tools/cases/updates/protocol.md), written by profiles.py.",
        'root = "../../.."',
        "",
        *server("base", "base"),
        *server("kernel", "kernel"),
        *point("control-base", "base", CONTROL_S, []),
        *point("control-kernel", "kernel", CONTROL_S, []),
        *point("scheduler-slice", "base", FIRST_AT_S, cycles("scheduler", 2)),
        *point("scheduler-run", "base", FIRST_AT_S, cycles("scheduler", 20)),
        *point("kernel-slice", "base", FIRST_AT_S, cycles("kernel", 2)),
        *point("kernel-run", "base", FIRST_AT_S, cycles("kernel", 20)),
    ]
    (HERE / "profiles.toml").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
