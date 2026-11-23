"""Writes profiles.toml: the composition experiment's points for `evoserve-eval`.

`python3 profiles.py [--capacity REQ_PER_S]` writes `profiles.toml` beside this
script (protocol.md):

- `alone`, `calibration` (server `single`, suite `calibration`): each
  tenant's rows one at a time, and a closed loop of `CALIBRATION_STREAMS`
  streams over the rows, whose request throughput is the capacity;
- `slice-<config>`: `SLICE_PROMPTS` rows at `SLICE_RATE`, a probe of the setup;
- `<config>-low`, `<config>-high` (suite `<config>-rates`): every row once at
  `LOW` and `HIGH` of the capacity, Poisson arrivals; only with `--capacity`.

`<config>` is `single`, `role` or `tenant`, the package of `packages.py` the
server serves. Paths come from the environment at run time (`run_point.sh`
sets them): `E4_WORK` holds the packages and the deployment's caches,
`E4_STATE` is the run's fresh state directory, `E4_ROWS` the rows' directory,
`E4_BIN` the directory of the binaries under test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

DEV = "/workspace/dev/uniserve-v1"
WORK = "${E4_WORK:-" + DEV + "/target/agents/e4e5/composition}"
ROWS = "${E4_ROWS:-" + DEV + "/artifacts/cases/prompts/composition}"
EVOSERVE = "${E4_BIN}/evoserve"
PORT = 18811

#: The deployment's caches (its compile environment and modules, the module
#: builds), on the serving host's own disk: the shared file system refuses
#: the compile environment's large files.
CACHE = "/var/tmp/evoserve-e4e5"

CONFIGS = ("single", "role", "tenant")

#: The calibration's closed loop: as many streams as both replicas run
#: requests (`max_running_requests` = 128 each).
CALIBRATION_STREAMS = 256

#: The open-loop rates, as fractions of the capacity.
LOW = 0.35
HIGH = 0.70

#: The slice: a short open loop at a rate well within any capacity.
SLICE_PROMPTS = 200
SLICE_RATE = 5.0

#: Rows: every row of the tenants' file once per measured point.
ROWS_COUNT = 2400
ALONE_COUNT = 16


def toml(value: object) -> str:
    """A TOML value: JSON's spelling of strings, numbers, booleans and arrays
    is TOML's.
    """  # noqa: D205
    return json.dumps(value)


def server(config: str) -> list[str]:
    return [
        f"[servers.{config}]",
        'host = "127.0.0.1"',
        f"port = {PORT}",
        'ready_path = "/health"',
        f"command = {toml([EVOSERVE, 'serve', f'{WORK}/packages/{config}'])}",
        "",
        f"[servers.{config}.environment]",
        'CUDA_DEVICE_ORDER = "PCI_BUS_ID"',
        'CUDA_VISIBLE_DEVICES = "${CUDA_VISIBLE_DEVICES:-0,1}"',
        'HF_HUB_OFFLINE = "1"',
        f'XDG_CACHE_HOME = "{CACHE}/cache"',
        'XDG_STATE_HOME = "${E4_STATE}"',
        'MAX_JOBS = "8"',
        'CARGO_BUILD_JOBS = "16"',
        "",
    ]


def point(
    name: str,
    config: str,
    rows: str,
    num_prompts: int,
    rate: float | None,
    streams: int | None,
    warmup: int,
) -> list[str]:
    """One point: `num_prompts` rows of `rows` in file order, Poisson at
    `rate`, or a closed loop of `streams` streams when `rate` is `None`.
    """  # noqa: D205
    load = [
        f"num_prompts = {num_prompts}",
        f"request_rate = {'inf' if rate is None else rate}",
        f"warmup_requests = {warmup}",
        "seed = 42",
        "request_timeout_s = 3600.0",
    ]
    if streams is not None:
        load.append(f"max_concurrency = {streams}")
    return [
        f"[benchmarks.{name}]",
        f'server = "{config}"',
        'task = "text"',
        'model = "Qwen3.6-35B-A3B"',
        'dataset = "jsonl"',
        f'dataset_path = "{ROWS}/{rows}"',
        "",
        f"[benchmarks.{name}.load]",
        *load,
        "",
        f"[benchmarks.{name}.sampling]",
        "temperature = 0.0",
        "top_p = 1.0",
        "sampling_seed = 42",
        "ignore_eos = true",
        "stream = true",
        "",
        f"[benchmarks.{name}.metrics]",
        'output_throughput = "higher"',
        "",
        f"[benchmarks.{name}.provenance]",
        'experiment = "E4 composition"',
        'protocol = "tools/cases/composition/protocol.md"',
        "",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--capacity",
        type=float,
        help="the calibration's request throughput, requests per second",
    )
    args = parser.parse_args()

    lines = [
        "# The composition experiment's points",
        "# (tools/cases/composition/protocol.md), written by profiles.py.",
        'root = "../../.."',
        "",
    ]
    for config in CONFIGS:
        lines += server(config)
    lines += point("alone", "single", "alone.jsonl", ALONE_COUNT, None, 1, 1)
    lines += point(
        "calibration",
        "single",
        "tenants.jsonl",
        ROWS_COUNT,
        None,
        CALIBRATION_STREAMS,
        8,
    )
    for config in CONFIGS:
        lines += point(
            f"slice-{config}",
            config,
            "tenants.jsonl",
            SLICE_PROMPTS,
            SLICE_RATE,
            None,
            8,
        )
    suites = {"calibration": ["alone", "calibration"]}
    if args.capacity is not None:
        rates = {
            "low": round(LOW * args.capacity, 1),
            "high": round(HIGH * args.capacity, 1),
        }
        for config in CONFIGS:
            for level, rate in rates.items():
                lines += point(
                    f"{config}-{level}",
                    config,
                    "tenants.jsonl",
                    ROWS_COUNT,
                    rate,
                    None,
                    8,
                )
            suites[f"{config}-rates"] = [f"{config}-low", f"{config}-high"]
    lines += ["[suites]"]
    lines += [
        f"{name} = {{ points = {toml(points)} }}"
        for name, points in suites.items()
    ]
    (HERE / "profiles.toml").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
