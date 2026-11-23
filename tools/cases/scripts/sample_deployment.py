"""Samples a serving EvoServe deployment and its host once a second.

`python3 sample_deployment.py URL MARKER OUT` appends one JSON line per second
to `OUT` until it receives SIGTERM or SIGINT:

- `t`: the sample's Unix time, in seconds;
- `m`: every `evoserve_` sample of the deployment's Prometheus exposition at
  `URL` (its `/metrics`), keyed by the sample's name and labels as the
  exposition writes them, histogram buckets left out; absent when the scrape
  failed (the deployment not up yet, or gone);
- `gpus`: per GPU index, the device memory in use in MiB and the process ids
  that hold a context on it (`nvidia-smi`);
- `processes`: the process ids and command lines of every process whose
  environment holds `MARKER` (the deployment's own state directory), so that
  the processes a deployment leaves behind are counted.

It observes only: nothing reads its output while a load runs, and a scrape
reads the exposition the daemon already serves, adding no work to a
scheduler or a device.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

INTERVAL_S = 1.0


def metrics(url: str) -> dict[str, float] | None:
    """The `evoserve_` samples of the exposition at `url`, or `None`."""
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            text = response.read().decode()
    except OSError:
        return None
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("evoserve_"):
            continue
        key, _, value = line.rpartition(" ")
        if key.split("{", 1)[0].endswith("_bucket"):
            continue
        try:
            values[key] = float(value)
        except ValueError:
            continue
    return values


def gpus() -> dict[str, dict]:
    """Per GPU index, its memory in use (MiB) and the pids on it."""
    devices: dict[str, dict] = {}
    by_uuid: dict[str, str] = {}
    try:
        listing = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        for line in listing.splitlines():
            index, uuid, used = (part.strip() for part in line.split(","))
            devices[index] = {"used_mib": float(used), "pids": []}
            by_uuid[uuid] = index
        apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        for line in apps.splitlines():
            uuid, pid = (part.strip() for part in line.split(","))
            if uuid in by_uuid:
                devices[by_uuid[uuid]]["pids"].append(int(pid))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return devices


def processes(marker: str) -> list[dict]:
    """The processes whose environment holds `marker`."""
    found = []
    # The sampler and the shell that started it may carry the marker themselves.
    own = {os.getpid(), os.getppid()}
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) in own:
            continue
        try:
            with open(f"/proc/{entry}/environ", "rb") as environ:
                if marker.encode() not in environ.read():
                    continue
            with open(f"/proc/{entry}/cmdline", "rb") as cmdline:
                command = cmdline.read().replace(b"\0", b" ").decode().strip()
        except OSError:
            continue
        found.append({"pid": int(entry), "cmd": command[:200]})
    return found


def main() -> None:
    url, marker, out = sys.argv[1], sys.argv[2], sys.argv[3]
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with open(out, "a") as file:
        while running:
            began = time.time()
            sample: dict = {"t": began}
            scraped = metrics(url)
            if scraped is not None:
                sample["m"] = scraped
            sample["gpus"] = gpus()
            sample["processes"] = processes(marker)
            file.write(json.dumps(sample) + "\n")
            file.flush()
            time.sleep(max(0.0, INTERVAL_S - (time.time() - began)))


if __name__ == "__main__":
    main()
