"""Samples an EvoServe deployment's cost counters once a second.

`python3 sample_metrics.py URL OUT` appends one JSON line per scrape of `URL`
(the deployment's `/metrics`) to `OUT`: `{"t": <Unix seconds at the scrape's
start>, "m": {series: value}}`, a series being the exposition's key
(`name{label="value",...}`), for the counters protocol.md section 6 reads:
the ledger's and the boundary's cost counters, the device stream's busy and
idle time, the scheduler's per-phase batch times, and its call and batch
counts. A scrape that fails (the server not up yet, or gone) is skipped. It
runs until it receives SIGTERM or SIGINT. It observes only; nothing reads its
output while the load runs.
"""

from __future__ import annotations

import json
import signal
import sys
import time
import urllib.request

INTERVAL_S = 1.0

#: The metric names kept, by prefix.
PREFIXES = (
    "evoserve_ledger_",
    "evoserve_boundary_",
    "evoserve_stream_seconds_total",
    "evoserve_scheduler_domain_seconds_total",
    "evoserve_scheduler_domain_completed_batches_total",
    "evoserve_scheduler_domain_calls_total",
    "evoserve_batches_total",
)


def parse(text: str) -> dict[str, float]:
    """Read the kept series of a Prometheus text exposition, by key."""
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith(PREFIXES):
            continue
        if "}" in line:
            key, rest = line.rsplit("}", 1)
            key += "}"
        else:
            key, rest = line.split(None, 1)
        values[key] = float(rest.split()[0])
    return values


def main() -> None:
    """Scrape the URL named into the file named until stopped."""
    url, out = sys.argv[1], sys.argv[2]
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with open(out, "a") as file:
        while running:
            began = time.time()
            try:
                with urllib.request.urlopen(url, timeout=5) as response:
                    text = response.read().decode()
                sample = {"t": began, "m": parse(text)}
                file.write(json.dumps(sample, sort_keys=True) + "\n")
                file.flush()
            except OSError:
                pass
            time.sleep(max(0.0, INTERVAL_S - (time.time() - began)))


if __name__ == "__main__":
    main()
