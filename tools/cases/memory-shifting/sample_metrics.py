"""Samples an SGLang server's Prometheus metrics once a second.

`python3 sample_metrics.py URL OUT` appends one JSON line per scrape of
`URL` (a `/metrics` endpoint) to `OUT`: `{"t": <Unix seconds>, "load": <the
host's one-minute load average>, "m": {name: value}}`, every `sglang:` sample
summed over its label sets, histogram buckets left out. A scrape that fails
(the server not up yet, or gone) is skipped. It runs until it receives SIGTERM
or SIGINT. It observes only; nothing reads its output while the load runs.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
import urllib.request

INTERVAL_S = 1.0


def parse(text: str) -> dict[str, float]:
    """The `sglang:` samples of a Prometheus text exposition, by name."""
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("sglang:"):
            continue
        name, _, rest = line.partition("{")
        if rest:
            value = rest.rsplit("}", 1)[1].split()[0]
        else:
            name, value = line.split()[:2]
        if name.endswith("_bucket"):
            continue
        values[name] = values.get(name, 0.0) + float(value)
    return values


def main() -> None:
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
                sample = {
                    "t": began,
                    "load": os.getloadavg()[0],
                    "m": parse(text),
                }
                file.write(json.dumps(sample) + "\n")
                file.flush()
            except OSError:
                pass
            time.sleep(max(0.0, INTERVAL_S - (time.time() - began)))


if __name__ == "__main__":
    main()
