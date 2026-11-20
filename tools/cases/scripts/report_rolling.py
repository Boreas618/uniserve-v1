"""Case 3's baseline table: per change, what its rolling restart cost.

The rolling restart's length, the spare capacity it needed and the streams it
cut, from the replicas' windows (scripts/rolling.py) and `uniserve-eval check-
case`'s window measures; the requests nginx sent to another replica from its
upstreams log. Usage: report_rolling.py BUNDLE STATE > rolling.md
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

REPLICAS = 4  # the serving replicas, one GPU each, outside a change


def main():
    bundle, state = Path(sys.argv[1]), Path(sys.argv[2])
    report = json.loads((bundle / "case.json").read_text())
    measures = {w["name"]: w for w in report["windows"]}
    windows = [
        json.loads(line)
        for line in (state / "windows.jsonl").read_text().splitlines()
        if line.strip()
    ]
    by_change = defaultdict(list)
    for window in windows:
        by_change[window["name"].split("/")[0]].append(window)

    # Requests nginx answered from more than one upstream address: retried on
    # another replica.
    retried = 0
    log = state / "nginx-upstreams.log"
    if log.exists():
        for line in log.read_text().splitlines():
            parts = line.split(" ")
            if len(parts) >= 3 and "," in parts[2]:
                retried += 1

    print(
        "| Change | Restarts | Rolling restart (s) | Out of service (GPU-s) | "
        "Share of capacity out (time-weighted) | Longest replica window (s) | "
        "In flight cut | Submitted and failed | TTFT max in windows (ms) | "
        "Longest gap (ms) |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for change, items in by_change.items():
        start = min(w["start"] for w in items)
        end = max(w["end"] for w in items)
        gpu_s = sum(
            w.get("out_of_service_gpus", 1) * (w["end"] - w["start"])
            for w in items
        )
        cut = sum(
            measures.get(w["name"], {}).get("in_flight_cut", 0) for w in items
        )
        failed = sum(
            measures.get(w["name"], {}).get("failed_closed_or_truncated", 0)
            for w in items
        )
        ttft = max(
            measures.get(w["name"], {}).get("ttft_max_ms", 0) for w in items
        )
        gap = max(
            measures.get(w["name"], {}).get("longest_gap_ms", 0) for w in items
        )
        share = gpu_s / (REPLICAS * (end - start)) if end > start else 0
        print(
            f"| {change} | {len(items)} | {end - start:.1f} | {gpu_s:.0f} | "
            f"{share:.0%} "
            f"| {max(w['end'] - w['start'] for w in items):.1f} | {cut} | "
            f"{failed} | {ttft:.0f} | {gap:.0f} |"
        )
    print()
    print(
        f"Requests nginx sent to a second replica after the first failed "
        f"before answering: {retried}."
    )


if __name__ == "__main__":
    main()
