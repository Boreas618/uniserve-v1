"""Case 2's static-split table: goodput per point and mix interval.

Goodput and throughput from `uniserve-eval check-case` (run with --ttft-ms 2000
--tpot-ms 50), and per mix the split of the highest goodput. Usage:
report_shape.py BUNDLE... > splits.md
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    rows = []
    best = defaultdict(lambda: (None, -1.0))
    for bundle in map(Path, sys.argv[1:]):
        path = bundle / "case.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        summary = json.loads((bundle / "summary.json").read_text())
        by_mix = defaultdict(list)
        for mix in report["mixes"]:
            by_mix[mix["name"]].append(mix)
        cells = []
        for name in ("prompts", "generations"):
            intervals = by_mix.get(name, [])
            goodput = sum(m.get("goodput_rps") or 0 for m in intervals) / max(
                len(intervals), 1
            )
            submitted = sum(m["submitted"] for m in intervals)
            on_target = sum(m.get("on_target", 0) for m in intervals)
            cells.append(f"{goodput:.2f} ({on_target}/{submitted})")
            if goodput > best[name][1]:
                best[name] = (bundle.name, goodput)
        items = report["items"]
        failed = sum(
            items[k]["count"]
            for k in (
                "no_failed_request",
                "no_closed_connection",
                "no_truncated_request",
            )
        )
        rows.append(
            f"| {bundle.name} | {cells[0]} | {cells[1]} | "
            f"{report['run_measures'].get('goodput_rps', 0):.2f} "
            f"| {summary['metrics'].get('output_throughput', 0):.0f} | "
            f"{failed} |"
        )
    print(
        "| Point | Goodput in `prompts` intervals (req/s, on target / "
        "submitted) | Goodput in `generations` intervals | Goodput over the "
        "run | Output tok/s | Failed, closed or truncated |"
    )
    print("| --- | --- | --- | --- | --- | --- |")
    print("\n".join(rows))
    print()
    for name, (point, goodput) in best.items():
        print(
            f"- Highest goodput in the `{name}` intervals: {point} "
            f"({goodput:.2f} req/s)."
        )


if __name__ == "__main__":
    main()
