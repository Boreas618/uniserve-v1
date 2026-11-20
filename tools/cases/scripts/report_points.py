"""A table of measurement points from their bundles' summary.json.

Throughput, time to first token, time per output token and inter-token
latency, and the validation. Usage: report_points.py BUNDLE... > table.md
"""

import json
import sys
from pathlib import Path


def number(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def main():
    print(
        "| Point | Requests ok | Valid | Output tok/s | Requests/s | TTFT p50 "
        "(ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | ITL p99 (ms) "
        "| E2E p50 (ms) |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for bundle in sys.argv[1:]:
        path = Path(bundle) / "summary.json"
        if not path.exists():
            print(f"| {Path(bundle).name} | no summary | | | | | | | | | |")
            continue
        s = json.loads(path.read_text())
        m = s.get("metrics", {})

        def get(key, q, m=m):
            return (m.get(key) or {}).get(q)

        print(
            f"| {Path(bundle).name} | "
            f"{s.get('ok_count')}/{s.get('request_count')} | "
            f"{s.get('validation', {}).get('valid')} "
            f"| {number(m.get('output_throughput'))} | "
            f"{number(m.get('request_throughput'), 2)} "
            f"| {number(get('ttft_ms', 'p50'))} | "
            f"{number(get('ttft_ms', 'p99'))} | "
            f"{number(get('tpot_ms', 'p50'), 2)} "
            f"| {number(get('tpot_ms', 'p99'), 2)} | "
            f"{number(get('itl_ms', 'p99'), 2)} | "
            f"{number(get('e2e_latency_ms', 'p50'))} |"
        )


if __name__ == "__main__":
    main()
