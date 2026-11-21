"""Case 1's baseline table: each restart's window, beside its measures.

Each window of scripts/restartable.py with the parts of its down time read from
the server's log, beside the measures `evoserve-eval check-case` computed for
the window. Usage: report_restarts.py BUNDLE STATE > restarts.md
"""

import json
import re
import sys
from pathlib import Path

PATTERNS = {
    # vLLM 0.34.0
    "weights_s": [
        r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds",
        r"Load weight end\. elapsed=([\d.]+) s",
    ],
    "compile_s": [
        r"torch\.compile takes ([\d.]+) s in total",
        r"Compiling a graph for .* takes ([\d.]+) s",
    ],
    "graphs_s": [
        r"Graph capturing finished in ([\d.]+) secs",
        r"CUDA graph end\. (?:bs=\[[^\]]*\], )?elapsed=([\d.]+) s",
    ],
    "engine_init_s": [
        r"init engine \(profile, create kv cache, warmup model\) took "
        r"([\d.]+) s"
    ],
}


def parts(log):
    text = Path(log).read_text(errors="replace") if Path(log).exists() else ""
    found = {}
    for key, patterns in PATTERNS.items():
        for pattern in patterns:
            values = [float(v) for v in re.findall(pattern, text)]
            if values:
                # SGLang captures several graphs (target and draft, prefill and
                # verify): their sum.
                found[key] = round(
                    sum(values)
                    if key in ("compile_s", "graphs_s")
                    else values[0],
                    1,
                )
                break
    return found


def main():
    bundle, state = Path(sys.argv[1]), Path(sys.argv[2])
    report = json.loads((bundle / "case.json").read_text())
    measures = {w["name"]: w for w in report["windows"]}
    windows = [
        json.loads(line)
        for line in (state / "windows.jsonl").read_text().splitlines()
        if line.strip()
    ]
    print(
        "| Restart | Down (s) | Stop (s) | Start to /health (s) | /health to "
        "first token (s) | Weights (s) | Compile (s) | Graphs (s) | Engine "
        "init (s) | Submitted in window | Of them failed, closed or truncated "
        "| In flight at stop | Of them cut | TTFT p50 / max (ms) | Longest "
        "gap (ms) |"
    )
    print(
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | "
        "--- | --- | --- | --- |"
    )
    for index, window in enumerate(windows):
        log = state / f"server-{index + 1:02d}.log"
        found = parts(log)
        m = measures.get(window["name"], {})
        if "error" in window:
            print(
                f"| {window['name']} | did not serve: {window['error']} | | "
                f"| | {found.get('weights_s', '-')} | | | | "
                f"{m.get('submitted', '-')} | "
                f"{m.get('failed_closed_or_truncated', '-')} | "
                f"{m.get('in_flight_at_start', '-')} | "
                f"{m.get('in_flight_cut', '-')} | | |"
            )
            continue
        print(
            f"| {window['name']} | {window['end'] - window['start']:.1f} | "
            f"{window['stopped_s']:.1f} "
            f"| {window['ready_s'] - window['started_s']:.1f} | "
            f"{window['first_token_s'] - window['ready_s']:.1f} "
            f"| {found.get('weights_s', '-')} | {found.get('compile_s', '-')} "
            f"| {found.get('graphs_s', '-')} "
            f"| {found.get('engine_init_s', '-')} | {m.get('submitted', '-')} "
            f"| {m.get('failed_closed_or_truncated', '-')} "
            f"| {m.get('in_flight_at_start', '-')} | "
            f"{m.get('in_flight_cut', '-')} | {m.get('ttft_p50_ms', 0):.0f} / "
            f"{m.get('ttft_max_ms', 0):.0f} "
            f"| {m.get('longest_gap_ms', 0):.0f} |"
        )


if __name__ == "__main__":
    main()
