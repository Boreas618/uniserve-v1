"""Checks one SGLang point of the memory-shifting comparison; reads metrics.

`python3 report.py OUT POINT PROMPTS` reads the run under `OUT`
(`run_point.sh`'s directory: the bundle `POINT/`, `server-logs/POINT.log`,
`metrics.jsonl`) against the rows it served (`PROMPTS`, make_prompts.py's
file), writes `OUT/point.json` and prints it. It applies the protocol's
validity checks (tools/cases/memory-shifting/protocol.md section 7) that the
bundle and logs can show: the harness's validation, every request's prompt and
output token counts against its row, the measured rows, the logged arena bytes
and the agreement of the sampled window with the harness's. `valid` is their
conjunction; the GPU and process checks are read from host-start.txt and
host-end.txt by the operator.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ARENA_BYTES = 8_523_776_000

# The lines of SGLang's log this report reads (refs/sglang 505120f0c3:
# mem_cache/kv/memory/arena.py, mem_cache/kv/alloc/band.py,
# managers/scheduler.py, the server-argument dump).
ARENA = re.compile(r"KVArena ([a-zA-Z ]+): total_bytes=[\d.]+ GB \(=(\d+) B\)")
BAND = re.compile(
    r"Band\('(\w+)'\) ready: grow=(\w+),.*?num_pages=(\d+),.*?"
    r"entry_bytes=(\d+), entry_bytes_per_page=(\d+)"
)
LAZY = re.compile(r"\[lazy-stats (FINAL )?sub='(\w+)'.*?moves=(\d+) abs=(\d+)")
RETRACT = re.compile(r"Retract requests\. #retracted_reqs: (\d+)")
RUNNING = re.compile(r"Decode batch.*?#running-req: (\d+)")
ARGUMENTS = (
    "attention_backend",
    "prefill_attention_backend",
    "decode_attention_backend",
    "linear_attn_backend",
    "linear_attn_decode_backend",
    "linear_attn_prefill_backend",
    "mamba_backend",
    "moe_runner_backend",
    "mamba_ssm_dtype",
    "kv_cache_dtype",
    "dtype",
    "max_running_requests",
    "max_total_tokens",
    "max_mamba_cache_size",
)


def records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def server_log(path: Path) -> dict:
    """What the server log states of the arena, backends and memory events."""
    text = path.read_text(errors="replace")
    arena = [(kind, int(size)) for kind, size in ARENA.findall(text)]
    bands = {
        name: {
            "grow": grow,
            "num_pages": int(pages),
            "entry_bytes": int(entry),
            "entry_bytes_per_page": int(per_page),
        }
        for name, grow, pages, entry, per_page in BAND.findall(text)
    }

    # Cumulative counters: the final line of each sub-pool, else its last
    # periodic line.
    lazy: dict[str, dict] = {}
    for final, name, moves, absorbed in LAZY.findall(text):
        if name in lazy and lazy[name]["final"] and not final:
            continue
        lazy[name] = {
            "final": bool(final),
            "moves": int(moves),
            "absorbed": int(absorbed),
        }
    moved_bytes = sum(
        counters["moves"] * bands.get(name, {}).get("entry_bytes_per_page", 0)
        for name, counters in lazy.items()
    )

    # The resolved arguments, from the `server_args={...}` dictionary dump.
    arguments = {}
    for name in ARGUMENTS:
        found = re.findall(rf"'{name}': ('[^']*'|None|\d+|True|False)", text)
        if found:
            arguments[name] = found[0].strip("'")
    running = [int(count) for count in RUNNING.findall(text)]
    return {
        "arena": arena,
        "bands": bands,
        "lazy_stats": lazy,
        "lazy_moved_bytes": moved_bytes,
        "retract_lines": len(RETRACT.findall(text)),
        "retracted_reqs_logged": sum(map(int, RETRACT.findall(text))),
        "server_arguments": arguments,
        "max_running_requests_lines": sorted(
            set(re.findall(r"max_running_requests[=:] ?(\d+)", text))
        ),
        "decode_running": {
            "lines": len(running),
            "mean": sum(running) / len(running) if running else None,
            "max": max(running, default=None),
        },
        "errors": len(re.findall(r"Traceback|CUDA error|out of memory", text)),
    }


def sampled(path: Path, begin: float, end: float) -> dict:
    """The metrics samples over the window `[begin, end]` (Unix seconds).

    While the server receives the burst of requests its `/metrics` endpoint
    does not answer, so the first seconds of the window can lack samples
    (`uncovered_s`). Each sample holds until the next one, and the means are
    weighted by that time. SGLang updates its gauges when it logs a batch, so
    the last sample showing a request running follows the window's end by up
    to a few seconds (`last_running_s`, relative to `end`).
    """
    samples = records(path)

    def value(sample, name):
        return sample["m"].get(name, 0.0)

    window = [s for s in samples if begin <= s["t"] <= end]
    if not window:
        return {"samples": len(samples), "window_samples": 0}
    times = [s["t"] for s in window] + [end]
    holds = [later - earlier for earlier, later in zip(times, times[1:])]
    covered = sum(holds)

    def mean(name):
        return sum(value(s, name) * h for s, h in zip(window, holds)) / covered

    running = [
        s["t"] for s in samples if value(s, "sglang:num_running_reqs") >= 1
    ]
    busy = [s["t"] for s in samples if value(s, "sglang:num_queue_reqs") >= 2]
    counter = "sglang:num_retracted_requests_total"
    before = [s for s in samples if s["t"] < begin]
    retracted_before = value(before[-1], counter) if before else 0.0
    return {
        "samples": len(samples),
        "window_samples": len(window),
        "uncovered_s": window[0]["t"] - begin,
        "max_gap_s": max(holds[:-1], default=0.0),
        "first_queued_s": busy[0] - begin if busy else None,
        "last_running_s": running[-1] - end if running else None,
        "running_mean": mean("sglang:num_running_reqs"),
        "running_peak": max(
            value(s, "sglang:num_running_reqs") for s in window
        ),
        "queue_peak": max(value(s, "sglang:num_queue_reqs") for s in window),
        # The host's one-minute load average (144 CPUs on rank-3).
        "host_load_mean": (
            sum(s["load"] * h for s, h in zip(window, holds)) / covered
            if all("load" in s for s in window)
            else None
        ),
        "retracted_requests": value(samples[-1], counter) - retracted_before,
        "retracted_input_tokens": value(
            samples[-1], "sglang:num_retracted_input_tokens_total"
        ),
        "retracted_output_tokens": value(
            samples[-1], "sglang:num_retracted_output_tokens_total"
        ),
        "retracted_reqs_gauge_max": max(
            value(s, "sglang:num_retracted_reqs") for s in samples
        ),
    }


def main() -> None:
    out, point, prompts = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    bundle = out / point
    summary = json.loads((bundle / "summary.json").read_text())
    measured = records(bundle / "requests.jsonl")
    warmup = records(bundle / "warmup_requests.jsonl")
    rows = records(prompts)[: summary["workload"]["load"]["num_prompts"]]
    expected = {row["id"]: row["metadata"] for row in rows}

    ids = [record["example"]["id"] for record in measured]
    exact_prompt = all(
        record["prompt_len"] == expected[record["example"]["id"]]["prompt"]
        and record["prompt_len_source"] == "server_usage"
        for record in measured
    )
    exact_output = all(
        record["output_len"] == expected[record["example"]["id"]]["output"]
        and record["finish_reason"] == "length"
        for record in measured
    )
    log = server_log(out / "server-logs" / f"{point}.log")
    # The window on the wall clock: the harness's run clock starts just after
    # `started_at` (it first loads and writes the rows), so the window lies
    # at most that loading time later than these bounds.
    started = json.loads((bundle / "run.json").read_text())["started_at"]
    begin = started + min(r["client_send_time"] for r in measured)
    end = started + max(r["final_event_time"] for r in measured)
    samples = sampled(out / "metrics.jsonl", begin, end)
    metrics = summary["metrics"]
    arena = [size for _, size in log["arena"]]
    window_agrees = (
        samples.get("last_running_s") is not None
        and abs(samples["last_running_s"]) <= 3.0
        and samples.get("first_queued_s") is not None
        and samples["first_queued_s"] >= -3.0
    )

    checks = {
        "harness_validation": summary["validation"]["valid"],
        "prompt_tokens_equal_rows": exact_prompt,
        "completion_tokens_equal_rows": exact_output,
        "rows_measured_once": sorted(ids) == sorted(expected)
        and len(ids) == len(expected),
        "one_warmup_request": len(warmup) == 1,
        "arena_bytes": bool(arena) and all(a == ARENA_BYTES for a in arena),
        "sampled_window_agrees": window_agrees,
        "no_server_errors": log["errors"] == 0,
    }
    report = {
        "point": point,
        "valid": all(checks.values()),
        "checks": checks,
        "elapsed_s": summary["elapsed_s"],
        "requests": len(measured),
        "output_throughput": metrics["output_throughput"],
        "total_throughput": metrics["total_throughput"],
        "request_throughput": metrics["request_throughput"],
        "input_throughput": metrics["input_throughput"],
        "total_input_tokens": metrics["total_input_tokens"],
        "total_output_tokens": metrics["total_output_tokens"],
        "mean_ttft_ms": metrics["mean_ttft_ms"],
        "mean_tpot_ms": metrics["mean_tpot_ms"],
        "concurrency": metrics["concurrency"],
        "sampled": samples,
        "server_log": log,
    }
    (out / "point.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
