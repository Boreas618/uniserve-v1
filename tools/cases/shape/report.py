"""Case 2's UniServe evidence from the bundles of its points.

Usage: report.py BUNDLE... > tables.md

Each bundle is a run of `uniserve-eval run` under
artifacts/cases/shape/protocol-2.md, checked by `uniserve-eval check-case
--ttft-ms 2000 --tpot-ms 50` (its `case.json`). For every bundle it states:

- per mix interval: goodput, the requests on target of those submitted, and
  the prefill groups pd-schedule held, from its gauge `prefill_groups` in the
  store's rows the run kept (`stats.jsonl`): the mean over the interval and
  the least and greatest reading (pass item 2);
- per change the run applied: its window, and the prompt tokens served from
  cache in the 300 s before its start and the 300 s after its end, by the
  requests' usage (`usage.prompt_tokens_details.cached_tokens`) and by the
  schedulers' counters per tier: the device's (hit tokens less the host's)
  and the host's, each over the prompt tokens the schedulers queried (pass
  item 4);
- the handoffs: imports and failed imports, and the requests that reported
  their whole prompt less at most its last token as cached (pass item 5).
"""

import json
import sys
from pathlib import Path

# The span around each change over which reuse is reported, in seconds.
SPAN_S = 300.0

QUERIED = "uniserve_prefix_cache_queried_tokens_total"
HIT = "uniserve_prefix_cache_hit_tokens_total"
HOST_HIT = "uniserve_prefix_cache_host_hit_tokens_total"
IMPORTS = "uniserve_request_imports_total"
FAILED_IMPORTS = "uniserve_request_import_failures_total"
GAUGE = "prefill_groups"


def load_start(bundle):
    """The load's start on the hosts' clock, in seconds since the epoch."""
    timeline = json.loads((bundle / "timeline.json").read_text())
    return timeline["clock_offset"] + timeline["load_start"]


def rows(bundle):
    """The store's counter and gauge rows, each at its second of the load."""
    path = bundle / "stats.jsonl"
    if not path.exists():
        return []
    start = load_start(bundle)
    kept = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        row["at"] = row["time"] / 1e9 - start
        kept.append(row)
    return kept


def requests(bundle):
    """The measured requests' records."""
    lines = (bundle / "requests.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def total(kept, name, start, end):
    """A counter's increase over the load's seconds [start, end)."""
    return sum(
        row["value"]
        for row in kept
        if row["name"] == name and start <= row["at"] < end
    )


def gauge(kept, name, start, end):
    """A gauge's mean, least and greatest reading in [start, end)."""
    readings = [
        row["value"]
        for row in kept
        if row["name"] == name and start <= row["at"] < end
    ]
    if not readings:
        return None
    return sum(readings) / len(readings), min(readings), max(readings)


def cached(records, start, end):
    """Cached and prompt tokens of the requests submitted in [start, end)."""
    selected = [
        r for r in records if start <= (r.get("scheduled_time") or 0.0) < end
    ]
    prompt = sum(r.get("prompt_len") or 0 for r in selected)
    hits = sum(r.get("cached_prompt_tokens") or 0 for r in selected)
    return hits, prompt, len(selected)


def ratio(part, whole):
    return f"{100.0 * part / whole:.1f} %" if whole else "-"


def intervals_table(bundle, case, kept):
    lines = [
        f"### {bundle.name}",
        "",
        "| Interval | Mix | Start (s) | End (s) | Goodput (req/s) "
        "| On target / submitted | Prefill groups: mean (least to greatest) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for index, mix in enumerate(case["mixes"]):
        held = gauge(kept, GAUGE, mix["start_s"], mix["end_s"])
        groups = (
            f"{held[0]:.2f} ({held[1]:.0f} to {held[2]:.0f})" if held else "-"
        )
        lines.append(
            f"| {index + 1} | `{mix['name']}` | {mix['start_s']:.1f} "
            f"| {mix['end_s']:.1f} | {mix.get('goodput_rps') or 0:.2f} "
            f"| {mix.get('on_target', 0)} / {mix['submitted']} | {groups} |"
        )
    run = case["run_measures"]
    lines.append(
        f"| run | | {run['start_s']:.1f} | {run['end_s']:.1f} "
        f"| {run.get('goodput_rps') or 0:.2f} "
        f"| {run.get('on_target', 0)} / {run['submitted']} | |"
    )
    return lines


def changes_table(case, kept, records):
    changes = case.get("changes") or []
    if not changes:
        return []
    lines = [
        "",
        "| Change | Window (s) | Cached by usage, before / after "
        "| Device tier, before / after | Host tier, before / after |",
        "| --- | --- | --- | --- | --- |",
    ]
    for change in changes:
        start, end = change["start_s"], change["end_s"]
        spans = ((start - SPAN_S, start), (end, end + SPAN_S))
        cells = []
        tiers = []
        for span in spans:
            hits, prompt, count = cached(records, *span)
            cells.append(f"{ratio(hits, prompt)} of {prompt} ({count})")
            queried = total(kept, QUERIED, *span)
            host = total(kept, HOST_HIT, *span)
            device = total(kept, HIT, *span) - host
            tiers.append((ratio(device, queried), ratio(host, queried)))
        lines.append(
            f"| `{change['name']}` | {start:.1f} to {end:.1f} "
            f"| {cells[0]} / {cells[1]} | {tiers[0][0]} / {tiers[1][0]} "
            f"| {tiers[0][1]} / {tiers[1][1]} |"
        )
    return lines


def handoffs(kept, records):
    everything = (float("-inf"), float("inf"))
    imports = total(kept, IMPORTS, *everything)
    failed = total(kept, FAILED_IMPORTS, *everything)
    whole = [
        r
        for r in records
        if r.get("success")
        and (r.get("cached_prompt_tokens") or 0)
        >= (r.get("prompt_len") or 0) - 1
    ]
    return [
        "",
        f"- Imports {imports:.0f}, failed {failed:.0f}; requests that "
        "reported their whole prompt less at most its last token as cached: "
        f"{len(whole)} of {len(records)}.",
    ]


def main():
    out = []
    for bundle in map(Path, sys.argv[1:]):
        case_path = bundle / "case.json"
        if not case_path.exists():
            continue
        case = json.loads(case_path.read_text())
        kept = rows(bundle)
        records = requests(bundle)
        out += intervals_table(bundle, case, kept)
        out += changes_table(case, kept, records)
        out += handoffs(kept, records)
        out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
