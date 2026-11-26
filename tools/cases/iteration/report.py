"""Summarizes a case 1 run against all five pass items of protocol.md.

Usage:
    python3 report.py <bundle> [--artifacts-dir <dir>] > report.md

Reads:
- `<bundle>/case.json`: `evoserve-eval check-case` output against
  `controls/chat-tools-bf16` (pass item 1);
- `<bundle>/timeline.json` and `<bundle>/server-logs/*.log`: update events and
  per-generation phase timestamps dividing edit-to-serving time into build,
  compile, capture, comparison, and switch (pass item 2);
- `<bundle>/stats.jsonl` (and `<bundle>/requests.jsonl` cross-check): 60-second
  windowed mean of `inter_token_latency_seconds` from the `latency` probe,
  attributed by revision, testing pass item 3's improvement criterion (mean of
  the 5 windows after switch < min of the 5 windows before edit - spread of
  those 5 windows);
- `<artifacts>/operator/wrong-*.json`: verdicts of operator wrong changes (a),
  (b), (c) and verification that none serves at run end (pass item 4);
- `<artifacts>/harness/`: Qwen Code stream-json transcripts and OpenAI API logs
  verifying zero failed, closed, or truncated harness requests (pass item 5).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import env  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = env.ROOT
CASES_WORK = env.cases_work()

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z)\s+")
GEN_RE = re.compile(r"generation[=:\s]+(\d+)")


def strip_ansi(line: str) -> str:
    return ANSI_RE.sub("", line)


def parse_iso_utc(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def parse_server_logs(
    bundle: Path, wall_start: float
) -> dict[int, dict[str, float]]:
    """Extracts per-generation build/compile/capture/compare/switch times."""
    phases: dict[int, dict[str, float]] = {}
    logs_dir = bundle / "server-logs"
    if not logs_dir.is_dir():
        return phases
    for log_file in sorted(logs_dir.glob("*.log")):
        for raw in log_file.read_text(errors="replace").splitlines():
            line = strip_ansi(raw)
            m_ts = TS_RE.match(line)
            if not m_ts:
                continue
            at_s = parse_iso_utc(m_ts.group(1)) - wall_start
            m_gen = GEN_RE.search(line)
            if not m_gen:
                continue
            gen = int(m_gen.group(1))
            rec = phases.setdefault(gen, {})
            if "command=Prepare" in line or "preparing generation" in line:
                rec.setdefault("prepare_start", at_s)
            if (
                "module built" in line
                or "built the deployment's module" in line
            ):
                rec.setdefault("build_end", at_s)
            if (
                "found the modules in the compile cache" in line
                or "compiled module" in line
            ):
                rec["compile_end"] = at_s
            if "buckets were passed to the capture thread" in line:
                rec.setdefault("capture_start", at_s)
            if "a bucket was captured beside the serving graphs" in line:
                rec["capture_end"] = at_s
            if (
                "the shadow sandbox computed the generation's probe steps"
                in line
            ):
                rec.setdefault("compare_start", at_s)
                rec["compare_end"] = at_s
            if "report=Some(Prepared(" in line:
                rec.setdefault("prepared", at_s)
            if "command=Switch" in line:
                rec.setdefault("switch_start", at_s)
            if "report=Some(Switched(" in line:
                rec.setdefault("switch_end", at_s)
    return phases


def parse_update_events(timeline: dict) -> list[dict]:
    """Groups timeline `source=update` events into sequential update records."""
    updates: list[dict] = []
    current: dict | None = None
    for ev in timeline.get("events", []):
        labels = ev.get("labels") or {}
        if ev.get("kind") != "log" or labels.get("source") != "update":
            continue
        at_s = ev.get("at_s")
        fields = ev.get("fields") or {}
        phase = fields.get("phase")
        if not phase or at_s is None:
            continue
        if phase == "preparing" or current is None:
            current = {
                "phases": {},
                "revision": fields.get("revision"),
                "generation": fields.get("generation"),
                "switch_ms": None,
                "final": phase,
                "reason": fields.get("reason"),
            }
            updates.append(current)
        current["phases"].setdefault(phase, float(at_s))
        current["final"] = phase
        if fields.get("revision") is not None:
            current["revision"] = fields["revision"]
        if fields.get("generation") is not None:
            current["generation"] = fields["generation"]
        if fields.get("reason"):
            current["reason"] = fields["reason"]
        for key in ("switch_ms", "pause_ms"):
            if key in fields:
                try:
                    val = float(fields[key])
                    prev = current["switch_ms"]
                    current["switch_ms"] = (
                        val if prev is None else max(prev, val)
                    )
                except (TypeError, ValueError):
                    pass
    return updates


def parse_harness_edits(harness_dir: Path, wall_start: float) -> list[dict]:
    """Reads file-edit timestamps from Qwen Code stream-json session logs."""
    edits: list[dict] = []
    if not harness_dir.is_dir():
        return edits
    for session_file in sorted(harness_dir.glob("session-*.jsonl")):
        for line in session_file.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = obj.get("timestamp") or obj.get("ts")
            if isinstance(ts, str):
                try:
                    ts = parse_iso_utc(ts)
                except ValueError:
                    ts = None
            tool = str(obj.get("tool_name") or obj.get("name") or "").lower()
            if (
                any(k in tool for k in ("edit", "write", "replace", "patch"))
                and ts is not None
            ):
                edits.append({"at_s": float(ts) - wall_start, "tool": tool})
    return sorted(edits, key=lambda e: e["at_s"])


def parse_harness_requests(harness_dir: Path) -> dict:
    """Checks Qwen Code OpenAI logs for failures, closed streams, truncation."""
    stats = {
        "total": 0,
        "failed": 0,
        "closed": 0,
        "truncated": 0,
        "examples": [],
    }
    logs_dir = harness_dir / "openai-logs"
    if not logs_dir.is_dir():
        return stats
    for path in sorted(logs_dir.glob("*.json*")):
        text = path.read_text(errors="replace").strip()
        if not text:
            continue
        records = []
        try:
            parsed = json.loads(text)
            records = parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        for rec in records:
            if not isinstance(rec, dict):
                continue
            stats["total"] += 1
            err = rec.get("error")
            resp = rec.get("response") or {}
            status = resp.get("status") or rec.get("status_code")
            if err:
                err_s = str(err).lower()
                if any(
                    k in err_s
                    for k in ("closed", "reset", "eof", "socket", "aborted")
                ):
                    stats["closed"] += 1
                else:
                    stats["failed"] += 1
                if len(stats["examples"]) < 5:
                    stats["examples"].append(f"{path.name}: {err}")
                continue
            if isinstance(status, int) and status >= 400:
                stats["failed"] += 1
                if len(stats["examples"]) < 5:
                    stats["examples"].append(f"{path.name}: HTTP {status}")
                continue
            choices = resp.get("choices") if isinstance(resp, dict) else None
            if isinstance(choices, list) and choices:
                finish = choices[0].get("finish_reason")
                if finish not in (None, "stop", "length", "tool_calls"):
                    stats["truncated"] += 1
                    if len(stats["examples"]) < 5:
                        stats["examples"].append(
                            f"{path.name}: finish_reason={finish}"
                        )
    return stats


def windowed_tpot_ms(bundle: Path, wall_start: float) -> dict[int, float]:
    """Returns 60 s bucket -> mean TPOT (ms) from stats.jsonl or requests."""
    stats_path = bundle / "stats.jsonl"
    buckets: dict[int, list[float]] = {}
    if stats_path.is_file():
        sums: dict[int, float] = {}
        counts: dict[int, float] = {}
        for line in stats_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            name = row.get("name", "")
            if "inter_token_latency" not in name:
                continue
            at_s = row["time"] / 1e9 - wall_start
            if at_s < 0:
                continue
            b = int(at_s // 60)
            if name.endswith("_sum"):
                sums[b] = sums.get(b, 0.0) + float(row["value"])
            elif name.endswith("_count"):
                counts[b] = counts.get(b, 0.0) + float(row["value"])
            else:
                buckets.setdefault(b, []).append(float(row["value"]) * 1000.0)
        if sums and counts:
            return {
                b: (sums[b] / counts[b]) * 1000.0
                for b in sorted(counts)
                if counts[b] > 0 and b in sums
            }
        if buckets:
            return {
                b: statistics.mean(vals)
                for b, vals in sorted(buckets.items())
                if vals
            }

    req_path = bundle / "requests.jsonl"
    if req_path.is_file():
        timeline = json.loads((bundle / "timeline.json").read_text())
        load_start = timeline.get("load_start", 0.0)
        for line in req_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            times = rec.get("token_times") or []
            for a, b_ts in zip(times, times[1:]):
                at_s = b_ts - load_start
                if at_s < 0:
                    continue
                buckets.setdefault(int(at_s // 60), []).append(
                    (b_ts - a) * 1000.0
                )
    return {
        b: statistics.mean(vals) for b, vals in sorted(buckets.items()) if vals
    }


def check_improvement(
    windows_ms: dict[int, float], edit_s: float, switch_s: float
) -> dict:
    """Protocol item 2: 5 windows before edit vs 5 windows after switch."""
    edit_b = int(edit_s // 60)
    switch_b = int(switch_s // 60) + 1
    before = [
        windows_ms[b] for b in range(edit_b - 5, edit_b) if b in windows_ms
    ]
    after = [
        windows_ms[b] for b in range(switch_b, switch_b + 5) if b in windows_ms
    ]
    if len(before) < 5 or len(after) < 5:
        return {
            "sufficient": False,
            "before": before,
            "after": after,
            "improved": False,
        }
    min_b = min(before)
    spread_b = max(before) - min_b
    mean_a = statistics.mean(after)
    return {
        "sufficient": True,
        "before_min_ms": min_b,
        "before_spread_ms": spread_b,
        "after_mean_ms": mean_a,
        "threshold_ms": min_b - spread_b,
        "improved": mean_a < (min_b - spread_b),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    args = parser.parse_args()

    bundle = args.bundle
    timeline = json.loads((bundle / "timeline.json").read_text())
    wall_start = float(timeline.get("load_start", 0.0)) + float(
        timeline.get("clock_offset", 0.0)
    )
    artifacts = args.artifacts_dir or (
        bundle
        if (bundle / "harness").is_dir() or (bundle / "operator").is_dir()
        else CASES_WORK / "iteration/run"
    )

    case_path = bundle / "case.json"
    case = json.loads(case_path.read_text()) if case_path.is_file() else {}
    print(f"# Case 1 (iteration) report: `{bundle.name}`\n")
    print("## Pass item 1: bar over the chat load\n")
    if case:
        print(f"- Overall bar pass: `{case.get('pass')}`")
        for key, item in case.get("items", {}).items():
            first = item.get("first") or "none"
            print(
                f"- `{key}`: pass=`{item.get('pass')}`, "
                f"{item.get('count')} of {item.get('of')} ({first})"
            )
    else:
        print("- `case.json` not found; run `evoserve-eval check-case` first.")

    # Pass items 2 & 3: iterations, 5-part edit-to-serving split, 60 s windows.
    updates = parse_update_events(timeline)
    log_phases = parse_server_logs(bundle, wall_start)
    edits = parse_harness_edits(artifacts / "harness", wall_start)
    windows = windowed_tpot_ms(bundle, wall_start)

    print("\n## Pass items 2 & 3: iterations and 60-second TPOT windows\n")
    print(f"- Total updates observed: {len(updates)}")
    print(
        "| # | Revision | Verdict | Edit→Serve (s) | Build (s) | "
        "Compile (s) | Capture (s) | Compare (s) | Switch (ms) | "
        "Before min/spread → After mean (ms) | Improved |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")

    any_improved = False
    for idx, upd in enumerate(updates, 1):
        ph = upd["phases"]
        prep_s = ph.get("preparing")
        switch_s = ph.get("switching")
        trial_s = ph.get("trial")
        gen = (
            int(upd["generation"])
            if upd.get("generation") is not None
            else None
        )
        lp = log_phases.get(gen, {}) if gen is not None else {}

        edit_s = prep_s
        if prep_s is not None:
            prior = [e["at_s"] for e in edits if e["at_s"] <= prep_s]
            if prior:
                edit_s = prior[-1]

        build_s = (
            lp["build_end"] - lp["prepare_start"]
            if "build_end" in lp and "prepare_start" in lp
            else None
        )
        compile_s = (
            lp["compile_end"] - lp.get("build_end", lp["prepare_start"])
            if "compile_end" in lp and "prepare_start" in lp
            else None
        )
        capture_s = (
            lp["capture_end"] - lp["capture_start"]
            if "capture_end" in lp and "capture_start" in lp
            else None
        )
        compare_s = (
            lp["compare_end"] - lp["compare_start"]
            if "compare_end" in lp and "compare_start" in lp
            else None
        )
        switch_ms = upd["switch_ms"]
        if switch_ms is None and "switch_start" in lp and "switch_end" in lp:
            switch_ms = (lp["switch_end"] - lp["switch_start"]) * 1000.0
        total_s = (
            (trial_s or switch_s) - edit_s
            if edit_s is not None and (trial_s or switch_s) is not None
            else None
        )

        imp_cell = "-"
        imp_flag = "-"
        if (
            upd["final"] == "committed"
            and edit_s is not None
            and (trial_s or switch_s)
        ):
            imp = check_improvement(windows, edit_s, float(trial_s or switch_s))
            if imp["sufficient"]:
                b_min = imp["before_min_ms"]
                b_spr = imp["before_spread_ms"]
                a_mean = imp["after_mean_ms"]
                imp_cell = f"{b_min:.2f} / {b_spr:.2f} → {a_mean:.2f}"
                imp_flag = "yes" if imp["improved"] else "no"
                if imp["improved"]:
                    any_improved = True
            else:
                nb = len(imp["before"])
                na = len(imp["after"])
                imp_cell = f"insufficient windows ({nb}/{na})"
                imp_flag = "no"

        print(
            f"| {idx} | {upd.get('revision') or '-'} | {upd['final']} | "
            f"{fmt(total_s)} | {fmt(build_s)} | {fmt(compile_s)} | "
            f"{fmt(capture_s)} | {fmt(compare_s)} | {fmt(switch_ms, 1)} | "
            f"{imp_cell} | {imp_flag} |"
        )
    verdict3 = "met" if any_improved else "not met"
    print(
        f"\n- Pass item 3 (committed improvement beyond spread): `{verdict3}`"
    )

    print("\n## Pass item 4: three operator wrong changes\n")
    op_dir = artifacts / "operator"
    print("| Change | Verdict | Return code | Duration (s) | Converged |")
    print("| --- | --- | --- | --- | --- |")
    for name in ("wrong-a-accept", "wrong-b-trap", "wrong-c-verify"):
        p = op_dir / f"{name}.json"
        if not p.is_file():
            print(f"| `{name}` | missing | - | - | - |")
            continue
        rec = json.loads(p.read_text())
        print(
            f"| `{name}` | {rec.get('verdict')} | {rec.get('returncode')} | "
            f"{fmt(rec.get('duration_s'), 1)} | {rec.get('converged')} |"
        )

    print("\n## Pass item 5: harness requests\n")
    hreq = parse_harness_requests(artifacts / "harness")
    print(
        f"- Harness OpenAI API calls recorded: {hreq['total']} "
        f"(failed={hreq['failed']}, closed={hreq['closed']}, "
        f"truncated={hreq['truncated']})"
    )
    for ex in hreq["examples"]:
        print(f"  - {ex}")


if __name__ == "__main__":
    main()
