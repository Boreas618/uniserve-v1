"""Shared TLA+ trace-alignment rendering, export, and TLC runner.

Used by the `hlse-core` trace-alignment scripts
(`connections`, `requests`, `registry`, `context-layer`) to serialize TLA+
values, generate `TraceRun.tla` and `TraceRun.cfg`, export fresh JSONL runs
from `hlse-core`, run TLC, classify positive/negative verdicts, and write
`summary.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import tool_paths

#: Default TLA+ record used when a trace has zero steps.
DEFAULT_EMPTY_STEP = '[act |-> "Same", check |-> FALSE]'


class Fn:
    """A TLA+ function rendered by explicit key-value pairs."""

    def __init__(self, pairs: Iterable[tuple[Any, Any]]) -> None:
        self.pairs = list(pairs)

    def tla(self) -> str:
        """Render the function as `(k1 :> v1 @@ ...)` or `<<>>` when empty."""
        if not self.pairs:
            return "<<>>"
        body = " @@ ".join(f"{tla(k)} :> {tla(v)}" for k, v in self.pairs)
        return f"({body})"


def tla(value: Any) -> str:
    """Render a Python value as a TLA+ literal expression."""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (set, frozenset)):
        return "{" + ", ".join(sorted(tla(item) for item in value)) + "}"
    if isinstance(value, tuple):
        return "<<" + ", ".join(tla(item) for item in value) + ">>"
    if isinstance(value, Fn):
        return value.tla()
    if isinstance(value, dict):
        fields = ", ".join(
            f"{name} |-> {tla(item)}" for name, item in value.items()
        )
        return f"[{fields}]"
    raise TypeError(f"no TLA+ form for {value!r}")


def step_lookup_tree(count: int, empty_step: str = DEFAULT_EMPTY_STEP) -> str:
    """Build a balanced binary lookup expression for `TRunAt(i)`."""
    if count <= 0:
        return empty_step

    def branch(low: int, high: int) -> str:
        if low == high:
            return f"TStep{low}"
        mid = (low + high) // 2
        left = branch(low, mid)
        right = branch(mid + 1, high)
        return f"IF i <= {mid} THEN {left} ELSE {right}"

    return branch(1, count)


def render_trace_module(
    *,
    extends: str,
    defs: Mapping[str, str],
    steps: Sequence[Any],
    constants: Sequence[tuple[str, str]],
    invariants: Sequence[str],
    properties: Sequence[str],
    postcondition: str = "Accepted",
    empty_step: str = DEFAULT_EMPTY_STEP,
    extra_defs: Sequence[str] = (),
) -> tuple[str, str]:
    """Render `TraceRun.tla` and `TraceRun.cfg` for one recorded trace."""
    all_defs = dict(defs)
    for idx, step in enumerate(steps, 1):
        all_defs[f"TStep{idx}"] = tla(step)

    body_lines = [f"{name} == {val}" for name, val in all_defs.items()]
    body_lines.extend(extra_defs)
    run_at = step_lookup_tree(len(steps), empty_step)
    body_lines.append(f"TRunAt(i) == {run_at}")
    body = "\n".join(body_lines)
    tla_text = f"---- MODULE TraceRun ----\nEXTENDS {extends}\n{body}\n====\n"

    cfg_lines = [
        "SPECIFICATION TraceSpec",
        "CONSTANTS",
        *[f"    {name} <- {value}" for name, value in constants],
        "INVARIANTS",
        *[f"    {invariant}" for invariant in invariants],
        "PROPERTIES",
        *[f"    {prop}" for prop in properties],
        f"POSTCONDITION {postcondition}",
        "CHECK_DEADLOCK FALSE",
    ]
    return tla_text, "\n".join(cfg_lines) + "\n"


def export_traces(
    repo_root: Path,
    trace_root: Path,
    subdir: str,
    test_name: str,
) -> Path:
    """Export fresh JSONL traces from `hlse-core` into `trace_root`."""
    target = trace_root / subdir
    if target.is_dir():
        for stale in target.glob("*.jsonl"):
            stale.unlink()
    trace_root.mkdir(parents=True, exist_ok=True)

    env = tool_paths.cargo_env()
    env.setdefault(
        "CARGO_TARGET_DIR", str(repo_root / "target" / "trace-align")
    )
    env["HLSE_TRACE_OUT"] = str(trace_root)
    cmd = [
        "cargo",
        "test",
        "-p",
        "hlse-core",
        "--test",
        "trace_alignment",
        test_name,
        "--",
        "--exact",
    ]
    res = subprocess.run(
        cmd, cwd=repo_root, env=env, capture_output=True, text=True
    )
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        raise SystemExit(
            f"failed to export {subdir} traces (exit {res.returncode})"
        )
    return target


def _default_failure_detail(
    depth: int,
    _steps: Sequence[Any],
    lines: Sequence[dict[str, Any]],
    first_err: str,
) -> str:
    failed_rec = lines[depth]
    return f"stopped at step {depth} ({failed_rec['action']}); {first_err}"


def check_trace_file(
    path: Path,
    work_root: Path,
    tlc_cmd: Sequence[str],
    *,
    machine: str,
    build_run: Callable[
        [dict[str, Any], list[dict[str, Any]]],
        tuple[str, str, list[Any]],
    ],
    default_heap: str = "2g",
    count_label: str = "steps",
    track_events: bool = False,
    include_actions: bool = False,
    format_failure: Callable[
        [int, Sequence[Any], Sequence[dict[str, Any]], str], str
    ]
    | None = None,
) -> dict[str, Any]:
    """Check one JSONL trace file with TLC and print its verdict."""
    lines = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    header = lines[0]
    if header.get("kind") != "init" or header.get("machine") != machine:
        raise SystemExit(f"bad {machine} header in {path}")

    expect_accept = bool(header.get("expect_accept", True))
    scenario = header.get("scenario", path.stem)
    tla_text, cfg_text, steps = build_run(header["config"], lines)

    work = work_root / scenario
    work.mkdir(parents=True, exist_ok=True)
    (work / "TraceRun.tla").write_text(tla_text)
    (work / "TraceRun.cfg").write_text(cfg_text)

    env = dict(
        os.environ,
        TLC_CONFIGS=str(work),
        TLC_LOGS=str(work),
        TLC_STATES=str(work),
        TLC_WORKERS=os.environ.get("TLC_WORKERS", "1"),
        TLC_HEAP=os.environ.get("TLC_HEAP", default_heap),
    )
    proc = subprocess.run(
        [*tlc_cmd, "TraceRun"], env=env, capture_output=True, text=True
    )
    log_path = work / "TraceRun.log"
    log_text = (
        log_path.read_text() if log_path.exists() else proc.stdout + proc.stderr
    )
    accepted = (
        proc.returncode == 0
        and "Model checking completed. No error has been found." in log_text
        and "postcondition" not in log_text.lower()
    )
    depth_match = re.search(
        r"The depth of the complete state graph search is (\d+)", log_text
    )
    depth = int(depth_match.group(1)) if depth_match else 0
    semantic_reject = (not accepted) and (
        ("Postcondition" in log_text and "is false" in log_text)
        or "is violated" in log_text
    )

    ok = accepted if expect_accept else semantic_reject
    verdict = (
        "ACCEPTED" if accepted else ("REJECTED" if semantic_reject else "ERROR")
    )
    kind = "pos" if expect_accept else "neg"
    detail = ""
    if not accepted:
        errs = [ln for ln in log_text.splitlines() if ln.startswith("Error:")]
        first_err = errs[0] if errs else f"exit={proc.returncode}"
        if 0 < depth <= len(steps):
            formatter = format_failure or _default_failure_detail
            detail = formatter(depth, steps, lines, first_err)
        else:
            detail = first_err

    status = "ok  " if ok else "FAIL"
    if track_events:
        counts = (
            f"{len(lines) - 1} events, "
            f"{len(steps)} model actions, depth={depth}"
        )
    else:
        counts = f"{len(steps)} {count_label}, depth={depth}"
    line = f"{status} [{kind}] {scenario}: {verdict} ({counts}) {detail}"
    print(line.rstrip(), flush=True)

    result: dict[str, Any] = {
        "scenario": scenario,
        "kind": kind,
        "expect_accept": expect_accept,
        "accepted": accepted,
        "ok": ok,
    }
    if track_events:
        result["events"] = len(lines) - 1
        result["model_actions"] = len(steps)
    else:
        result["steps"] = len(steps)
    result["depth"] = depth
    if include_actions:
        result["actions"] = sorted(
            {
                rec["action"] + ("(refused)" if rec.get("refused") else "")
                for rec in lines[1:]
            }
        )
    result["detail"] = detail
    result["log"] = str(log_path)
    return result


def run_cli(
    *,
    script_path: Path,
    machine: str,
    artifact_subdir: str,
    export_test: str,
    display_name: str,
    build_run: Callable[
        [dict[str, Any], list[dict[str, Any]]],
        tuple[str, str, list[Any]],
    ],
    default_heap: str = "2g",
    default_jobs: int = 1,
    count_label: str = "steps",
    track_events: bool = False,
    include_actions: bool = False,
    format_failure: Callable[
        [int, Sequence[Any], Sequence[dict[str, Any]], str], str
    ]
    | None = None,
) -> None:
    """Run the trace-alignment CLI: export, check traces, and write summary."""
    here = script_path.resolve().parent
    repo_root = here.parents[3]
    default_work = (
        repo_root
        / "artifacts"
        / "verification"
        / artifact_subdir
        / "trace-alignment"
    )

    verif_root = here.parents[1]
    model_name = here.parent.name
    default_tlc = [str(verif_root / "scripts" / "tlc.sh"), model_name]

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="JSONL file or directory of traces",
    )
    parser.add_argument("--work", default=str(default_work))
    parser.add_argument(
        "--tlc",
        default=None,
        help="Override TLC runner executable (defaults to tools/verification/scripts/tlc.sh <model>)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=default_jobs,
        help="TLC checks to run concurrently",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export fresh traces from hlse-core first",
    )
    args = parser.parse_args()

    work_root = Path(args.work).resolve()
    if args.export or args.target is None:
        target = export_traces(
            repo_root, work_root / "exported", artifact_subdir, export_test
        )
    else:
        target = Path(args.target)

    files = [target] if target.is_file() else sorted(target.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl traces found in {target}")

    runs_dir = work_root / "runs"
    tlc_cmd = [args.tlc] if args.tlc else default_tlc

    def check(path: Path) -> dict[str, Any]:
        return check_trace_file(
            path,
            runs_dir,
            tlc_cmd,
            machine=machine,
            build_run=build_run,
            default_heap=default_heap,
            count_label=count_label,
            track_events=track_events,
            include_actions=include_actions,
            format_failure=format_failure,
        )

    if args.jobs > 1 and len(files) > 1:
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            results = list(pool.map(check, files))
    else:
        results = [check(path) for path in files]

    pos = [r for r in results if r["expect_accept"]]
    neg = [r for r in results if not r["expect_accept"]]
    pos_ok = sum(1 for r in pos if r["ok"])
    neg_ok = sum(1 for r in neg if r["ok"])
    if track_events:
        total_events = sum(r["events"] for r in pos)
        total_actions = sum(r["model_actions"] for r in pos)
        totals = f"{total_events} events, {total_actions} model actions"
    else:
        totals = f"{sum(r['steps'] for r in pos)} {count_label}"
    summary = (
        f"{display_name} trace alignment: "
        f"{pos_ok}/{len(pos)} positive accepted ({totals}), "
        f"{neg_ok}/{len(neg)} negative rejected"
    )
    print(summary)
    work_root.mkdir(parents=True, exist_ok=True)
    (work_root / "summary.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2) + "\n"
    )
    sys.exit(0 if all(r["ok"] for r in results) else 1)
