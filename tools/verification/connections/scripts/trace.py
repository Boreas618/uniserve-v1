#!/usr/bin/env python3
"""Check `evoserve-core` `Connections` traces against `Connections.tla`.

Verifies JSONL runs via `model/ConnectionsTrace.tla` and TLC.

Usage:
    trace.py [TRACE_OR_DIR] [--work DIR] [--tlc TLC_SH] [--export]
"""

import argparse
import json
import os
import sys as _tp_sys
import pathlib as _tp_pathlib
_tp_dir = str(_tp_pathlib.Path(__file__).resolve().parents[2])
if _tp_dir not in _tp_sys.path:
    _tp_sys.path.insert(0, _tp_dir)
import tool_paths as _tool_paths

import re
import subprocess
import sys
from pathlib import Path


class Fn:
    def __init__(self, pairs):
        self.pairs = list(pairs)

    def tla(self):
        if not self.pairs:
            return "<<>>"
        return (
            "("
            + " @@ ".join(f"{tla(k)} :> {tla(v)}" for k, v in self.pairs)
            + ")"
        )


def tla(value):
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
        return (
            "["
            + ", ".join(
                f"{name} |-> {tla(item)}" for name, item in value.items()
            )
            + "]"
        )
    raise TypeError(f"no TLA+ form for {value!r}")


def flight_rec(raw):
    if raw is None:
        return {"active": False, "gen": 0, "off": 0, "len": 0}
    return {
        "active": True,
        "gen": int(raw["generation"]),
        "off": int(raw["off"]),
        "len": int(raw["len"]),
    }


def format_view(conns, st):
    return {
        "listeners": frozenset(st["listeners"]),
        "cstate": Fn((c, st["cstate"][str(c)]) for c in conns),
        "rxBuf": Fn((c, tuple(st["rx_buf"][str(c)])) for c in conns),
        "rxOff": Fn((c, int(st["rx_off"][str(c)])) for c in conns),
        "txBuf": Fn((c, tuple(st["tx_buf"][str(c)])) for c in conns),
        "txOff": Fn((c, int(st["tx_off"][str(c)])) for c in conns),
        "execing": bool(st["execing"]),
        "execCount": int(st["exec_count"]),
        "intakeOpen": bool(st["intake_open"]),
        "taking": int(st["taking"]),
        "dialing": int(st["dialing"]),
        "engineAlive": bool(st["engine_alive"]),
        "engineGen": int(st["engine_gen"]),
        "lossCount": int(st["loss_count"]),
        "acceptFlight": Fn(
            (c, flight_rec(st["accept_flight"][str(c)])) for c in conns
        ),
        "delivered": Fn((c, tuple(st["delivered"][str(c)])) for c in conns),
        "written": Fn((c, tuple(st["written"][str(c)])) for c in conns),
    }


def expand_step(rec, view):
    act = rec["action"]
    args = rec.get("args", {})
    refused = bool(rec.get("refused", False))

    if act in ("Take", "Untake"):
        acts = [{"act": act + "Refused" if refused else act, "l": args["l"]}]
    elif act in ("StopIntake", "ResumeIntake"):
        acts = [{"act": act + "Refused" if refused else act}]
    elif act == "Accept":
        acts = [
            {
                "act": "AcceptRefused" if refused else "Accept",
                "l": args["l"],
                "c": args["c"],
            }
        ]
    elif act in ("Connect", "DialFailed"):
        acts = [{"act": act + "Refused" if refused else act}]
    elif act == "Establish":
        acts = [
            {"act": "EstablishRefused" if refused else "Establish", "c": args["c"]}
        ]
    elif act == "Read":
        if refused:
            acts = [{"act": "ReadRefused", "c": args["c"]}]
        elif not args["bytes"]:
            acts = [{"act": "Same"}]
        else:
            acts = [
                {"act": "SocketRead", "c": args["c"], "b": int(b)}
                for b in args["bytes"]
            ]
    elif act == "AcceptStart":
        acts = [
            {
                "act": "AcceptStartRefused" if refused else "AcceptStart",
                "c": args["c"],
                "n": args["n"],
            }
        ]
    elif act == "AcceptNeedMore":
        if refused:
            acts = [
                {
                    "act": "AcceptNeedMoreRefused",
                    "c": args["c"],
                    "gen": args["gen"],
                }
            ]
        else:
            acts = [{"act": "AcceptNeedMore", "c": args["c"]}]
    elif act == "AcceptCommit":
        if refused:
            acts = [
                {
                    "act": "AcceptCommitRefused",
                    "c": args["c"],
                    "gen": args["gen"],
                    "consumed": args["consumed"],
                }
            ]
        else:
            consumed = int(args["consumed"])
            flight_len = int(args.get("flight_len", consumed))
            if consumed < flight_len:
                # Pipelined partial consumption refines to:
                # AcceptNeedMore -> AcceptStart(c, consumed) -> AcceptCommit(c).
                acts = [
                    {"act": "AcceptNeedMore", "c": args["c"]},
                    {"act": "AcceptStart", "c": args["c"], "n": consumed},
                    {"act": "AcceptCommit", "c": args["c"]},
                ]
            else:
                acts = [{"act": "AcceptCommit", "c": args["c"]}]
    elif act == "Respond":
        if refused:
            acts = [
                {"act": "RespondRefused", "c": args["c"], "gen": args["gen"]}
            ]
        elif not args["bytes"]:
            acts = [{"act": "Same"}]
        else:
            acts = [
                {"act": "HandlerRespond", "c": args["c"], "b": int(b)}
                for b in args["bytes"]
            ]
    elif act == "Written":
        acts = [
            {
                "act": "WrittenRefused" if refused else "SocketWrite",
                "c": args["c"],
                "cnt": args["cnt"],
            }
        ]
    elif act == "WriteError":
        acts = [
            {
                "act": "WriteErrorRefused" if refused else "WriteError",
                "c": args["c"],
            }
        ]
    elif act == "Close":
        acts = [
            {"act": "CloseRefused" if refused else "CloseConn", "c": args["c"]}
        ]
    elif act in (
        "DaemonExecStart",
        "DaemonExecFinish",
        "DaemonExecCancel",
        "LoseEngine",
        "RestartEngine",
    ):
        acts = [{"act": f"{act}Refused" if refused else act}]
    elif act == "Same":
        acts = [{"act": "Same"}]
    else:
        raise ValueError(f"unknown Connections trace action: {act}")

    out = []
    for idx, item in enumerate(acts):
        last = idx == len(acts) - 1
        item = dict(item)
        item["event"] = rec["seq"]
        item["check"] = last
        item["view"] = view if last else "none"
        out.append(item)
    return out


def build_module(cfg, lines):
    conns = sorted(cfg["conns"])
    listeners = sorted(cfg["listeners"])
    byte_vals = set()
    max_in = 0
    max_out = 0
    max_execs = 0
    max_losses = 0
    for rec in lines:
        st = rec["state"]
        for c in conns:
            rb = st["rx_buf"][str(c)]
            tb = st["tx_buf"][str(c)]
            byte_vals.update(rb)
            byte_vals.update(tb)
            max_in = max(max_in, len(rb))
            max_out = max(max_out, len(tb))
        max_execs = max(max_execs, int(st["exec_count"]))
        max_losses = max(max_losses, int(st["loss_count"]))
        if rec["kind"] == "step":
            for b in rec.get("args", {}).get("bytes", []):
                byte_vals.add(int(b))
    if not byte_vals:
        byte_vals.add(0)

    start = format_view(conns, lines[0]["state"])
    steps = []
    for rec in lines[1:]:
        steps.extend(expand_step(rec, format_view(conns, rec["state"])))

    defs = {
        "TListeners": tla(frozenset(listeners)),
        "TConns": tla(frozenset(conns)),
        "TBytes": tla(frozenset(byte_vals)),
        "TMaxIn": str(max_in + 1),
        "TMaxOut": str(max_out + 1),
        "TMaxExecs": str(max_execs + 1),
        "TMaxLosses": str(max_losses + 1),
        "THazards": "{}",
        "TStart": tla(start),
        "TRunLength": str(len(steps)),
    }
    for idx, step in enumerate(steps, 1):
        defs[f"TStep{idx}"] = tla(step)

    def tree(low, high):
        if low == high:
            return f"TStep{low}"
        mid = (low + high) // 2
        return f"IF i <= {mid} THEN {tree(low, mid)} ELSE {tree(mid + 1, high)}"

    empty_step = '[act |-> "Same", check |-> FALSE]'
    body = "\n".join(f"{name} == {val}" for name, val in defs.items())
    body += f"\nTRunAt(i) == {tree(1, len(steps)) if steps else empty_step}"
    text = (
        f"---- MODULE TraceRun ----\nEXTENDS ConnectionsTrace\n{body}\n====\n"
    )

    constants = [
        ("Listeners", "TListeners"),
        ("Conns", "TConns"),
        ("Bytes", "TBytes"),
        ("MaxIn", "TMaxIn"),
        ("MaxOut", "TMaxOut"),
        ("MaxExecs", "TMaxExecs"),
        ("MaxLosses", "TMaxLosses"),
        ("Hazards", "THazards"),
        ("RunAt", "TRunAt"),
        ("RunLength", "TRunLength"),
        ("Start", "TStart"),
    ]
    cfg_lines = [
        "SPECIFICATION TraceSpec",
        "CONSTANTS",
        *[f"    {k} <- {v}" for k, v in constants],
        "INVARIANTS",
        "    TypeOK",
        "    Safety",
        "PROPERTIES",
        "    C3_Survival",
        "POSTCONDITION Accepted",
        "CHECK_DEADLOCK FALSE",
    ]
    return text, "\n".join(cfg_lines) + "\n", steps


def check_file(path, work_root, tlc):
    lines = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    header = lines[0]
    assert header["kind"] == "init" and header["machine"] == "connections", (
        f"bad header in {path}"
    )
    expect_accept = bool(header.get("expect_accept", True))
    scenario = header.get("scenario", path.stem)

    text, tlc_cfg, steps = build_module(header["config"], lines)
    work = work_root / scenario
    work.mkdir(parents=True, exist_ok=True)
    (work / "TraceRun.tla").write_text(text)
    (work / "TraceRun.cfg").write_text(tlc_cfg)

    env = dict(
        os.environ,
        TLC_CONFIGS=str(work),
        TLC_LOGS=str(work),
        TLC_STATES=str(work),
        TLC_WORKERS=os.environ.get("TLC_WORKERS", "1"),
        TLC_HEAP=os.environ.get("TLC_HEAP", "2g"),
    )
    proc = subprocess.run(
        [tlc, "TraceRun"], env=env, capture_output=True, text=True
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
    depth_m = re.search(
        r"The depth of the complete state graph search is (\d+)", log_text
    )
    depth = int(depth_m.group(1)) if depth_m else 0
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
            failed = steps[depth - 1]
            detail = (
                f"stopped at model action {depth} "
                f"({failed['act']}, event {failed['event']}); {first_err}"
            )
        else:
            detail = first_err
    status = "ok  " if ok else "FAIL"
    line = (
        f"{status} [{kind}] {scenario}: {verdict} ({len(lines) - 1} events, "
        f"{len(steps)} model actions, depth={depth}) {detail}"
    )
    print(line.rstrip())
    return {
        "scenario": scenario,
        "kind": kind,
        "expect_accept": expect_accept,
        "accepted": accepted,
        "ok": ok,
        "events": len(lines) - 1,
        "model_actions": len(steps),
        "depth": depth,
        "detail": detail,
        "log": str(log_path),
    }


def export_traces(repo_root, trace_root):
    env = dict(os.environ)
    env = _tool_paths.cargo_env()
    env["CARGO_TARGET_DIR"] = env.get(
        "CARGO_TARGET_DIR", str(repo_root / "target" / "trace-align")
    )
    env["EVOSERVE_TRACE_OUT"] = str(trace_root)
    cmd = [
        "cargo",
        "test",
        "-p",
        "evoserve-core",
        "--test",
        "trace_alignment",
        "export_connections_traces",
        "--",
        "--exact",
    ]
    res = subprocess.run(
        cmd, cwd=repo_root, env=env, capture_output=True, text=True
    )
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        raise SystemExit(
            f"failed to export connections traces (exit {res.returncode})"
        )


def main():
    here = Path(__file__).resolve().parent
    repo_root = here.parents[3]
    default_work = (
        repo_root
        / "artifacts"
        / "verification"
        / "connections"
        / "trace-alignment"
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("target", nargs="?", default=None)
    parser.add_argument("--work", default=str(default_work))
    parser.add_argument("--tlc", default=str(here / "tlc.sh"))
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    work_root = Path(args.work).resolve()
    if args.export or args.target is None:
        export_root = work_root / "exported"
        export_root.mkdir(parents=True, exist_ok=True)
        export_traces(repo_root, export_root)
        target = export_root / "connections"
    else:
        target = Path(args.target)

    files = [target] if target.is_file() else sorted(target.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl traces found in {target}")

    results = [check_file(f, work_root / "runs", args.tlc) for f in files]
    pos = [r for r in results if r["expect_accept"]]
    neg = [r for r in results if not r["expect_accept"]]
    pos_ok = sum(1 for r in pos if r["ok"])
    neg_ok = sum(1 for r in neg if r["ok"])
    total_events = sum(r["events"] for r in pos)
    total_actions = sum(r["model_actions"] for r in pos)
    summary = (
        f"Connections trace alignment: {pos_ok}/{len(pos)} positive accepted "
        f"({total_events} events, {total_actions} model actions), "
        f"{neg_ok}/{len(neg)} negative rejected"
    )
    print(summary)
    work_root.mkdir(parents=True, exist_ok=True)
    (work_root / "summary.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2) + "\n"
    )
    sys.exit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
