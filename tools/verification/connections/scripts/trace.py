#!/usr/bin/env python3
"""Check `hlse-core` `Connections` traces against `Connections.tla`.

Verifies JSONL runs via `model/ConnectionsTrace.tla` and TLC.

Usage:
    trace.py [TRACE_OR_DIR] [--work DIR] [--tlc TLC_SH] [--export]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tla_trace import Fn, render_trace_module, run_cli, tla  # noqa: E402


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
        "peekOff": Fn((c, int(st["peek_off"][str(c)])) for c in conns),
        "delivered": Fn((c, tuple(st["delivered"][str(c)])) for c in conns),
        "written": Fn((c, tuple(st["written"][str(c)])) for c in conns),
        "peeked": Fn((c, tuple(st["peeked"][str(c)])) for c in conns),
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
    elif act == "AcceptAbandon":
        if refused:
            acts = [
                {
                    "act": "AcceptAbandonRefused",
                    "c": args["c"],
                    "gen": args["gen"],
                }
            ]
        else:
            acts = [{"act": "AcceptAbandon", "c": args["c"]}]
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
            acts = [
                {
                    "act": "AcceptCommit",
                    "c": args["c"],
                    "consumed": int(args["consumed"]),
                }
            ]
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
    text, cfg_text = render_trace_module(
        extends="ConnectionsTrace",
        defs=defs,
        steps=steps,
        constants=constants,
        invariants=("TypeOK", "Safety"),
        properties=("C3_Survival",),
    )
    return text, cfg_text, steps


def format_failure(depth, steps, _lines, first_err):
    failed = steps[depth - 1]
    return (
        f"stopped at model action {depth} "
        f"({failed['act']}, event {failed['event']}); {first_err}"
    )


def main():
    run_cli(
        script_path=Path(__file__),
        machine="connections",
        artifact_subdir="connections",
        export_test="export_connections_traces",
        display_name="Connections",
        build_run=build_module,
        track_events=True,
        format_failure=format_failure,
    )


if __name__ == "__main__":
    main()
