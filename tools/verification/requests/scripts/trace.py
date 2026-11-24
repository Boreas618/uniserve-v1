#!/usr/bin/env python3
"""Check `evoserve-core` `Requests` traces against `Requests.tla`.

Verifies JSONL runs via `model/RequestsTrace.tla` and TLC.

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


def req_id(q):
    return f"q{q}"


def seed_id(s):
    return "none" if s is None else f"s{s}"


NO_STOP = {"max": 0, "min": 0, "eos": frozenset(), "ignore": True}


def stop_rec(raw):
    """The stop facts of a record (`StopRecs`; `NoStop` for no record)."""
    if raw is None:
        return NO_STOP
    return {
        "max": int(raw["max"]),
        "min": int(raw["min"]),
        "eos": frozenset(int(t) for t in raw["eos"]),
        "ignore": bool(raw["ignore"]),
    }


def step_rec(raw):
    """One step in flight (`StepRecs`)."""
    return {
        "gen": int(raw["gen"]),
        "bound": int(raw["bound"]),
        "ranks": frozenset(int(r) for r in raw["ranks"]),
        "ctxDone": bool(raw["ctx_done"]),
        "committed": int(raw["committed"]),
    }


def origin_rec(raw):
    return {
        "fromLaunch": bool(raw["from_launch"]),
        "req": req_id(raw["req"]),
        "ranks": frozenset(int(r) for r in raw["ranks"]),
    }


def format_view(reqs, st):
    return {
        "rstate": Fn((req_id(q), st["rstate"][str(q)]) for q in reqs),
        "prompt": Fn((req_id(q), tuple(st["prompt"][str(q)])) for q in reqs),
        "seed": Fn((req_id(q), seed_id(st["seed"][str(q)])) for q in reqs),
        "stopOf": Fn((req_id(q), stop_rec(st["stop"][str(q)])) for q in reqs),
        "recTokens": Fn(
            (req_id(q), tuple(st["rec_tokens"][str(q)])) for q in reqs
        ),
        "recPos": Fn((req_id(q), int(st["rec_pos"][str(q)])) for q in reqs),
        "durablePos": Fn(
            (req_id(q), int(st["durable_pos"][str(q)])) for q in reqs
        ),
        "tokenOrigin": Fn(
            (
                req_id(q),
                tuple(origin_rec(o) for o in st["token_origin"][str(q)]),
            )
            for q in reqs
        ),
        "engineAlive": bool(st["engine_alive"]),
        "engineGen": int(st["engine_gen"]),
        "lossCount": int(st["loss_count"]),
        "mounted": Fn((req_id(q), bool(st["mounted"][str(q)])) for q in reqs),
        "ctxCommitted": Fn(
            (req_id(q), int(st["ctx_committed"][str(q)])) for q in reqs
        ),
        "steps": Fn(
            (req_id(q), tuple(step_rec(x) for x in st["steps"][str(q)]))
            for q in reqs
        ),
    }


def step_action(rec, view):
    """The `RequestsTrace` action record of one accepted or refused input."""
    act = rec["action"]
    args = rec.get("args", {})
    refused = bool(rec.get("refused", False))
    base = {
        "check": True,
        "view": view,
        "act": f"{act}Refused" if refused else act,
    }
    if act == "Admit":
        base.update(
            {
                "q": req_id(args["q"]),
                "prompt": tuple(args["prompt"]),
                "s": seed_id(args["s"]),
                "stop": stop_rec(args["stop"]),
            }
        )
    elif act in (
        "Mount",
        "RecordFinish",
        "Discard",
        "Forget",
        "Preempt",
        "Lose",
    ):
        base["q"] = req_id(args["q"])
    elif act == "Mapped":
        base.update({"q": req_id(args["q"]), "n": int(args["prefix"])})
    elif act == "Launch":
        base.update({"q": req_id(args["q"]), "b": int(args["bound"])})
    elif act == "RankFinish":
        base.update({"q": req_id(args["q"]), "r": int(args["r"])})
    elif act == "ContextCommit":
        base.update({"q": req_id(args["q"]), "c": int(args["committed"])})
    elif act == "RecordCommitTokens":
        base.update(
            {
                "q": req_id(args["q"]),
                "toks": tuple(int(t) for t in args["tokens"]),
            }
        )
    elif act in ("LoseEngine", "RestartEngine"):
        pass
    elif act == "Same":
        base["act"] = "Same"
    else:
        raise ValueError(f"unknown Requests trace action: {act}")
    return base


def build_module(cfg, lines):
    reqs = sorted(cfg["requests"])
    ranks = sorted(cfg["ranks"])
    prompt_len = Fn((req_id(q), int(cfg["prompt_len"][str(q)])) for q in reqs)

    tokens = set()
    seeds = set()
    stops = set()
    max_bound = 1
    max_losses = 0
    for rec in lines:
        st = rec["state"]
        for q in reqs:
            tokens.update(st["prompt"][str(q)])
            tokens.update(st["rec_tokens"][str(q)])
            if st["seed"][str(q)] is not None:
                seeds.add(seed_id(st["seed"][str(q)]))
        max_losses = max(max_losses, int(st["loss_count"]))
        if rec["kind"] == "step":
            a = rec.get("args", {})
            tokens.update(a.get("prompt", []))
            tokens.update(a.get("tokens", []))
            if "s" in a:
                seeds.add(seed_id(a["s"]))
            if "stop" in a:
                tokens.update(a["stop"]["eos"])
                stops.add(json.dumps(a["stop"], sort_keys=True))
            if "bound" in a:
                max_bound = max(max_bound, int(a["bound"]))
    if not tokens:
        tokens.add(1)
    if not seeds:
        seeds.add("s0")
    stop_choices = [stop_rec(json.loads(x)) for x in sorted(stops)]

    start = format_view(reqs, lines[0]["state"])
    steps = [
        step_action(rec, format_view(reqs, rec["state"])) for rec in lines[1:]
    ]

    defs = {
        "TRequests": tla(frozenset(req_id(q) for q in reqs)),
        "TRanks": tla(frozenset(ranks)),
        "TTokens": tla(frozenset(tokens)),
        "TSeeds": tla(frozenset(seeds)),
        "TPromptLen": prompt_len.tla(),
        "TMaxGen": str(max([1] + [x["max"] for x in stop_choices])),
        "TMaxBound": str(max_bound),
        "TMaxInFlight": str(int(cfg["max_in_flight"])),
        "TMaxLosses": str(max_losses + 1),
        "TMaxPreempts": str(sum(1 for rec in lines[1:] if rec.get("action") == "Preempt")),
        "TStopChoices": "{" + ", ".join(tla(x) for x in stop_choices) + "}",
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
    text = f"---- MODULE TraceRun ----\nEXTENDS RequestsTrace\n{body}\n====\n"

    constants = [
        ("Requests", "TRequests"),
        ("Ranks", "TRanks"),
        ("Tokens", "TTokens"),
        ("Seeds", "TSeeds"),
        ("PromptLen", "TPromptLen"),
        ("MaxGen", "TMaxGen"),
        ("MaxBound", "TMaxBound"),
        ("MaxInFlight", "TMaxInFlight"),
        ("MaxLosses", "TMaxLosses"),
        ("MaxPreempts", "TMaxPreempts"),
        ("StopChoices", "TStopChoices"),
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
        "    Q2_TokensAppendOnly",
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
    assert header["kind"] == "init" and header["machine"] == "requests", (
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
            failed_rec = lines[depth]
            detail = (
                f"stopped at step {depth} ({failed_rec['action']}); {first_err}"
            )
        else:
            detail = first_err
    status = "ok  " if ok else "FAIL"
    line = (
        f"{status} [{kind}] {scenario}: {verdict} "
        f"({len(steps)} steps, depth={depth}) {detail}"
    )
    print(line.rstrip())
    return {
        "scenario": scenario,
        "kind": kind,
        "expect_accept": expect_accept,
        "accepted": accepted,
        "ok": ok,
        "steps": len(steps),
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
        "export_requests_traces",
        "--",
        "--exact",
    ]
    res = subprocess.run(
        cmd, cwd=repo_root, env=env, capture_output=True, text=True
    )
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        raise SystemExit(
            f"failed to export requests traces (exit {res.returncode})"
        )


def main():
    here = Path(__file__).resolve().parent
    repo_root = here.parents[3]
    default_work = (
        repo_root
        / "artifacts"
        / "verification"
        / "requests"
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
        target = export_root / "requests"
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
    total_steps = sum(r["steps"] for r in pos)
    summary = (
        f"Requests trace alignment: {pos_ok}/{len(pos)} positive accepted "
        f"({total_steps} steps), {neg_ok}/{len(neg)} negative rejected"
    )
    print(summary)
    work_root.mkdir(parents=True, exist_ok=True)
    (work_root / "summary.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2) + "\n"
    )
    sys.exit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
