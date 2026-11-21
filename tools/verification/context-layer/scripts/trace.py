#!/usr/bin/env python3
"""Check `evoserve-core` `Contexts` traces against `Contexts.tla`.

Verifies JSONL runs via `model/ContextsTrace.tla` and TLC.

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


def req_name(r):
    return f"r{r}"


def grp_name(g):
    return f"g{g}"


def blk_name(b):
    return f"b{b}"


def format_bkey(raw, ctx_names):
    if raw is None:
        return ()
    return (
        int(raw["ver"]),
        ctx_names[int(raw["ctx"])],
        raw["form"],
        tuple(int(t) for t in raw["tokens"]),
    )


def format_step(raw, ctx_decls, num_indices):
    appended = [
        (i, d["name"]) for i, d in enumerate(ctx_decls) if d["kind"] == "append"
    ]
    blk = Fn(
        (
            cname,
            tuple(
                "none" if cell is None else blk_name(cell)
                for cell in raw["blk"][ci]
            ),
        )
        for ci, cname in appended
    )
    m_val = raw["m"] if "m" in raw else raw.get("committed_pos", 0)
    return {
        "bound": int(raw["bound"]),
        "blk": blk,
        "fwd": bool(raw["fwd"]),
        "base": int(raw["base"]),
        "top": int(raw["top"]),
        "inputs": tuple(int(t) for t in raw["inputs"]),
        "m": int(m_val),
        "out": tuple(int(t) for t in raw["out"]),
    }


def format_steps(raw_steps, ctx_decls, num_indices):
    return tuple(
        format_step(entry, ctx_decls, num_indices) for entry in raw_steps
    )


def format_view(cfg, st):
    b = int(cfg["b"])
    max_len = int(cfg["max_len"])
    num_indices = (max_len + b - 1) // b
    ctx_decls = cfg["contexts"]
    ctx_names = [d["name"] for d in ctx_decls]
    req_ids = [int(r["id"]) for r in cfg["requests"]]
    total_blocks = int(cfg["total_blocks"])

    tab = Fn(
        (
            req_name(r),
            Fn(
                (
                    ctx_names[ci],
                    tuple(
                        "none" if cell is None else blk_name(cell)
                        for cell in st["tab"][str(r)][ci]
                    ),
                )
                for ci in range(len(ctx_decls))
            ),
        )
        for r in req_ids
    )
    live = Fn(
        (
            req_name(r),
            Fn(
                (
                    ctx_names[ci],
                    "none"
                    if st["live"][str(r)][ci] is None
                    else blk_name(st["live"][str(r)][ci]),
                )
                for ci in range(len(ctx_decls))
            ),
        )
        for r in req_ids
    )
    return {
        "phase": Fn((req_name(r), st["phase"][str(r)]) for r in req_ids),
        "rec": Fn(
            (req_name(r), tuple(int(t) for t in st["rec"][str(r)]))
            for r in req_ids
        ),
        "n": Fn((req_name(r), int(st["n"][str(r)])) for r in req_ids),
        "grp": Fn((req_name(r), grp_name(st["grp"][str(r)])) for r in req_ids),
        "tab": tab,
        "live": live,
        "steps": Fn(
            (
                req_name(r),
                format_steps(st["steps"][str(r)], ctx_decls, num_indices),
            )
            for r in req_ids
        ),
        "bstate": Fn(
            (blk_name(blk), st["bstate"][blk]) for blk in range(total_blocks)
        ),
        "bkey": Fn(
            (blk_name(blk), format_bkey(st["bkey"][blk], ctx_names))
            for blk in range(total_blocks)
        ),
        "bgrp": Fn(
            (
                blk_name(blk),
                "none"
                if st["bgrp"][blk] is None
                else grp_name(st["bgrp"][blk]),
            )
            for blk in range(total_blocks)
        ),
        "ver": int(st["ver"]),
        "faults": int(st["faults"]),
        "moves": int(st["moves"]),
        "preempts": int(st["preempts"]),
        "ever": frozenset(tuple(int(t) for t in seq) for seq in st["ever"]),
    }


def step_action(rec, view):
    act = rec["action"]
    args = rec.get("args", {})
    refused = bool(rec.get("refused", False))
    base = {"check": True, "view": view}
    if act in ("Admit", "Forward", "Commit", "Discard", "Preempt"):
        base.update(
            {
                "act": f"{act}Refused" if refused else act,
                "r": req_name(args["r"]),
            }
        )
        return base
    if act == "Pick":
        if refused:
            base.update(
                {
                    "act": "PickRefused",
                    "r": req_name(args["r"]),
                    "bound": int(args["bound"]),
                }
            )
        else:
            base.update({"act": "Pick", "r": req_name(args["r"])})
        return base
    if act == "Reclaim":
        base.update(
            {
                "act": "ReclaimRefused" if refused else "Reclaim",
                "b": blk_name(args["b"]),
            }
        )
        return base
    if act in ("Fault", "Replace"):
        base["act"] = f"{act}Refused" if refused else act
        return base
    if act == "Move":
        base.update(
            {
                "act": "MoveRefused" if refused else "Move",
                "r": req_name(args["r"]),
                "g": grp_name(args["g"]),
            }
        )
        return base
    if act == "Same":
        base["act"] = "Same"
        return base
    raise ValueError(f"unknown Contexts trace action: {act}")


def build_module(cfg, lines):
    ctx_decls = cfg["contexts"]
    ctx_names = [d["name"] for d in ctx_decls]
    req_list = cfg["requests"]
    caps = cfg["caps"]
    total_blocks = int(cfg["total_blocks"])

    max_ver = max(int(rec["state"]["ver"]) for rec in lines)
    max_faults = max(int(rec["state"]["faults"]) for rec in lines)
    max_moves = max(int(rec["state"]["moves"]) for rec in lines)
    max_preempts = max(int(rec["state"]["preempts"]) for rec in lines)

    start = format_view(cfg, lines[0]["state"])
    steps = [
        step_action(rec, format_view(cfg, rec["state"])) for rec in lines[1:]
    ]

    defs = {
        "TRequests": tla(frozenset(req_name(r["id"]) for r in req_list)),
        "TPrompt": Fn(
            (req_name(r["id"]), tuple(int(t) for t in r["prompt"]))
            for r in req_list
        ).tla(),
        "TVocab": tla(frozenset(int(v) for v in cfg["vocab"])),
        "TB": str(int(cfg["b"])),
        "TMaxLen": str(int(cfg["max_len"])),
        "TMaxBound": str(int(cfg["max_bound"])),
        "TMaxInFlight": str(int(cfg["max_in_flight"])),
        "TContexts": tla(frozenset(ctx_names)),
        "TKind": Fn((d["name"], d["kind"]) for d in ctx_decls).tla(),
        "TWindow": Fn((d["name"], int(d["window"])) for d in ctx_decls).tla(),
        "TByContent": Fn(
            (d["name"], bool(d["by_content"])) for d in ctx_decls
        ).tla(),
        "TBlocks": tla(frozenset(blk_name(blk) for blk in range(total_blocks))),
        "TGroups": tla(frozenset(grp_name(g) for g in range(len(caps)))),
        "TCap": Fn((grp_name(g), int(caps[g])) for g in range(len(caps))).tla(),
        "THome": Fn(
            (req_name(r["id"]), grp_name(r["home"])) for r in req_list
        ).tla(),
        "TMaxVersions": str(max_ver + 1),
        "TMaxFaults": str(max_faults + 1),
        "TMaxMoves": str(max_moves + 1),
        "TMaxPreempts": str(max_preempts + 1),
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
    next_tok = (
        "TNextToken(s) == "
        "((Len(s) + (IF Len(s) = 0 THEN 0 ELSE s[Len(s)])) % 4) + 1"
    )
    body = "\n".join(f"{name} == {val}" for name, val in defs.items())
    body += f"\n{next_tok}"
    body += f"\nTRunAt(i) == {tree(1, len(steps)) if steps else empty_step}"
    text = f"---- MODULE TraceRun ----\nEXTENDS ContextsTrace\n{body}\n====\n"

    constants = [
        ("Requests", "TRequests"),
        ("Prompt", "TPrompt"),
        ("Vocab", "TVocab"),
        ("NextToken", "TNextToken"),
        ("B", "TB"),
        ("MaxLen", "TMaxLen"),
        ("MaxBound", "TMaxBound"),
        ("MaxInFlight", "TMaxInFlight"),
        ("Contexts", "TContexts"),
        ("Kind", "TKind"),
        ("Window", "TWindow"),
        ("ByContent", "TByContent"),
        ("Blocks", "TBlocks"),
        ("Groups", "TGroups"),
        ("Cap", "TCap"),
        ("Home", "THome"),
        ("MaxVersions", "TMaxVersions"),
        ("MaxFaults", "TMaxFaults"),
        ("MaxMoves", "TMaxMoves"),
        ("MaxPreempts", "TMaxPreempts"),
        ("Hazards", "THazards"),
        ("RunAt", "TRunAt"),
        ("RunLength", "TRunLength"),
        ("TraceStart", "TStart"),
    ]
    cfg_lines = [
        "SPECIFICATION TraceSpec",
        "CONSTANTS",
        *[f"    {k} <- {v}" for k, v in constants],
        "INVARIANTS",
        "    TypeOK",
        "    Coherent",
        "    Retained",
        "    Keyed",
        "    Snapshotted",
        "    Isolated",
        "    Bounded",
        "    Reserved",
        "    Published",
        "    Released",
        "PROPERTIES",
        "    HandoffKeeps",
        "    FaultKeeps",
        "    Recorded",
        "POSTCONDITION TraceAccepted",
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
    assert header["kind"] == "init" and header["machine"] == "contexts", (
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
        TLC_HEAP=os.environ.get("TLC_HEAP", "4g"),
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
        "export_contexts_traces",
        "--",
        "--exact",
    ]
    res = subprocess.run(
        cmd, cwd=repo_root, env=env, capture_output=True, text=True
    )
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        raise SystemExit(
            f"failed to export contexts traces (exit {res.returncode})"
        )


def main():
    here = Path(__file__).resolve().parent
    repo_root = here.parents[3]
    default_work = (
        repo_root
        / "artifacts"
        / "verification"
        / "context-layer"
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
        target = export_root / "context-layer"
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
        f"Contexts trace alignment: {pos_ok}/{len(pos)} positive accepted "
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
