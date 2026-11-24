#!/usr/bin/env python3
"""Check `evoserve-core` Registry traces against `Registry.tla`.

Verifies JSONL runs via `model/RegistryTrace.tla` and TLC.

Usage:
    trace.py [TRACE_OR_DIR] [--work DIR] [--tlc TLC_SH] [--export]

When invoked with `--export` (or with no positional argument), exports fresh
traces from `cargo test -p evoserve-core --test trace_alignment` into
`artifacts/verification/registry/trace-alignment/exported/` and checks every
positive and negative trace. Exits 0 iff every positive trace is accepted by
TLC and every negative trace is rejected.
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
    """A TLA+ function rendered by explicit key-value pairs."""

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


def format_view(cfg, st):
    reg_ids = sorted(cfg["reg_ids"])
    paths = sorted(cfg["paths"])
    instances = sorted(cfg["instances"])
    handles = sorted(cfg["handles"])

    reg_table = Fn(
        (
            r,
            Fn(
                (p, tuple(st["reg_table"].get(r, {}).get(p, []))) for p in paths
            ),
        )
        for r in reg_ids
    )
    htable = Fn(
        (
            inst,
            Fn(
                (
                    h,
                    {
                        "present": bool(st["htable"][inst][str(h)]["present"]),
                        "obj": st["htable"][inst][str(h)]["obj"],
                        "iface": st["htable"][inst][str(h)]["iface"],
                        "ext": tuple(st["htable"][inst][str(h)]["ext"]),
                        "access": st["htable"][inst][str(h)]["access"],
                        "term": st["htable"][inst][str(h)]["term"],
                    },
                )
                for h in handles
            ),
        )
        for inst in instances
    )
    return {
        "regTable": reg_table,
        "usedRegs": frozenset(st["used_regs"]),
        "retiredRegs": frozenset(st["retired_regs"]),
        "removedEntries": frozenset(tuple(x) for x in st["removed_entries"]),
        "servingReg": st["serving_reg"],
        "prevReg": st["prev_reg"],
        "trialReg": st["trial_reg"],
        "updatePhase": st["update_phase"],
        "stepActive": bool(st["step_active"]),
        "stepReg": st["step_reg"],
        "stepCallRegs": frozenset(st["step_call_regs"]),
        "stepDispatches": frozenset(tuple(x) for x in st["step_dispatches"]),
        "inCall": Fn((inst, bool(st["in_call"][inst])) for inst in instances),
        "callTarget": Fn(
            (inst, tuple(st["call_target"][inst])) for inst in instances
        ),
        "htable": htable,
    }


def step_action(rec, view):
    act = rec["action"]
    args = rec.get("args", {})
    refused = bool(rec.get("refused", False))
    base = {"check": True, "view": view}
    if act in (
        "BeginStep",
        "EndStep",
        "AbortPrepare",
        "Commit",
        "Rollback",
        "Same",
    ):
        base["act"] = act
        return base
    if act == "Switch":
        base["act"] = "SwitchRefused" if refused else "Switch"
        return base
    if act == "Invoke":
        base.update(
            {
                "act": "InvokeRefused" if refused else "Invoke",
                "i": args["i"],
                "k": args["k"],
            }
        )
        return base
    if act == "EndCall":
        base.update({"act": "EndCall", "i": args["i"]})
        return base
    if act == "Lend":
        base.update(
            {
                "act": "Lend",
                "i": args["i"],
                "h": args["h"],
                "o": args["o"],
                "ext": tuple(args["ext"]),
                "acc": args["acc"],
                "t": args["t"],
            }
        )
        return base
    if act == "Derive":
        base.update(
            {
                "act": "DeriveRefused" if refused else "Derive",
                "i": args["i"],
                "src": args["src"],
                "ext": tuple(args["ext"]),
                "acc": args["acc"],
            }
        )
        if not refused:
            base["hNew"] = args["h_new"]
        return base
    if act in ("Downgrade", "Release"):
        base.update(
            {
                "act": f"{act}Refused" if refused else act,
                "i": args["i"],
                "h": args["h"],
            }
        )
        return base
    if act == "BaseCall1":
        base.update(
            {
                "act": "BaseCall1Refused" if refused else "BaseCall1",
                "i": args["i"],
                "iface": args["iface"],
                "h1": args["h1"],
                "a1": args["a1"],
            }
        )
        return base
    if act == "BaseCall2":
        base.update(
            {
                "act": "BaseCall2Refused" if refused else "BaseCall2",
                "i": args["i"],
                "iface": args["iface"],
                "h1": args["h1"],
                "a1": args["a1"],
                "h2": args["h2"],
                "a2": args["a2"],
            }
        )
        return base
    if act == "Prepare":
        base.update({"act": "Prepare", "r": args["r"]})
        return base
    if act == "Register":
        base.update(
            {
                "act": "RegisterRefused" if refused else "Register",
                "p": args["p"],
                "m": args["m"],
            }
        )
        return base
    if act == "Unregister":
        base.update(
            {
                "act": "UnregisterRefused" if refused else "Unregister",
                "k": args["k"],
            }
        )
        return base
    raise ValueError(f"unknown Registry trace action: {act}")


def build_module(cfg, start, steps):
    paths = sorted(cfg["paths"])
    objects = sorted(cfg["objects"])
    depth = Fn((p, p.count("/") + 1) for p in paths)
    covers = Fn(
        (p, frozenset(k for k in paths if k == p or k.startswith(p + "/")))
        for p in paths
    )
    init_table = Fn((p, tuple(cfg["init_table"].get(p, []))) for p in paths)
    base_table = Fn((p, tuple(cfg["base_table"].get(p, []))) for p in paths)
    obj_iface = Fn((o, cfg["obj_iface"][o]) for o in objects)
    obj_extent = Fn((o, tuple(cfg["obj_extent"][o])) for o in objects)

    defs = {
        "TInstances": tla(frozenset(cfg["instances"])),
        "TObjects": tla(frozenset(objects)),
        "TSharedObjs": tla(frozenset(cfg["shared_objs"])),
        "TInterfaces": tla(frozenset(cfg["interfaces"])),
        "TObjIface": obj_iface.tla(),
        "TExtents": tla(frozenset(tuple(e) for e in cfg["extents"])),
        "TObjExtent": obj_extent.tla(),
        "THandles": tla(frozenset(cfg["handles"])),
        "TPaths": tla(frozenset(paths)),
        "TDepth": depth.tla(),
        "TCovers": covers.tla(),
        "TRegIds": tla(frozenset(cfg["reg_ids"])),
        "TInitReg": tla(cfg["init_reg"]),
        "TInitTable": init_table.tla(),
        "TBaseTable": base_table.tla(),
        "TImpls": tla(frozenset(cfg["impls"])),
        "TMaxStack": str(cfg["max_stack"]),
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
    text = f"---- MODULE TraceRun ----\nEXTENDS RegistryTrace\n{body}\n====\n"

    constants = [
        ("Instances", "TInstances"),
        ("Objects", "TObjects"),
        ("SharedObjs", "TSharedObjs"),
        ("Interfaces", "TInterfaces"),
        ("ObjIface", "TObjIface"),
        ("Extents", "TExtents"),
        ("ObjExtent", "TObjExtent"),
        ("Handles", "THandles"),
        ("Paths", "TPaths"),
        ("Depth", "TDepth"),
        ("Covers", "TCovers"),
        ("RegIds", "TRegIds"),
        ("InitReg", "TInitReg"),
        ("InitTable", "TInitTable"),
        ("BaseTable", "TBaseTable"),
        ("Impls", "TImpls"),
        ("MaxStack", "TMaxStack"),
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
        "    R5_UnregisterFallback",
        "POSTCONDITION Accepted",
        "CHECK_DEADLOCK FALSE",
    ]
    return text, "\n".join(cfg_lines) + "\n"


def check_file(path, work_root, tlc):
    lines = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    header = lines[0]
    assert header["kind"] == "init" and header["machine"] == "registry", (
        f"bad header in {path}"
    )
    cfg = header["config"]
    expect_accept = bool(header.get("expect_accept", True))
    scenario = header.get("scenario", path.stem)
    start = format_view(cfg, header["state"])
    steps = [
        step_action(rec, format_view(cfg, rec["state"])) for rec in lines[1:]
    ]

    work = work_root / scenario
    work.mkdir(parents=True, exist_ok=True)
    text, tlc_cfg = build_module(cfg, start, steps)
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
    actions_covered = sorted(
        {
            rec["action"] + ("(refused)" if rec.get("refused") else "")
            for rec in lines[1:]
        }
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
        if depth > 0 and depth <= len(steps):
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
        "actions": actions_covered,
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
        "export_registry_traces",
        "--",
        "--exact",
    ]
    res = subprocess.run(
        cmd, cwd=repo_root, env=env, capture_output=True, text=True
    )
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        raise SystemExit(
            f"failed to export registry traces (exit {res.returncode})"
        )


def main():
    here = Path(__file__).resolve().parent
    repo_root = here.parents[3]
    default_work = (
        repo_root
        / "artifacts"
        / "verification"
        / "registry"
        / "trace-alignment"
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="JSONL file or directory of traces",
    )
    parser.add_argument("--work", default=str(default_work))
    parser.add_argument("--tlc", default=str(here / "tlc.sh"))
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export fresh traces from evoserve-core first",
    )
    args = parser.parse_args()

    work_root = Path(args.work).resolve()
    if args.export or args.target is None:
        export_root = work_root / "exported"
        export_root.mkdir(parents=True, exist_ok=True)
        export_traces(repo_root, export_root)
        target = export_root / "registry"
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
        f"Registry trace alignment: {pos_ok}/{len(pos)} positive accepted "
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
