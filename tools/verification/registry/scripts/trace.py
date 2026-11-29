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

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tla_trace import Fn, render_trace_module, run_cli, tla  # noqa: E402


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


def build_module(cfg, lines):
    start = format_view(cfg, lines[0]["state"])
    steps = [
        step_action(rec, format_view(cfg, rec["state"])) for rec in lines[1:]
    ]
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
    text, cfg_text = render_trace_module(
        extends="RegistryTrace",
        defs=defs,
        steps=steps,
        constants=constants,
        invariants=("TypeOK", "Safety"),
        properties=("R5_UnregisterFallback",),
    )
    return text, cfg_text, steps


def main():
    run_cli(
        script_path=Path(__file__),
        machine="registry",
        artifact_subdir="registry",
        export_test="export_registry_traces",
        display_name="Registry",
        build_run=build_module,
        include_actions=True,
    )


if __name__ == "__main__":
    main()
