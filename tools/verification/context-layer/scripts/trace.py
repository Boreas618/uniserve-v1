#!/usr/bin/env python3
"""Check `hlse-core` `Contexts` runs against `Contexts.tla` with TLC.

`core/tests/trace_alignment.rs` (`export_contexts_traces`) records runs of the
implementation as JSONL: the configuration and initial state, then per input
its arguments, whether it was refused, and the executable state it left. Each
run is checked as one behaviour of `model/ContextsTrace.tla`, which takes the
unmodified `Contexts.tla` action every input names, matches its `View` to the
recorded state, tracks the ghost contents itself and checks every invariant
and action property of `ContextSafety.tla`. A positive run must be accepted; a
tampered negative run must be rejected.

Usage:
    trace.py [TRACE_OR_DIR] [--work DIR] [--tlc TLC_SH] [--jobs N] [--export]

With no TRACE_OR_DIR (or with --export) the runs are exported first, into
WORK/exported. Environment:
    TLC_WORKERS       TLC worker threads per run (default 1)
    TLC_HEAP          Java heap per run (default 4g)
    CARGO_TARGET_DIR  the export's target directory (target/trace-align)
    HLSE_TOOLS_DIR, TLA_TOOLS  where `tlc.sh` finds the TLA+ tools
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tla_trace import Fn, render_trace_module, run_cli, tla  # noqa: E402

# The configuration of every run: the model's invariants, action properties
# and the postcondition that the whole run is a behaviour of the model.
INVARIANTS = (
    "TypeOK Coherent Retained Keyed Snapshotted Isolated Placement Reserved "
    "Published Released Filled Handed Windowed SaltIsolated TierKeyed TailPrivate OneSnapshot"
)
PROPERTIES = "HandoffKeeps FaultKeeps Recorded"

# `Contexts.tla`'s `NextToken` for the runs: the driver's sampler.
NEXT_TOKEN = (
    "TNextToken(s) == "
    "((Len(s) + (IF Len(s) = 0 THEN 0 ELSE s[Len(s)])) % 4) + 1"
)


def req_name(r):
    return f"r{r}"


def grp_name(g):
    return f"g{g}"


def tokens(raw):
    return tuple(int(t) for t in raw)


# The exported runs' requests carry no isolation key: each is the empty salt,
# whose TLA value is the empty string.
SALT = ""


def model_key(raw, ctx_names):
    """A key as `Contexts.tla` states it.

    `<<ver, context, form, tokens, salt>>`.
    """
    return (
        int(raw["ver"]),
        ctx_names[int(raw["ctx"])],
        raw["form"],
        tokens(raw["tokens"]),
        SALT,
    )


def cell(raw, ctx_names):
    """A cell: `None`, `Own` or `Ref(key)` of `Contexts.tla`."""
    if raw == "none":
        return ("none",)
    if raw == "own":
        return ("own",)
    return ("ref", model_key(raw["ref"], ctx_names))


def step_view(raw):
    """A step in flight as `ContextsTrace.tla`'s `StepView` states it."""
    return {
        "bound": int(raw["bound"]),
        "placed": bool(raw["placed"]),
        "fwd": bool(raw["fwd"]),
        "base": int(raw["base"]),
        "top": int(raw["top"]),
        "m": int(raw["m"]),
        "out": tokens(raw["out"]),
    }


def view(cfg, st):
    """The recorded state as `ContextsTrace.tla`'s `View`."""
    ctx_names = [d["name"] for d in cfg["contexts"]]
    slots = range(len(cfg["requests"]))

    def per_request(field, conv):
        return Fn((req_name(r), conv(st[field][r])) for r in slots)

    def per_context(row, conv):
        return Fn((name, conv(row[c])) for c, name in enumerate(ctx_names))

    return {
        "phase": per_request("phase", str),
        "rec": per_request("rec", tokens),
        "n": per_request("n", int),
        "published": per_request("published", int),
        "grp": per_request("grp", grp_name),
        "tab": per_request(
            "tab",
            lambda rows: per_context(
                rows, lambda row: tuple(cell(x, ctx_names) for x in row)
            ),
        ),
        "live": per_request("live", lambda row: per_context(row, bool)),
        "steps": per_request(
            "steps", lambda steps: tuple(step_view(s) for s in steps)
        ),
        "shared": frozenset(
            (grp_name(e["g"]), model_key(e["key"], ctx_names))
            for e in st["shared"]
        ),
        "tier": frozenset(model_key(k, ctx_names) for k in st["tier"]),
        "ver": int(st["ver"]),
        "publishing": bool(st["publishing"]),
        "faults": int(st["faults"]),
        "moves": int(st["moves"]),
        "preempts": int(st["preempts"]),
        "forgets": int(st["forgets"]),
    }


def action(cfg, rec):
    """One recorded input as a `ContextsTrace.tla` run record."""
    ctx_names = [d["name"] for d in cfg["contexts"]]
    name = rec["action"]
    args = rec.get("args", {})
    out = {}
    if rec["refused"]:
        out["act"] = "Refused"
        out["input"] = name
    elif name == "Learned" and args["known"]:
        out["act"] = "Named"
    else:
        out["act"] = name

    for field, value in args.items():
        if field == "r":
            out["r"] = req_name(value)
        elif field == "g":
            out["g"] = grp_name(value)
        elif field == "key":
            out["key"] = model_key(value, ctx_names)
        elif field == "tokens":
            out["tokens"] = len(value)
        elif field == "snapshots":
            out["snaps"] = frozenset(ctx_names[c] for c in value)
        elif field in ("bound", "through", "stale", "known", "named", "ver", "publishing"):
            out[field] = value
    out["view"] = view(cfg, rec["state"])
    return out


def build_module(cfg, lines):
    """The TLA+ module and TLC configuration that check one recorded run."""
    ctx = cfg["contexts"]
    reqs = cfg["requests"]
    groups = range(int(cfg["groups"]))
    steps = [action(cfg, rec) for rec in lines[1:]]

    # Bounds the run never reaches, so that none disables an action it took.
    def bound(field):
        return str(max(int(rec["state"][field]) for rec in lines) + 1)

    def per_context(field, conv):
        return Fn((d["name"], conv(d[field])) for d in ctx).tla()

    defs = {
        "TRequests": tla(frozenset(req_name(r) for r in range(len(reqs)))),
        "TPrompt": Fn(
            (req_name(r), tokens(q["prompt"])) for r, q in enumerate(reqs)
        ).tla(),
        "TVocab": tla(frozenset(int(v) for v in cfg["vocab"])),
        "TB": str(int(cfg["b"])),
        "TMaxLen": str(int(cfg["max_len"])),
        "TMaxBound": str(int(cfg["max_bound"])),
        "TMaxInFlight": str(int(cfg["max_in_flight"])),
        "TContexts": tla(frozenset(d["name"] for d in ctx)),
        "TKind": per_context("kind", str),
        "TWindow": per_context("window", int),
        "TByContent": per_context("by_content", bool),
        "TAhead": per_context("ahead", int),
        "TAfter": per_context("after", int),
        "TGroups": tla(frozenset(grp_name(g) for g in groups)),
        "TSalt": Fn((req_name(r), SALT) for r in range(len(reqs))).tla(),
        "THome": Fn(
            (req_name(r), grp_name(q["home"])) for r, q in enumerate(reqs)
        ).tla(),
        "TMaxVersions": str(max(int(bound("ver")), 2)),
        "TMaxReplaces": str(
            sum(1 for rec in lines[1:] if rec["action"] == "Replace") + 1
        ),
        "TMaxFaults": bound("faults"),
        "TMaxMoves": bound("moves"),
        "TMaxPreempts": bound("preempts"),
        "TMaxForgets": bound("forgets"),
        "TMaxTier": str(max(len(rec["state"]["tier"]) for rec in lines) + 1),
        # Every request of a run may import: the runs state which do.
        "TImports": tla(frozenset(req_name(r) for r in range(len(reqs)))),
        # The exported runs' requests read the prefix cache (none skips reading).
        "TSkipReading": "{}",
        # ... and write it (none writes nothing).
        "TNoWrite": "{}",
        "TCanPause": "TRUE",
        "THazards": "{}",
        "TStart": tla(view(cfg, lines[0]["state"])),
        "TRunLength": str(len(steps)),
    }
    constants = [
        (c, f"T{c}")
        for c in (
            "Requests Prompt Salt Vocab B MaxLen MaxBound MaxInFlight Contexts "
            "Kind Window ByContent Ahead After Groups Home MaxVersions MaxReplaces "
            "MaxFaults MaxMoves MaxPreempts MaxForgets MaxTier Imports "
            "SkipReading NoWrite CanPause Hazards RunLength"
        ).split()
    ]
    constants += [
        ("NextToken", "TNextToken"),
        ("RunAt", "TRunAt"),
        ("TraceStart", "TStart"),
    ]
    text, config = render_trace_module(
        extends="ContextsTrace",
        defs=defs,
        steps=steps,
        constants=constants,
        invariants=INVARIANTS.split(),
        properties=PROPERTIES.split(),
        postcondition="TraceAccepted",
        empty_step='[act |-> "Refused"]',
        extra_defs=(NEXT_TOKEN,),
    )
    return text, config, steps


def format_failure(depth, _steps, _lines, first_err):
    return f"stopped after input {depth - 1}; {first_err}"


def main():
    run_cli(
        script_path=Path(__file__),
        machine="contexts",
        artifact_subdir="context-layer",
        export_test="export_contexts_traces",
        display_name="Contexts",
        build_run=build_module,
        default_heap="4g",
        default_jobs=8,
        count_label="inputs",
        format_failure=format_failure,
    )


if __name__ == "__main__":
    main()
