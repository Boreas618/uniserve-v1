#!/usr/bin/env python3
"""Check `evoserve-core` `Contexts` runs against `Contexts.tla` with TLC.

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
    EVOSERVE_TOOLS_DIR, TLA_TOOLS  where `tlc.sh` finds the TLA+ tools
"""

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tool_paths  # noqa: E402  (the verification tools' shared discovery)

# The configuration of every run: the model's invariants, action properties
# and the postcondition that the whole run is a behaviour of the model.
INVARIANTS = (
    "TypeOK Coherent Retained Keyed Snapshotted Isolated Placement Reserved "
    "Published Released Filled Windowed SaltIsolated TierKeyed TailPrivate OneSnapshot"
)
PROPERTIES = "HandoffKeeps FaultKeeps Recorded"

# `Contexts.tla`'s `NextToken` for the runs: the driver's sampler.
NEXT_TOKEN = (
    "TNextToken(s) == "
    "((Len(s) + (IF Len(s) = 0 THEN 0 ELSE s[Len(s)])) % 4) + 1"
)


class Fn:
    """A TLA+ function given by its pairs (`k1 :> v1 @@ k2 :> v2`)."""

    def __init__(self, pairs):
        self.pairs = list(pairs)

    def tla(self):
        if not self.pairs:
            return "<<>>"
        body = " @@ ".join(f"{tla(k)} :> {tla(v)}" for k, v in self.pairs)
        return f"({body})"


def tla(value):
    """The TLA+ expression of a Python value."""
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
        fields = ", ".join(f"{k} |-> {tla(v)}" for k, v in value.items())
        return f"[{fields}]"
    raise TypeError(f"no TLA+ form for {value!r}")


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
        elif field in ("bound", "through", "stale", "known", "named"):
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
        "TMaxVersions": bound("ver"),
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
        "THazards": "{}",
        "TStart": tla(view(cfg, lines[0]["state"])),
        "TRunLength": str(len(steps)),
    }
    for index, step in enumerate(steps, 1):
        defs[f"TStep{index}"] = tla(step)

    # `RunAt(i)` as a balanced tree of comparisons, so TLC looks a record up
    # in logarithmic depth.
    def tree(low, high):
        if low == high:
            return f"TStep{low}"
        mid = (low + high) // 2
        return f"IF i <= {mid} THEN {tree(low, mid)} ELSE {tree(mid + 1, high)}"

    body = "\n".join(f"{name} == {value}" for name, value in defs.items())
    run_at = tree(1, len(steps)) if steps else '[act |-> "Refused"]'
    text = (
        "---- MODULE TraceRun ----\n"
        "EXTENDS ContextsTrace\n"
        f"{body}\n{NEXT_TOKEN}\nTRunAt(i) == {run_at}\n====\n"
    )

    constants = [
        (c, f"T{c}")
        for c in (
            "Requests Prompt Salt Vocab B MaxLen MaxBound MaxInFlight Contexts "
            "Kind Window ByContent Ahead After Groups Home MaxVersions "
            "MaxFaults MaxMoves MaxPreempts MaxForgets MaxTier Imports "
            "SkipReading NoWrite Hazards RunLength"
        ).split()
    ]
    constants += [
        ("NextToken", "TNextToken"),
        ("RunAt", "TRunAt"),
        ("TraceStart", "TStart"),
    ]
    config = "\n".join(
        [
            "SPECIFICATION TraceSpec",
            "CONSTANTS",
            *[f"    {k} <- {v}" for k, v in constants],
            "INVARIANTS",
            f"    {INVARIANTS}",
            "PROPERTIES",
            f"    {PROPERTIES}",
            "POSTCONDITION TraceAccepted",
            "CHECK_DEADLOCK FALSE",
        ]
    )
    return text, config + "\n", steps


def check_file(path, work_root, tlc):
    """Checks one recorded run with TLC and reports its verdict."""
    lines = [json.loads(line) for line in path.read_text().splitlines() if line]
    header = lines[0]
    if header.get("kind") != "init" or header.get("machine") != "contexts":
        raise SystemExit(f"{path}: not a Contexts run")
    expect_accept = bool(header.get("expect_accept", True))
    scenario = header.get("scenario", path.stem)

    text, config, steps = build_module(header["config"], lines)
    work = work_root / scenario
    work.mkdir(parents=True, exist_ok=True)
    (work / "TraceRun.tla").write_text(text)
    (work / "TraceRun.cfg").write_text(config)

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
    log = (
        log_path.read_text() if log_path.exists() else proc.stdout + proc.stderr
    )

    accepted = (
        proc.returncode == 0
        and "Model checking completed. No error has been found." in log
    )
    # A rejection is TLC finding the run is no behaviour of the model (the
    # postcondition) or one that breaks a property; anything else is an error
    # of the check itself.
    rejected = not accepted and bool(
        re.search(r"postcondition|is violated", log, re.IGNORECASE)
    )
    depth_match = re.search(
        r"The depth of the complete state graph search is (\d+)", log
    )
    depth = int(depth_match.group(1)) if depth_match else 0

    detail = ""
    if not accepted:
        errors = [ln for ln in log.splitlines() if ln.startswith("Error:")]
        first = errors[0] if errors else f"exit {proc.returncode}"
        if 0 < depth <= len(steps):
            detail = f"stopped after input {depth - 1}; {first}"
        else:
            detail = first

    ok = accepted if expect_accept else rejected
    verdict = "ACCEPTED" if accepted else "REJECTED" if rejected else "ERROR"
    kind = "pos" if expect_accept else "neg"
    print(
        f"{'ok  ' if ok else 'FAIL'} [{kind}] {scenario}: {verdict} "
        f"({len(steps)} inputs, depth {depth}) {detail}".rstrip(),
        flush=True,
    )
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
    """Records the runs of `export_contexts_traces` into `trace_root`."""
    target = trace_root / "context-layer"
    if target.is_dir():
        for stale in target.glob("*.jsonl"):
            stale.unlink()
    env = tool_paths.cargo_env()
    env.setdefault(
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
        raise SystemExit(f"exporting the runs failed (exit {res.returncode})")
    return target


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
    parser.add_argument(
        "--jobs", type=int, default=8, help="runs TLC checks at once"
    )
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    work_root = Path(args.work).resolve()
    if args.export or args.target is None:
        target = export_traces(repo_root, work_root / "exported")
    else:
        target = Path(args.target)

    files = [target] if target.is_file() else sorted(target.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl runs in {target}")

    # Each run is an independent TLC process with its own work directory.
    runs = work_root / "runs"
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda f: check_file(f, runs, args.tlc), files))

    pos = [r for r in results if r["expect_accept"]]
    neg = [r for r in results if not r["expect_accept"]]
    summary = (
        f"Contexts trace alignment: "
        f"{sum(r['ok'] for r in pos)}/{len(pos)} positive accepted "
        f"({sum(r['steps'] for r in pos)} inputs), "
        f"{sum(r['ok'] for r in neg)}/{len(neg)} negative rejected"
    )
    print(summary)
    (work_root / "summary.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2) + "\n"
    )
    sys.exit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
