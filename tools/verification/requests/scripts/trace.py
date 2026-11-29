#!/usr/bin/env python3
"""Check `evoserve-core` `Requests` traces against `Requests.tla`.

Verifies JSONL runs via `model/RequestsTrace.tla` and TLC.

Usage:
    trace.py [TRACE_OR_DIR] [--work DIR] [--tlc TLC_SH] [--export]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tla_trace import Fn, render_trace_module, run_cli, tla  # noqa: E402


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
    text, cfg_text = render_trace_module(
        extends="RequestsTrace",
        defs=defs,
        steps=steps,
        constants=constants,
        invariants=("TypeOK", "Safety"),
        properties=("Q2_TokensAppendOnly",),
    )
    return text, cfg_text, steps


def main():
    run_cli(
        script_path=Path(__file__),
        machine="requests",
        artifact_subdir="requests",
        export_test="export_requests_traces",
        display_name="Requests",
        build_run=build_module,
    )


if __name__ == "__main__":
    main()
