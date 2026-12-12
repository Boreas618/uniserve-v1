#!/usr/bin/env python3
"""The shipped updater driven through TLC behaviours of the convergence model.

For each configuration of the updater (`CONFIGS`), TLC simulates behaviours of
`Convergence.tla`; every step of a behaviour that gives the daemon an input (`Apply`, `Decide`,
`Wake`, `TakeEnd`, `RetainWeights`) becomes that input in the model's terms, and
every step that moves a command (`Receive`, `Undeliver`) moves it in the driver too.
`scripts/replay.rs` takes those inputs on the shipped `core/src/updater/` machine, compiled
alone with `collections` and `machine`: it holds each effect the machine gives until the
behaviour ends it and makes the end by consuming the effect, as a backend does, and writes each
transition `(pre, input, out, post)` in the model's terms. One TLC evaluation per configuration
then checks, for every transition, that it is a step of `Updater.tla` (`Act` computes `post` and
`out` from `pre` and `input`, and `Allowed` holds) and that `pre` and `post` are the daemon
states the behaviour went through (its `d` before and after the step).

`MC_Revisions` is replayed on a revision state directory on disk following the rules of
`backends/daemon/src/package/revision.rs` and `node/serve.rs`, checking each step's `cur`,
`revs`, `ended`, `serves` and `leader` and the C1 invariants.

Prints one line per configuration and exits non-zero when a behaviour cannot be replayed or a
transition differs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
VERIF_DIR = MODEL_DIR.parent
REPO = VERIF_DIR.parents[1]

if str(VERIF_DIR) not in sys.path:
    sys.path.insert(0, str(VERIF_DIR))
import tool_paths  # noqa: E402

shared_drive = tool_paths.load_module("_shared_tlc_drive", VERIF_DIR / "tlc_drive.py")
tlc_sim = tool_paths.load_module("_shared_tlc_sim", VERIF_DIR / "tlc_sim.py")
convergence_steps = tool_paths.load_module("_convergence_steps", HERE / "steps.py")

# The configurations of the updater: (configuration, behaviours, steps of each).
CONFIGS: tuple[tuple[str, int, int], ...] = (
    ("MC_Generation", 20, 60),
    ("MC_GenerationUndeliver", 100, 60),
    ("MC_GenerationTwice", 100, 80),
    ("MC_GenerationQuiet", 100, 80),
    ("MC_GenerationWake", 15, 60),
    ("MC_Program", 20, 50),
    ("MC_Epoch", 20, 80),
    ("MC_EpochFaults", 20, 80),
    ("MC_Shared", 20, 80),
    ("MC_Replicas", 20, 80),
    ("MC_Unproven", 20, 60),
    ("MC_UnprovenTarget", 100, 60),
    ("MC_Recovery", 20, 60),
    ("MC_Steer", 20, 80),
    ("MC_GenerationTwiceUndeliver", 100, 80),
)
REVISIONS = ("MC_Revisions", 20, 30)

# The daemon's inputs, by the action of `Convergence.tla` that takes them.
DAEMON_ACTIONS = {
    "Apply",
    "Decide",
    "FirstRollback",
    "Steer",
    "Wake",
    "TakeEnd",
    "RetainWeights",
    "RetireKept",
}


# ---------------------------------------------------------------------------------------------
# TLC behaviours and the configuration's constants
# ---------------------------------------------------------------------------------------------


def simulate(
    config: str, num: int, depth: int, seed: int, work: Path
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """`num` behaviours of `config` and the constants the driver needs.

    The constants (`Plan`, `Retention`, `Recs0`) are printed as TLC starts by a module that
    extends the configuration.
    """
    java = tlc_sim.find_java()
    jar = tlc_sim.TLA_TOOLS / "tla2tools.jar"
    run = work / f"sim-{config}"
    run.mkdir(parents=True, exist_ok=True)
    name = f"Drive{config.replace('_', '')}"
    (run / f"{name}.tla").write_text(
        f"---- MODULE {name} ----\nEXTENDS {config}\n"
        f'ASSUME PrintT(<<"constants", [plan |-> Plan, retention |-> Retention, recs |-> Recs0,\n'
        f'                              info |-> Info, relaunch |-> Relaunch]>>)\n'
        "====\n"
    )
    (run / f"{name}.cfg").write_text(
        (MODEL_DIR / "configs" / f"{config}.cfg").read_text()
    )
    library = ":".join(
        str(MODEL_DIR / d) for d in ("configs", "model", "properties")
    )
    res = subprocess.run(
        [
            java,
            "-XX:+UseParallelGC",
            "-Xmx4g",
            f"-DTLA-Library={library}",
            "-cp",
            str(jar),
            "tlc2.TLC",
            "-config",
            f"{name}.cfg",
            "-simulate",
            f"num={num},file={run / 'trace'}",
            "-depth",
            str(depth),
            "-seed",
            str(seed),
            "-workers",
            "1",
            "-metadir",
            str(run / "meta"),
            f"{name}.tla",
        ],
        cwd=run,
        capture_output=True,
        text=True,
    )
    # TLC prints the value over several lines, each after the first indented.
    lines = res.stdout.splitlines()
    start = next(
        (
            i
            for i, x in enumerate(lines)
            if x.replace(" ", "").startswith('<<"constants"')
        ),
        None,
    )
    if start is None:
        raise RuntimeError(
            f"{config}: TLC printed no constants (rc={res.returncode}):\n{res.stdout[-3000:]}"
        )
    end = start + 1
    while end < len(lines) and lines[end][:1].isspace():
        end += 1
    constants = tlc_sim.parse_tla_value("\n".join(lines[start:end]))[1]
    files = sorted(p for p in run.iterdir() if p.name.startswith("trace"))
    if not files:
        raise RuntimeError(
            f"{config}: TLC simulated no behaviour:\n{res.stdout[-3000:]}"
        )
    return constants, [tlc_sim.parse_trace_file(f) for f in files]


# Fields whose numbers name hosts, alone or in a list.
HOST_FIELDS = {"host"}
HOST_LIST_FIELDS = {"hosts", "rhosts", "growHosts"}


def host(n: int) -> str:
    return f"h{n}"


def model_json(value: Any, key: str | None = None) -> Any:
    """A TLC value in the model's terms as the driver reads them.

    Sets and sequences become lists, host numbers their names.
    """
    if isinstance(value, dict) and "$set" in value:
        items = value["$set"]
        if key in HOST_LIST_FIELDS:
            return [host(x) for x in items]
        return [model_json(x) for x in items]
    if isinstance(value, dict) and "$fn" in value:
        return {str(k): model_json(v) for k, v in value["$fn"]}
    if isinstance(value, dict):
        return {k: model_json(v, k) for k, v in value.items()}
    if isinstance(value, list):
        if key in HOST_LIST_FIELDS:
            return [host(x) for x in value]
        return [model_json(x) for x in value]
    if key in HOST_FIELDS and isinstance(value, int):
        return host(value)
    return value


def tlc_text(value: Any) -> str:
    """A parsed TLC value written back as a TLA+ expression."""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "<<" + ", ".join(tlc_text(x) for x in value) + ">>"
    if isinstance(value, dict) and "$set" in value:
        return "{" + ", ".join(tlc_text(x) for x in value["$set"]) + "}"
    if isinstance(value, dict) and "$fn" in value:
        if not value["$fn"]:
            return "[x \\in {} |-> 0]"
        return (
            "("
            + " @@ ".join(
                f"({tlc_text(k)} :> {tlc_text(v)})" for k, v in value["$fn"]
            )
            + ")"
        )
    if isinstance(value, dict):
        return (
            "["
            + ", ".join(f"{k} |-> {tlc_text(v)}" for k, v in value.items())
            + "]"
        )
    raise ValueError(f"no TLA+ form for {value!r}")


def appended(before: Any, after: Any) -> list[Any]:
    """What a step appended to each executor's queue of effects."""

    def pairs(v: Any) -> dict[Any, list[Any]]:
        if isinstance(v, dict) and "$fn" in v:
            return dict(v["$fn"])
        return dict(enumerate(v, start=1))

    old, new = pairs(before), pairs(after)
    return [m for x in new for m in new[x][len(old.get(x, [])) :]]


def daemon_input(
    action: str,
    args: list[Any],
    pre: dict[str, Any],
    post: dict[str, Any],
    constants: dict[str, Any],
) -> dict[str, Any]:
    """The daemon's input the step of `action` took, in the model's terms."""
    if action == "Apply":
        return model_json(constants["plan"][pre["next"] - 1])
    if action == "Decide":
        return {"k": args[0]}
    if action == "FirstRollback":
        # `MC_GenerationQuiet`'s operator rollback of its first update.
        return {"k": "rollback"}
    if action == "Steer":
        # The step options the step set.
        return model_json(args[0])
    if action == "Wake":
        a = len(pre["hellos"]) - len(post["hellos"])
        b = len(pre["reports"]) - len(post["reports"])
        c = len(pre["exits"]) - len(post["exits"])
        events = pre["hellos"][:a] + pre["reports"][:b] + pre["exits"][:c]
        return {"k": "advance", "events": model_json(events)}
    if action == "TakeEnd":
        return model_json(pre["replies"][0])
    if action == "RetainWeights":
        retention = constants["retention"]
        engines = retention["engines"]
        stopped = {
            m["launch"]
            for m in appended(pre["asks"], post["asks"])
            if m["k"] == "stop"
        }
        return {
            "k": "retain",
            "engines": engines,
            "reaped": sorted(set(engines) - stopped),
            "epochs": retention["epochs"],
            "hosts": [host(x) for x in retention["hosts"]],
        }
    if action == "RetireKept":
        return retire_input(pre, constants)
    raise ValueError(f"{action} gives the daemon no input")


def function(value: Any) -> dict[Any, Any]:
    """A TLC function as a dictionary, a sequence's indices counting from 1."""
    if isinstance(value, dict) and "$fn" in value:
        return dict(value["$fn"])
    return dict(enumerate(value, start=1))


def members(value: Any) -> list[Any]:
    """The elements of a TLC set or sequence."""
    if isinstance(value, dict) and "$set" in value:
        return list(value["$set"])
    return list(value)


def retire_input(pre: dict[str, Any], constants: dict[str, Any]) -> dict[str, Any]:
    """The serving layout the leader states for a retirement (`Convergence.tla` `RetireKept`):
    every live engine of the epoch its replica routes to, with the scopes the plan states for its
    launch (as a serving engine, a bystander or a target) or for the launch it was started again in
    the place of, and the hosts of those engines and of the engines of the epochs to retire."""
    info = function(constants["info"])
    relaunch = function(constants["relaunch"])
    eng = function(pre["eng"])
    route = function(pre["route"])

    def plan_scopes(launch: int) -> list[Any]:
        scopes: set[Any] = set()
        for update in constants["plan"]:
            engines = (
                members(update.get("nodes", []))
                + members(update.get("bystanders", []))
                + members(update.get("launches", []))
            )
            for node in engines:
                if node["launch"] == launch:
                    scopes.update(members(node["scopes"]))
        return sorted(scopes)

    def scopes_of(launch: int) -> list[Any]:
        origins = [p for p, l in relaunch.items() if l == launch]
        return plan_scopes(origins[0] if origins else launch)

    serving = sorted(
        l for l, x in info.items()
        if eng[l]["life"] == "serving" and route[x["replica"]] == x["epoch"]
    )
    nodes = [
        {"launch": l, "host": host(info[l]["host"]), "head": info[l]["head"],
         "layout": info[l]["layout"], "epoch": info[l]["epoch"], "scopes": scopes_of(l),
         "gen": 0, "shares": "none"}
        for l in serving
    ]
    retiring = set(members(pre["d"]["retire"]))
    hosts = {info[l]["host"] for l in serving} | {
        x["host"] for x in info.values() if x["epoch"] in retiring
    }
    return {"k": "retire", "nodes": nodes, "hosts": [host(h) for h in sorted(hosts)]}


def replay_steps(
    behaviour: list[dict[str, Any]], constants: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[int, tuple[Any, Any]]]:
    """The driver's steps for `behaviour`, and the daemon states before and after each input."""
    steps: list[dict[str, Any]] = []
    states: dict[int, tuple[Any, Any]] = {}
    for prev, step in zip(behaviour, behaviour[1:]):
        action, args = step["action"], step["args"]
        pre, post = prev["state"], step["state"]
        if action in DAEMON_ACTIONS:
            steps.append(
                {
                    "kind": "input",
                    "index": step["index"],
                    "input": daemon_input(action, args, pre, post, constants),
                }
            )
            states[step["index"]] = (pre["d"], post["d"])
        elif action == "Receive":
            steps.append({"kind": "receive", "launch": args[0]})
        elif action == "Undeliver":
            steps.append({"kind": "undeliver", "launch": args[0]})
    return steps, states


def records(recs: Any) -> list[dict[str, Any]]:
    """`Recs0` as the driver adopts it."""
    pairs = (
        recs["$fn"]
        if isinstance(recs, dict) and "$fn" in recs
        else list(enumerate(recs, start=1))
    )
    return [dict(r, epoch=e) for e, r in pairs]


# ---------------------------------------------------------------------------------------------
# The check of the transitions against `Updater.tla` and the behaviour
# ---------------------------------------------------------------------------------------------


def check(config: str, transitions: list[dict[str, Any]], work: Path) -> int:
    """Checks every transition in one TLC evaluation; returns the number that differ."""
    hosts = {host(n): n for n in range(1, 10)}
    rows = []
    for t in transitions:
        rows.append(
            "[pre |-> "
            + convergence_steps.tla(t["pre"], hosts)
            + ", input |-> "
            + convergence_steps.tla(t["input"], hosts)
            + ", out |-> "
            + convergence_steps.tla(t["out"], hosts)
            + ", post |-> "
            + convergence_steps.tla(t["post"], hosts)
            + ", tpre |-> "
            + tlc_text(t["tpre"])
            + ", tpost |-> "
            + tlc_text(t["tpost"])
            + "]"
        )
    name = f"Drive{config.replace('_', '')}Check"
    (work / f"{name}.tla").write_text(f"""---- MODULE {name} ----
EXTENDS Updater
T == <<
{("," + chr(10)).join(rows)}
>>
Agrees(t) == LET a == Act(t.pre, t.input)
             IN Allowed(t.pre, t.input) /\\ a.d = t.post /\\ a.out = t.out /\\ t.pre = t.tpre /\\ t.post = t.tpost
Bad == {{i \\in DOMAIN T : ~Agrees(T[i])}}
First == CHOOSE i \\in Bad : \\A j \\in Bad : i <= j
Differs == LET t == T[First]
               a == Act(t.pre, t.input)
           IN <<"differs", First, "allowed", Allowed(t.pre, t.input),
                "step", {{f \\in DOMAIN t.post : a.d[f] # t.post[f]}}, "out", a.out = t.out,
                "pre", {{f \\in DOMAIN t.pre : t.pre[f] # t.tpre[f]}},
                "post", {{f \\in DOMAIN t.post : t.post[f] # t.tpost[f]}}>>
ASSUME PrintT(<<"bad", Cardinality(Bad)>>)
ASSUME Bad = {{}} \\/ PrintT(Differs)
VARIABLE x
Init == x = 0
Next == x' = x
====
""")
    (work / f"{name}.cfg").write_text(
        "CONSTANT Hazards = {}\nINIT Init\nNEXT Next\n"
    )
    res = subprocess.run(
        [
            tlc_sim.find_java(),
            "-Xmx16g",
            f"-DTLA-Library={MODEL_DIR / 'model'}",
            "-cp",
            str(tlc_sim.TLA_TOOLS / "tla2tools.jar"),
            "tlc2.TLC",
            "-workers",
            "1",
            "-metadir",
            str(work / f"states-{name}"),
            "-config",
            f"{name}.cfg",
            f"{name}.tla",
        ],
        cwd=work,
        capture_output=True,
        text=True,
    )
    counted = [
        x
        for x in res.stdout.splitlines()
        if x.replace(" ", "").startswith('<<"bad"')
    ]
    if not counted:
        print(
            f"FAIL  tlc->rust {config}: TLC did not evaluate the transitions:\n{res.stdout[-3000:]}"
        )
        return max(1, len(transitions))
    bad = int(counted[0].split(",")[1].strip(" >"))
    if bad:
        differs = [
            x
            for x in res.stdout.splitlines()
            if x.replace(" ", "").startswith('<<"differs"')
        ]
        print(
            f"FAIL  tlc->rust {config}: {bad} of {len(transitions)} transitions differ; "
            + (differs[0][:2000] if differs else "")
        )
        first = int(differs[0].split(",")[1]) if differs else 1
        print(
            "      input: " + json.dumps(transitions[first - 1]["input"])[:600]
        )
    return bad


# ---------------------------------------------------------------------------------------------
# The driver
# ---------------------------------------------------------------------------------------------

DRIVER_MAIN_RS = r"""
fn main() {
    let mode = std::env::args().nth(1).expect("mode: convergence|revisions");
    let json_path = std::env::args().nth(2).expect("the behaviours' JSON");
    let out_path = std::env::args().nth(3).expect("the transitions' file or the state directory");
    let raw = fs::read_to_string(&json_path).expect("the behaviours are read");
    let root = JsonValue::parse(&raw).expect("valid behaviours JSON");
    match mode.as_str() {
        "convergence" => run_convergence(&root, Path::new(&out_path)),
        "revisions" => run_revisions_replay(&root, Path::new(&out_path)),
        other => panic!("unknown mode {other:?}"),
    }
}
"""


def driver_source() -> str:
    revisions = (HERE / "revisions.rs").read_text()
    return (HERE / "replay.rs").read_text() + revisions + DRIVER_MAIN_RS


def compile_driver(work: Path) -> Path:
    spec = shared_drive.ReplaySpec(
        name="convergence",
        model_dir="tools/verification/convergence",
        configs=(),
        driver_rs=driver_source(),
    )
    return shared_drive.compile_driver(spec, work)


def run_config(
    drv: Path, config: str, num: int, depth: int, seed: int, work: Path
) -> tuple[int, int]:
    """Replays `num` behaviours of `config`; returns (transitions checked, transitions that differ)."""
    constants, behaviours = simulate(config, num, depth, seed, work)
    traces = []
    states: list[dict[int, tuple[Any, Any]]] = []
    for behaviour in behaviours:
        steps, at = replay_steps(behaviour, constants)
        traces.append({"recs": records(constants["recs"]), "steps": steps})
        states.append(at)
    sim_json = work / f"{config}.json"
    sim_json.write_text(json.dumps({"config": config, "traces": traces}))
    export = work / f"{config}.transitions.jsonl"
    res = subprocess.run(
        [str(drv), "convergence", str(sim_json), str(export)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        print(
            f"FAIL  tlc->rust {config}: the replay stopped:\n{res.stderr[-3000:]}"
        )
        return 0, 1
    transitions = []
    for line in export.read_text().splitlines():
        if line.strip():
            t = json.loads(line)
            t["tpre"], t["tpost"] = states[t["trace"]][t["step"]]
            transitions.append(t)
    for t in transitions:
        for state in ("pre", "post"):
            t[state].setdefault("cur", 0)
            t[state].setdefault("revs", {})
    bad = check(config, transitions, work) if transitions else 0
    if not bad:
        kinds: dict[str, int] = {}
        for t in transitions:
            kinds[t["input"]["k"]] = kinds.get(t["input"]["k"], 0) + 1
        print(
            f"ok    tlc->rust {config}: {len(behaviours)} behaviours, {len(transitions)} transitions "
            f"({', '.join(f'{k} {n}' for k, n in sorted(kinds.items()))}), 0 differ"
        )
    return len(transitions), bad


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Drive the shipped updater through TLC behaviours of the convergence model."
    )
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="configurations to replay (default: all)",
    )
    args = ap.parse_args()

    rc = 0
    total = 0
    with tempfile.TemporaryDirectory(prefix="tlc-drive-convergence-") as tmp:
        work = Path(tmp)
        drv = compile_driver(work)
        for idx, (config, num, depth) in enumerate(CONFIGS):
            if args.only is not None and config not in args.only:
                continue
            checked, bad = run_config(
                drv, config, num, depth, args.seed + idx, work
            )
            total += checked
            if bad:
                rc = 1

        config, num, depth = REVISIONS
        if args.only is None or config in args.only:
            behaviours = tlc_sim.simulate(
                MODEL_DIR, config, num=num, depth=depth, seed=args.seed + 100
            )
            rev_json = work / f"{config}.json"
            rev_json.write_text(
                json.dumps({"config": config, "traces": behaviours})
            )
            state_dir = work / "revisions-fs"
            state_dir.mkdir()
            res = subprocess.run(
                [str(drv), "revisions", str(rev_json), str(state_dir)],
                capture_output=True,
                text=True,
            )
            if res.stdout.strip():
                print(res.stdout.strip())
            if res.returncode != 0:
                print(f"FAIL  tlc->rust {config}:\n{res.stderr[-3000:]}")
                rc = 1
    if rc == 0:
        print(
            f"ok    tlc->rust convergence: {total} daemon transitions, each a step of Updater.tla between the behaviour's states"
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
