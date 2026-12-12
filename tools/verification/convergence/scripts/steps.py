#!/usr/bin/env python3
"""Checks the implementation's transitions against the convergence model.

Every transition is ``(pre, input, out, post)`` in the model's terms (the daemon's state before
and after one input, and what it sent), and is a step of the model when ``Updater.tla`` computes
``post`` and ``out`` from ``pre`` and ``input`` (``Act``) and allows the input (``Allowed``). An
effect's end is an input of its own (``done``: its ticket, the effect and how it ended). TLC
evaluates that for every transition, in chunks, as an assumption of a module that extends
``Updater``.

Two sources:

- ``steps.py enumeration DIR``: the files ``*.jsonl`` the updater's enumeration wrote
  (``backends/daemon/src/updates/enumeration.rs``), one transition per line.
- ``steps.py trace FILE...``: daemons' traces (``update_config.trace``), each a run of records
  ``{"input", "out", "daemon"}`` and ``{"input", "revisions"}`` (the revision `current` names and
  each stored revision's result, ``cur`` and ``revs`` of ``Updater.tla``). A trace is replayed from its
  first record: each record's state is the state before it with the part it states replaced,
  so the transitions it yields chain, and the trace is one behaviour of the model's daemon from
  its first state. A trace whose updater opens at a deployment's start (no update, no ended
  update, no revision) starts at an initial state of the model (``InitDaemon``).

Prints one line per source and exits non-zero when a transition is not a step of the model,
naming the first such transition and the fields its computed state differs in.
"""

import json
import os
import sys as _tp_sys
import pathlib as _tp_pathlib
_tp_dir = str(_tp_pathlib.Path(__file__).resolve().parents[2])
if _tp_dir not in _tp_sys.path:
    _tp_sys.path.insert(0, _tp_dir)
import tool_paths as _tool_paths

import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TLA = str(_tool_paths.find_tla_tools())
JAVA = _tool_paths.find_java()
JAR = os.path.join(TLA, "tla2tools.jar")
CHUNK = int(os.environ.get("STEPS_CHUNK", "1500"))

# The fields whose lists are sets in the model; every other list is a sequence.
SETS = {
    "acked", "parked", "tserving", "drained", "tleft", "texited", "prevExited",
    "relaunchDue", "sanHeld", "tlayouts", "retire", "scopes", "unavailable", "release", "asked", "stopped",
    "awaiting", "growHosts", "started", "reaped", "tlost", "trelaunchDue", "tstaying", "beside",
    "held", "retiring",
}
# The fields whose lists name hosts.
HOST_LISTS = {"hosts", "rhosts", "growHosts"}
# The fields whose objects are functions of numbers (epochs, revisions); every other object is
# a record.
FUNCTIONS = {"recs", "revs"}


def hosts_in(value, found):
    """Collects every host name in ``value``."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "host" and isinstance(item, str):
                found.add(item)
            elif key in HOST_LISTS and isinstance(item, list):
                found.update(host for host in item if isinstance(host, str))
            else:
                hosts_in(item, found)
    elif isinstance(value, list):
        for item in value:
            hosts_in(item, found)


def tla(value, hosts, key=None, sets=SETS):
    """``value`` as a TLA+ expression; host names become their numbers in ``hosts``. A list is a
    set when its field is one of ``sets``, a sequence otherwise."""
    if key == "u" and value is None:
        return "NoUpdate"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        if key == "host":
            return str(hosts[value])
        return json.dumps(value)
    if isinstance(value, list):
        if key in HOST_LISTS:
            items = ", ".join(str(hosts[item]) for item in value)
        else:
            items = ", ".join(tla(item, hosts) for item in value)
        return "{" + items + "}" if key in sets else "<<" + items + ">>"
    if isinstance(value, dict):
        if key in FUNCTIONS:
            if not value:
                return "[x \\in {} |-> 0]"
            return "(" + " @@ ".join(
                f"({int(number)} :> {tla(item, hosts)})" for number, item in sorted(value.items(), key=lambda kv: int(kv[0]))
            ) + ")"
        return "[" + ", ".join(f"{name} |-> {tla(item, hosts, name, sets)}" for name, item in value.items()) + "]"
    raise ValueError(f"no TLA+ form for {value!r}")


def module(name, transitions, hosts):
    """A module whose assumption holds when every transition is a step of the model."""
    rows = []
    for transition in transitions:
        rows.append(
            "[pre |-> " + tla(transition["pre"], hosts) + ", input |-> " + tla(transition["input"], hosts)
            + ", out |-> " + tla(transition["out"], hosts) + ", post |-> " + tla(transition["post"], hosts) + "]"
        )
    return f"""---- MODULE {name} ----
EXTENDS Updater
T == <<
{(','+chr(10)).join(rows)}
>>
Steps(t) == LET a == Act(t.pre, t.input)
            IN Allowed(t.pre, t.input) /\\ a.d = t.post /\\ a.out = t.out
Bad == {{i \\in DOMAIN T : ~Steps(T[i])}}
First == CHOOSE i \\in Bad : \\A j \\in Bad : i <= j
Differs == LET t == T[First]
               a == Act(t.pre, t.input)
           IN <<"allowed", Allowed(t.pre, t.input),
                "fields", {{f \\in DOMAIN t.post : a.d[f] # t.post[f]}},
                "update", IF a.d.u = NoUpdate \\/ t.post.u = NoUpdate THEN {{}}
                          ELSE {{f \\in DOMAIN t.post.u : a.d.u[f] # t.post.u[f]}},
                "out", a.out, "recorded", t.out,
                "computed", a.d>>
ASSUME PrintT(<<"bad", Cardinality(Bad), IF Bad = {{}} THEN 0 ELSE First>>)
ASSUME Bad = {{}} \\/ PrintT(Differs)
VARIABLE x
Init == x = 0
Next == x' = x
====
"""


def check(label, transitions, work):
    """Checks `transitions` chunk by chunk; returns the number of transitions that are no step."""
    hosts_found = set()
    for transition in transitions:
        hosts_in(transition, hosts_found)
    hosts = {name: number for number, name in enumerate(sorted(hosts_found), start=1)}
    bad = 0
    for start in range(0, len(transitions), CHUNK):
        chunk = transitions[start:start + CHUNK]
        name = f"Steps{start // CHUNK}"
        with open(os.path.join(work, name + ".tla"), "w") as file:
            file.write(module(name, chunk, hosts))
        with open(os.path.join(work, name + ".cfg"), "w") as file:
            file.write("CONSTANT Hazards = {}\nINIT Init\nNEXT Next\n")
        run = subprocess.run(
            [JAVA, "-Xmx16g", f"-DTLA-Library={ROOT}/model", "-cp", JAR, "tlc2.TLC", "-workers", "1",
             "-metadir", os.path.join(work, "states-" + name), "-config", name + ".cfg", name + ".tla"],
            cwd=work, capture_output=True, text=True,
        )
        output = run.stdout + run.stderr
        counted = [line for line in output.splitlines() if line.startswith('<<"bad"')]
        if not counted:
            print(f"FAIL  {label}: TLC did not evaluate chunk {name}:\n{output[-3000:]}")
            return len(chunk)
        count = int(counted[0].split(",")[1])
        if count:
            first = int(counted[0].split(",")[2].strip(" >"))
            differs = [line for line in output.splitlines() if line.startswith('<<"allowed"')]
            print(f"FAIL  {label}: {count} of transitions {start + 1}..{start + len(chunk)} are no step; "
                  f"the first, {start + first}: {json.dumps(chunk[first - 1]['input'])[:400]}")
            print("      " + (differs[0][:3000] if differs else output[-2000:]))
            bad += count
    return bad


def initial_daemon():
    """The daemon state with no update, no record and nothing asked (`InitDaemon`), as the
    daemon's trace projects it."""
    return {
        "active": False, "u": None, "asked": [], "ticket": 1,
        "cont": {"k": "none", "ticket": 0, "next": 0, "hosts": [], "steps": [], "cursor": 0,
                 "err": False,
                 "finish": {"k": "none", "retire": [], "engines": [], "growHosts": [], "epoch": 0,
                            "claimed": False},
                 "stopped": [], "awaiting": [], "pending": []},
        "retention": {"on": False, "epochs": [], "hosts": [], "stopping": [], "unproven": False,
                      "began": False, "keeping": [], "failed": False},
        "retirement": {"on": False, "retiring": [], "steps": [], "cursor": 0, "ticket": 0,
                       "err": False},
        "refusals": 0, "ended": [], "unavailable": [], "retire": [], "held": [], "recs": {},
        "trial": False,
    }


def transitions_of_trace(path):
    """The transitions a trace's records make, each from the state the records before it left."""
    daemon = None
    revisions = {"cur": 0, "revs": {}}
    transitions = []
    with open(path) as file:
        records = [json.loads(line) for line in file if line.strip()]
    for record in records:
        if record["input"].get("k") == "open":
            if "daemon" in record:
                daemon = record["daemon"]
            else:
                revisions = record["revisions"]
            continue
        if daemon is None:
            # Revisions move before the leader's updater exists: a start's revision is begun
            # before its deployment comes up, with no update and no record yet.
            daemon = initial_daemon()
        pre = dict(daemon, **revisions)
        if "daemon" in record:
            daemon = record["daemon"]
            out = record["out"]
        else:
            revisions = record["revisions"]
            out = []
        transitions.append({"pre": pre, "input": record["input"], "out": out,
                            "post": dict(daemon, **revisions)})
    return transitions


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("enumeration", "trace"):
        sys.exit(__doc__)
    failed = 0
    with tempfile.TemporaryDirectory(dir=os.environ.get("STEPS_WORK")) as work:
        if sys.argv[1] == "enumeration":
            directory = sys.argv[2]
            for name in sorted(os.listdir(directory)):
                if not name.endswith(".jsonl"):
                    continue
                with open(os.path.join(directory, name)) as file:
                    transitions = [json.loads(line) for line in file if line.strip()]
                for transition in transitions:
                    for state in ("pre", "post"):
                        transition[state].setdefault("cur", 0)
                        transition[state].setdefault("revs", {})
                bad = check(name, transitions, work)
                states = len({json.dumps(t["post"], sort_keys=True) for t in transitions})
                print(f"{'ok  ' if not bad else 'FAIL'}  {name}: {len(transitions)} transitions, "
                      f"{states} states, {bad} no step")
                failed += bad
        else:
            for path in sys.argv[2:]:
                transitions = transitions_of_trace(path)
                bad = check(os.path.basename(path), transitions, work)
                kinds = {}
                for transition in transitions:
                    kind = transition["input"]["k"]
                    kinds[kind] = kinds.get(kind, 0) + 1
                print(f"{'ok  ' if not bad else 'FAIL'}  {os.path.basename(path)}: {len(transitions)} transitions "
                      f"({', '.join(f'{k} {n}' for k, n in sorted(kinds.items()))}), {bad} no step")
                failed += bad
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
