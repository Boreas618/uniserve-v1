#!/usr/bin/env python3
"""Generates the daemon passes `RouteInvariant.tla` and `RollbackInvariant.tla`.

A daemon pass proves that a predicate over the daemon's world `[d, out]`
holds after every operator of `Updater.tla`. Each pass is derived from the
typing pass `UpdaterTypeInvariant.tla`, which has one lemma `<Op>W` per
operator stating `WorldOK` after it:

* the typing pass is split into its lemma blocks;
* every `<Op>W` lemma is renamed to the pass's suffix (`S` for the route
  pass, `R` for the rollback pass) and `WorldOK` to the pass's predicate
  (`WorldS(w)`, or `WorldR(w, b)` with the base `b` the input is taken in);
* the lemmas whose proofs change for the pass are taken from
  `<pass>-lemmas.tla` instead, and the module starts with `<pass>-head.tla`
  (the predicate, its base lemmas and setters).

Lemmas of the typing pass listed in BASE are replaced by the head's own base
lemmas. `P` is a constant of `Convergence`, so a step-local `P` is renamed
`FoldP` (tlapm would rename it silently otherwise).

    generate.py [route|rollback]...      (default: every pass)

Run it after any change to `UpdaterTypeInvariant.tla` or to the inputs here,
then parse the modules (tools/verification/scripts/sany.sh convergence
RouteInvariant RollbackInvariant) before proving them
(tools/verification/scripts/prove.sh convergence).
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROOF = os.path.dirname(HERE)

BASE = {
    "DFieldW",
    "SetUW",
    "SetUSeqW",
    "SetUProgramW",
    "SetUWholeW",
    "SetContW",
    "ContFieldW",
    "ContPendingW",
    "SetRetentionW",
    "SendW",
    "AskW",
    "CmdW",
    "RollbackCmdW",
    "SwitchCmdW",
    "PromoteCmdW",
    "DrainCmdW",
    "StopW",
    "RouteW",
    "ClaimAskW",
    "ProgramAskW",
    "SpawnAskW",
    "HoldSanitizerAskW",
    "RetirementFieldsW",
    "RecordW",
    "SetRecW",
    "RecordOpsW",
    "OnRecordsW",
    "SettleW",
    "EnterW",
}


def split_blocks(path):
    """The typing pass's LEMMA/THEOREM blocks, in order, as (name, text)."""
    blocks, cur, buf = [], None, []
    for line in open(path).read().split("\n"):
        m = re.match(r"^(LEMMA|THEOREM) (\w+) ==", line)
        if m or line.startswith("-----") or line.startswith("===="):
            if cur:
                blocks.append((cur, "\n".join(buf).rstrip("\n")))
            cur = m.group(2) if m else None
            buf = [line] if m else []
        elif cur:
            buf.append(line)
    if cur:
        blocks.append((cur, "\n".join(buf)))
    return blocks


def read_lemmas(path):
    """The lemmas of a `<pass>-lemmas.tla` file by name."""
    text = open(path).read()
    pattern = r"^(LEMMA|THEOREM) (\w+) ==.*?(?=^(?:LEMMA|THEOREM) |\Z)"
    found = re.finditer(pattern, text, re.S | re.M)
    return {m.group(2): m.group(0).rstrip("\n") for m in found}


def add_argument(s, name, newname, extra):
    """Renames each call `name(args)` to `newname(args<extra>)`."""
    out, i = [], 0
    while True:
        k = s.find(name + "(", i)
        if k < 0:
            out.append(s[i:])
            break
        if k > 0 and (s[k - 1].isalnum() or s[k - 1] == "_"):
            out.append(s[i : k + len(name) + 1])
            i = k + len(name) + 1
            continue
        out.append(s[i:k])
        j, depth = k + len(name) + 1, 1
        while depth > 0:
            if s[j] == "(":
                depth += 1
            elif s[j] == ")":
                depth -= 1
            j += 1
        out.append(newname + "(" + s[k + len(name) + 1 : j - 1] + extra + ")")
        i = j
    return "".join(out)


def route_rename(s, wnames):
    for n in wnames:
        s = re.sub(r"\b" + n + r"\b", n[:-1] + "S", s)
    s = re.sub(r"\bWorldOK\b(?!\()", "WorldS, WorldOK", s)
    s = re.sub(r"\bWorldOK\(", "WorldS(", s)
    s = re.sub(r"\bWorldFacts\b", "WorldFactsS", s)
    s = re.sub(r"\bPreviousRecordsSeq\b", "PreviousRecordsSeqS", s)
    s = re.sub(r"\bRetireStepsSeq\b", "RetireStepsSeqS", s)
    s = s.replace("UFields, SeqUFields", "UFields, SeqUFields, RouteUFields")
    s = re.sub(r"\bSetContS\b", "SetContS, ContKinds", s)
    s = re.sub(r"\bSendS\b", "SendPlainS", s)
    return s


def rollback_rename(s, wnames):
    for n in wnames:
        s = re.sub(r"\b" + n + r"\b", n[:-1] + "R", s)
    s = s.replace("ASSUME NEW w, WorldOK(w)", "ASSUME NEW b, NEW w, WorldOK(w)")
    s = add_argument(s, "WorldOK", "WorldR", ", b")
    s = re.sub(r"\bWorldOK\b(?!\()", "WorldR, WorldOK", s)
    s = re.sub(r"\bWorldFacts\b", "WorldFactsR", s)
    s = re.sub(r"\bPreviousRecordsSeq\b", "PreviousRecordsSeqR", s)
    s = re.sub(r"\bRetireStepsSeq\b", "RetireStepsSeqR", s)
    s = s.replace("UFields, SeqUFields", "UFields, SeqUFields, TrackedU")
    s = re.sub(r"\bSetContR\b", "SetContR, ContKinds", s)
    s = re.sub(r"\bActOK\b", "ActR", s)
    return s


PASSES = {
    "route": ("RouteInvariant", "S", route_rename),
    "rollback": ("RollbackInvariant", "R", rollback_rename),
}


def generate(kind, blocks):
    module, suffix, rename = PASSES[kind]
    head = open(os.path.join(HERE, kind + "-head.tla")).read().rstrip("\n")
    lemmas = read_lemmas(os.path.join(HERE, kind + "-lemmas.tla"))
    wnames = [n for n, _ in blocks if n.endswith("W")]

    head = re.sub(r"\bP\b", "FoldP", head)
    lemmas = {k: re.sub(r"\bP\b", "FoldP", v) for k, v in lemmas.items()}

    out, used = [head, ""], set()
    for name, text in blocks:
        if not (name.endswith("W") or name == "ActOK") or name in BASE:
            continue
        new = name[:-1] + suffix if name.endswith("W") else "Act" + suffix
        if new in lemmas:
            out.append(lemmas[new])
            used.add(new)
        else:
            out.append(re.sub(r"\bP\b", "FoldP", rename(text, wnames)))
        out.append("")
    # Lemmas of the pass that no typing lemma corresponds to follow at the end.
    for name, text in lemmas.items():
        if name not in used:
            out.append(text)
            out.append("")
    out.append("=" * 77)
    open(os.path.join(PROOF, module + ".tla"), "w").write("\n".join(out) + "\n")
    print(
        module + ".tla:",
        len(used),
        "lemmas replaced,",
        [k for k in lemmas if k not in used],
        "added",
    )


def main():
    blocks = split_blocks(os.path.join(PROOF, "UpdaterTypeInvariant.tla"))
    for kind in sys.argv[1:] or list(PASSES):
        generate(kind, blocks)


if __name__ == "__main__":
    main()
