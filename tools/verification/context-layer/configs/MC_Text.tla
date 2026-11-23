-------------------- MODULE MC_Text --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* Full attention alone: one appended context keyed by prefix. Two requests
\* share their first block; drafts, a lost step, a preemption and a change of
\* declaration.
MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b", "a">> ELSE <<"a", "b", "b">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"kv"}
MCKind == [c \in {"kv"} |-> "append"]
MCWindow == [c \in {"kv"} |-> 0]
MCContent == [c \in {"kv"} |-> FALSE]
MCAhead == [c \in {"kv"} |-> 0]
MCAfter == [c \in {"kv"} |-> 0]
MCHome == [r \in {"r1", "r2"} |-> "g1"]
\* One isolation key for every request: the blocks they publish are shared.
MCSalt == [r \in {"r1", "r2"} |-> "s1"]
============================================================
