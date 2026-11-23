-------------------- MODULE MC_Handoff --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* A hybrid request handed between two groups: one appended and one
\* overwritten context, drafts, up to two changes of group.
MCPrompt == [r \in {"r1"} |-> <<"a", "b", "a">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"kv", "gdn"}
MCKind == [c \in {"kv", "gdn"} |-> IF c = "kv" THEN "append" ELSE "overwrite"]
MCWindow == [c \in {"kv", "gdn"} |-> 0]
MCContent == [c \in {"kv", "gdn"} |-> FALSE]
MCAhead == [c \in {"kv", "gdn"} |-> 0]
MCAfter == [c \in {"kv", "gdn"} |-> 0]
MCHome == [r \in {"r1"} |-> "g1"]
\* One isolation key for every request: the blocks they publish are shared.
MCSalt == [r \in {"r1"} |-> "s1"]
============================================================
