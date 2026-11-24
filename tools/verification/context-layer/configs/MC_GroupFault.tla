-------------------- MODULE MC_GroupFault --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* A fault of one group: the hybrid declaration, two requests on groups of
\* their own whose prompts share a block, one step in flight each and one
\* lost step. The fault of a group loses its request's step and leaves the
\* other group's request with its step in flight (`NoFaultSpared`).
MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b", "a">> ELSE <<"a", "b", "b">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"kv", "gdn"}
MCKind == [c \in {"kv", "gdn"} |-> IF c = "kv" THEN "append" ELSE "overwrite"]
MCWindow == [c \in {"kv", "gdn"} |-> 0]
MCContent == [c \in {"kv", "gdn"} |-> FALSE]
MCAhead == [c \in {"kv", "gdn"} |-> 0]
MCAfter == [c \in {"kv", "gdn"} |-> 0]
MCHome == [r \in {"r1", "r2"} |-> IF r = "r1" THEN "g1" ELSE "g2"]
\* One isolation key for every request: the blocks they publish are shared.
MCSalt == [r \in {"r1", "r2"} |-> "s1"]
============================================================
