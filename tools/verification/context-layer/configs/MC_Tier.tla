-------------------- MODULE MC_Tier --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* The hybrid declaration with a host tier of two blocks: the first request
\* publishes its first block and the snapshot after it, which the pool
\* stores or demotes to the tier once nobody holds them; the second request,
\* whose prompt shares that block, maps them only after the pool loaded them
\* back into the group, and from the deepest position both contexts reach.
MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b", "a">> ELSE <<"a", "b", "b">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"kv", "gdn"}
MCKind == [c \in {"kv", "gdn"} |-> IF c = "kv" THEN "append" ELSE "overwrite"]
MCWindow == [c \in {"kv", "gdn"} |-> 0]
MCContent == [c \in {"kv", "gdn"} |-> FALSE]
MCAhead == [c \in {"kv", "gdn"} |-> 0]
MCAfter == [c \in {"kv", "gdn"} |-> 0]
MCHome == [r \in {"r1", "r2"} |-> "g1"]
MCSalt == [r \in {"r1", "r2"} |-> "s1"]
============================================================
