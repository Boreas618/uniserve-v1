-------------------- MODULE MC_Tenants --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* Two clients of the hybrid declaration send the same prompt under different
\* isolation keys: neither maps a block or a snapshot the other published,
\* though their keys' tokens are equal. A slot reused by the same client maps
\* what it published before.
MCPrompt == [r \in {"r1", "r2"} |-> <<"a", "b", "a">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"kv", "gdn"}
MCKind == [c \in {"kv", "gdn"} |-> IF c = "kv" THEN "append" ELSE "overwrite"]
MCWindow == [c \in {"kv", "gdn"} |-> 0]
MCContent == [c \in {"kv", "gdn"} |-> FALSE]
MCAhead == [c \in {"kv", "gdn"} |-> 0]
MCAfter == [c \in {"kv", "gdn"} |-> 0]
MCHome == [r \in {"r1", "r2"} |-> "g1"]
MCSalt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN "s1" ELSE "s2"]
============================================================
