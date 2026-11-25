-------------------- MODULE MC_NoWrite --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* The hybrid declaration with a request whose commits publish nothing (a
\* cache policy that writes nothing): two requests of the same prompt; `r2`
\* maps what `r1` published, the snapshot included, and keeps every block it
\* fills as its own, taking no snapshot; `r1` maps nothing of `r2`'s.
MCPrompt == [r \in {"r1", "r2"} |-> <<"a", "b", "a">>]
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
