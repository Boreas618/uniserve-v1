-------------------- MODULE MC_Pause --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* Paused publication during a generation trial (`SetPublishing(FALSE)` ->
\* trial commits stay private and never enter `shared`/`pubs` -> `SetPublishing(TRUE)`
\* -> same-computation `Replace(1)` preempts running requests while pre-trial
\* cached blocks remain intact).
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
