-------------------- MODULE MC_SkipReading --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* Full attention with a request that skips reading the prefix cache (a cache
\* policy that reads nothing, a prompt it scores): two requests of the same
\* prompt; `r2` starts every admission at 0, its re-admission after a
\* preemption included, and its commits map the blocks `r1` published under
\* the same keys; `r1` maps what `r2` published.
MCPrompt == [r \in {"r1", "r2"} |-> <<"a", "b", "a">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"kv"}
MCKind == [c \in {"kv"} |-> "append"]
MCWindow == [c \in {"kv"} |-> 0]
MCContent == [c \in {"kv"} |-> FALSE]
MCAhead == [c \in {"kv"} |-> 0]
MCAfter == [c \in {"kv"} |-> 0]
MCHome == [r \in {"r1", "r2"} |-> "g1"]
MCSalt == [r \in {"r1", "r2"} |-> "s1"]
============================================================
