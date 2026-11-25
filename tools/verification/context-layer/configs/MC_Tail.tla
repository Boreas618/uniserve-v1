-------------------- MODULE MC_Tail --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* Tails: full attention beside a sliding window of one position, both
\* keyed by prefix, with blocks of two positions. Two requests whose prompts
\* share their first block and their third token. A request that committed an
\* odd number of positions keeps its partial last block as a tail of each
\* context; once preempted (or by the other request, whose record continues
\* the same tokens) it is admitted again past its full blocks into a private
\* copy of the tail, and computes only past it.
MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b", "a">> ELSE <<"a", "b", "a", "a">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "a" ELSE "b"
MCContexts == {"kv", "swa"}
MCKind == [c \in {"kv", "swa"} |-> "append"]
MCWindow == [c \in {"kv", "swa"} |-> IF c = "swa" THEN 1 ELSE 0]
MCContent == [c \in {"kv", "swa"} |-> FALSE]
MCAhead == [c \in {"kv", "swa"} |-> 0]
MCAfter == [c \in {"kv", "swa"} |-> 0]
MCHome == [r \in {"r1", "r2"} |-> "g1"]
\* One isolation key for every request: the blocks and tails they publish are shared.
MCSalt == [r \in {"r1", "r2"} |-> "s1"]
============================================================
