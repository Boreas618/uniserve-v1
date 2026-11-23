-------------------- MODULE MC_Mtp --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* Qwen3.6's multi-token prediction head: an appended context whose position
\* embeds the token after it (`after(1)`) and whose drafter's chain writes one
\* position past a step's bound (`ahead(1)`). Two requests share their first
\* block's tokens but not the token after it; drafts and a slot reused by
\* the same prompt, which maps the blocks it published before.
MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b", "a">> ELSE <<"a", "b", "b">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"mtp"}
MCKind == [c \in {"mtp"} |-> "append"]
MCWindow == [c \in {"mtp"} |-> 0]
MCContent == [c \in {"mtp"} |-> FALSE]
MCAhead == [c \in {"mtp"} |-> 1]
MCAfter == [c \in {"mtp"} |-> 1]
MCHome == [r \in {"r1", "r2"} |-> "g1"]
\* One isolation key for every request: the blocks they publish are shared.
MCSalt == [r \in {"r1", "r2"} |-> "s1"]
============================================================
