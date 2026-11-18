-------------------- MODULE MC_Window --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* Sliding-window attention beside an encoding keyed by content: an appended
\* context with a window of two positions and an appended context declared
\* `content`. Two requests of different prefixes.
MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b", "a">> ELSE <<"b", "a", "b">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"swa", "enc"}
MCKind == [c \in {"swa", "enc"} |-> "append"]
MCWindow == [c \in {"swa", "enc"} |-> IF c = "swa" THEN 2 ELSE 0]
MCContent == [c \in {"swa", "enc"} |-> c = "enc"]
MCCap == [g \in {"g1"} |-> 6]
MCHome == [r \in {"r1", "r2"} |-> "g1"]
Symmetry == Permutations(Blocks)
============================================================
