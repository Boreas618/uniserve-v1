-------------------- MODULE MC_Window --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* Sliding-window attention beside an encoding keyed by content: an appended
\* context with a window of one position and an appended context declared
\* `content`. Two requests of different prefixes. With blocks of two positions
\* and records of at most five tokens, the window passes a block while its
\* request runs (from three committed positions on), so a commit drops what
\* left the window and keeps running.
MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b", "a">> ELSE <<"b", "a", "b">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"swa", "enc"}
MCKind == [c \in {"swa", "enc"} |-> "append"]
MCWindow == [c \in {"swa", "enc"} |-> IF c = "swa" THEN 1 ELSE 0]
MCContent == [c \in {"swa", "enc"} |-> c = "enc"]
MCAhead == [c \in {"swa", "enc"} |-> 0]
MCAfter == [c \in {"swa", "enc"} |-> 0]
MCHome == [r \in {"r1", "r2"} |-> "g1"]
\* One isolation key for every request: the blocks they publish are shared.
MCSalt == [r \in {"r1", "r2"} |-> "s1"]
============================================================
