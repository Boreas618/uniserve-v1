-------------------- MODULE MC_Content --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* An encoding declared `content` alone: a block is keyed by its own inputs, so
\* a request maps a block another request of a different prefix published.
MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"b", "b", "a", "b">> ELSE <<"a", "b", "a">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"enc"}
MCKind == [c \in {"enc"} |-> "append"]
MCWindow == [c \in {"enc"} |-> 0]
MCContent == [c \in {"enc"} |-> TRUE]
MCAhead == [c \in {"enc"} |-> 0]
MCAfter == [c \in {"enc"} |-> 0]
MCHome == [r \in {"r1", "r2"} |-> "g1"]
\* One isolation key for every request: the blocks they publish are shared.
MCSalt == [r \in {"r1", "r2"} |-> "s1"]
============================================================
