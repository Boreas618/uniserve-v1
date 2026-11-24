-------------------- MODULE MC_Replace --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* A change of declaration (`Message::Numerics`): the hybrid declaration, two
\* requests whose prompts share a block, a preemption and a second version.
\* A request that generated under the first version is admitted again under
\* the second, where no block published under the first is found.
MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b", "a">> ELSE <<"a", "b", "b">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"kv", "gdn"}
MCKind == [c \in {"kv", "gdn"} |-> IF c = "kv" THEN "append" ELSE "overwrite"]
MCWindow == [c \in {"kv", "gdn"} |-> 0]
MCContent == [c \in {"kv", "gdn"} |-> FALSE]
MCAhead == [c \in {"kv", "gdn"} |-> 0]
MCAfter == [c \in {"kv", "gdn"} |-> 0]
MCHome == [r \in {"r1", "r2"} |-> "g1"]
\* One isolation key for every request: the blocks they publish are shared.
MCSalt == [r \in {"r1", "r2"} |-> "s1"]
============================================================
