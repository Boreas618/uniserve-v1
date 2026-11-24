-------------------- MODULE MC_Disagg --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* P/D disaggregation with the hybrid declaration: the prefill host's request
\* `r1` computes the prompt on `g1` and ends (its lend); the decode host's
\* request `r2`, of the same prompt and isolation key on `g2`, imports what
\* the prefill computed as one step past the bound the schedule gives (a step
\* of one position here), commits it publishing the blocks and the snapshot
\* it filled under the layer's own keys, and decodes. A step of either may be
\* lost, the import's among them: the request starts again from what it maps.
MCPrompt == [r \in {"r1", "r2"} |-> <<"a", "b", "a">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"kv", "gdn"}
MCKind == [c \in {"kv", "gdn"} |-> IF c = "kv" THEN "append" ELSE "overwrite"]
MCWindow == [c \in {"kv", "gdn"} |-> 0]
MCContent == [c \in {"kv", "gdn"} |-> FALSE]
MCAhead == [c \in {"kv", "gdn"} |-> 0]
MCAfter == [c \in {"kv", "gdn"} |-> 0]
MCHome == [r \in {"r1", "r2"} |-> IF r = "r1" THEN "g1" ELSE "g2"]
MCSalt == [r \in {"r1", "r2"} |-> "s1"]
============================================================
