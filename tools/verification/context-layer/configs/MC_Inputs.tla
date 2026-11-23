-------------------- MODULE MC_Inputs --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* A multimodal prompt: an input's rows stand in the record as the identities
\* of the rows the model's function computes for it (`x1`, `x2` are rows 1 and
\* 2 of input x, `y1`, `y2` of input y). The keys cover the rows' identities, so
\* two prompts whose text is the same but whose inputs differ share no block,
\* and a prompt reused in its slot maps the blocks of its input it published.
\* The model's context keyed by prefix (`kv`) reads the rows its function
\* computed; the context keyed by content (`rows`) holds each row's encoding.
Rows == {"x1", "x2", "y1", "y2"}

\* The record as a key that ignores the inputs reads it: each row is the
\* placeholder token `p` its input stands for in the prompt's text.
Mask(s) == [i \in 1 .. Len(s) |-> IF s[i] \in Rows THEN "p" ELSE s[i]]

\* `BlockKey` of `Contexts`, with hazard `RowsUnkeyed`: a key over the
\* prompt's placeholder tokens instead of the rows' identities.
InputBlockKey(v, c, x, s, k) ==
    LET t == IF "RowsUnkeyed" \in Hazards THEN Mask(s) ELSE s IN
    IF ByContent[c]
    THEN <<KeyVersion(v), c, "content", SubSeq(t, (k - 1) * B + 1, k * B), KeySalt(x)>>
    ELSE <<KeyVersion(v), c, "prefix", Prefix(t, k * B + KeyAfter(c)), KeySalt(x)>>

MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"x1", "x2", "a">> ELSE <<"y1", "y2", "a">>]
MCNext(s) == "a"
MCContexts == {"kv", "rows"}
MCKind == [c \in MCContexts |-> "append"]
MCWindow == [c \in MCContexts |-> 0]
MCContent == [c \in MCContexts |-> c = "rows"]
MCAhead == [c \in MCContexts |-> 0]
MCAfter == [c \in MCContexts |-> 0]
MCHome == [r \in {"r1", "r2"} |-> "g1"]
\* One isolation key for every request: the blocks they publish are shared.
MCSalt == [r \in {"r1", "r2"} |-> "s1"]
============================================================
