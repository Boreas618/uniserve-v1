-------------------- MODULE MC_MtpLong --------------------
EXTENDS ContextSafety, ContextWitness, TLC

\* Qwen3.6's multi-token prediction head over a record long enough
\* (`MaxLen = 7`) that a drafted step and the reservation behind it fit past
\* the prompt: the drafted step can land, its drafts rejected, before the pool
\* answers the reservation behind it, and the positions it keeps lower that
\* reservation's watermark below a block the reservation alone made private
\* (C19 `CommitReleasesHeld`); the request can also end while the pool has not
\* answered that reservation (C19 `DiscardReleasesHeld`). One request, so the
\* search stays small.
MCPrompt == [r \in {"r1"} |-> <<"a", "b", "a">>]
MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a"
MCContexts == {"mtp"}
MCKind == [c \in {"mtp"} |-> "append"]
MCWindow == [c \in {"mtp"} |-> 0]
MCContent == [c \in {"mtp"} |-> FALSE]
MCAhead == [c \in {"mtp"} |-> 1]
MCAfter == [c \in {"mtp"} |-> 1]
MCHome == [r \in {"r1"} |-> "g1"]
MCSalt == [r \in {"r1"} |-> "s1"]
============================================================
