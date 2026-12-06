--------------------------- MODULE DeviceWitness ----------------------------
(***************************************************************************)
(* Non-vacuity witnesses: each is an invariant TLC must find violated in   *)
(* the design, showing the behaviour it names is reachable, so that the    *)
(* safety properties hold over behaviours that exercise them.              *)
(***************************************************************************)
EXTENDS DeviceSafety

\* A batch whose page move copied was reported ended.
NoMoveReported ==
    ~\E u \in UseIds :
        uses[u].moved /\ uses[u].rank # NoRank /\ uses[u].batch <= reported[uses[u].rank]

\* A range that a lease was granted on was unmapped and mapped again.
NoRemap == \A x \in Direct : epoch[x] <= 1 \/ \A l \in LeaseIds : leases[l].range # x

\* A range's backing was replaced in place while a lease of it was live.
NoLeasedRemap ==
    ~\E x \in Direct : remapped[x] > 0 /\ \E l \in LeaseIds : leases[l].range = x /\ leases[l].live

\* A use on one stream followed a conflicting use on another, ordered by a wait.
NoOrderedByWait ==
    ~\E a, b \in UseIds :
        /\ a < b /\ Conflict(a, b)
        /\ uses[a].pos < horizon[uses[b].stream][uses[a].stream]
        /\ ~UsePassed(a)

\* A page reused by another stream after the batch that used it was reported (the stamps).
NoReuseByStamp ==
    ~\E a, b \in UseIds :
        /\ a < b /\ Conflict(a, b)
        /\ uses[a].rank # NoRank /\ uses[b].rank = NoRank
        /\ uses[a].range \notin Direct

\* A lease returned after its holder's uses ended.
NoReturn == \A l \in LeaseIds : leases[l].live

\* A page placed again and read after a write of its new holder passed.
NoPlacedRead ==
    ~\E u \in UseIds :
        /\ ~uses[u].write /\ uses[u].range \notin Direct /\ uses[u].epoch > 0 /\ UsePassed(u)

\* A unit given back and grown again while a step read the tables, every entry cleared first.
NoRegrownRead ==
    ~(\E u \in Units : grown[u] > 0 /\ \E a \in UseIds : uses[a].entries # {} /\ UsePassed(a))

\* A stream lost with work it never passed.
NoLostWork == \A s \in lost : passed[s] = Len(items[s])

\* A TableSlot was read under a reader lease and later safely overwritten after that lease returned.
NoTableRewriteAfterReturn ==
    ~\E r, u \in UseIds :
        /\ r < u
        /\ uses[u].range \in TableSlot
        /\ uses[u].range = uses[r].range
        /\ ~uses[r].write
        /\ uses[u].write
        /\ uses[r].lease # uses[u].lease
        /\ UsePassed(r)

=============================================================================
