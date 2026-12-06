------------------------- MODULE ImportDedupProps --------------------------
EXTENDS ImportDedup

TypeOK ==
    /\ open \subseteq Sessions
    /\ cache \subseteq DstBlocks
    /\ imported \in [Sessions \X SrcBlocks -> DstBlocks \cup {NONE}]
    /\ dstOwner \in [DstBlocks -> Sessions \cup {NONE}]
    /\ pinnedBy \in [DstBlocks -> SUBSET (Sessions \X Owners)]
    /\ inflight \subseteq AllTasks
    /\ reused \in BOOLEAN
    /\ failed \in BOOLEAN
    /\ closed \in BOOLEAN
    /\ adopted \in BOOLEAN

\* Cross-layout imports never pollute the destination epoch's `cache` (`D1`).
NoCachePollution == cache = {}

\* Every `imported` entry belongs to an open destination session, owns its
\* destination block, is never backed by an in-flight (unfinished) copy, and
\* no two distinct `(dst, src)` pairs alias the same destination block.
CompletedOnly ==
    \A p \in Sessions \X SrcBlocks :
        imported[p] # NONE => imported[p] \notin InflightBlocks

DedupInjective ==
    \A p1, p2 \in Sessions \X SrcBlocks :
        imported[p1] # NONE /\ imported[p1] = imported[p2] => p1 = p2

SessionScopedImportDedup ==
    /\ NoCachePollution
    /\ CompletedOnly
    /\ DedupInjective
    /\ \A p \in Sessions \X SrcBlocks :
          imported[p] # NONE =>
             /\ p[1] \in open
             /\ dstOwner[imported[p]] = p[1]
    /\ \A d \in DstBlocks :
          \A x \in pinnedBy[d] :
             /\ x[1] \in open
             /\ dstOwner[d] = x[1]
             /\ \E src \in SrcBlocks : imported[<<x[1], src>>] = d

\* Closing a session leaves zero `imported` entries and zero owned blocks behind.
NoLeakOnClose ==
    \A s \in Sessions :
        s \notin open =>
           /\ \A src \in SrcBlocks : imported[<<s, src>>] = NONE
           /\ \A d \in DstBlocks : dstOwner[d] # s

\* Strengthened inductive invariant for TLAPS unbounded safety proof.
ImportDedupIndInv ==
    /\ TypeOK
    /\ SessionScopedImportDedup
    /\ NoLeakOnClose
    /\ \A t \in inflight :
          /\ t.dst \in open
          /\ dstOwner[t.blk] = t.dst
          /\ pinnedBy[t.blk] = {}
    /\ \A t1, t2 \in inflight :
          t1.blk = t2.blk => t1 = t2
    /\ \A d \in DstBlocks :
          dstOwner[d] # NONE =>
             (   (\E t \in inflight : t.blk = d)
              \/ (\E p \in Sessions \X SrcBlocks : imported[p] = d))

\* Liveness: every in-flight import eventually finishes.
ImportDedupFinality ==
    \A t \in AllTasks : (t \in inflight) ~> (t \notin inflight)

\* Reachability witnesses (each must be violated under the design).
NoDedupReuse == ~reused
NoImportFail == ~failed
NoSessionClose == ~closed
NoTakeAdopt == ~adopted

=============================================================================
