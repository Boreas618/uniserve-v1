---------------------------- MODULE ImportDedup ----------------------------
(* Session-scoped cross-layout source-block deduplication in                 *)
(* `core/src/buffer_pool/{mod,lends,take,pages,sessions}.rs`.                *)
(*                                                                           *)
(* When a successor session `dst` imports immutable committed blocks from a  *)
(* predecessor session `src_client` under a different layout (e.g. TP4->TP2),*)
(* `BufferPool::imported_sources` maps `(dst, src_block)` to the destination *)
(* block `d`, without publishing `d` into `cache` (preserving `D1` /         *)
(* `same_root`). The first import copies `src_block -> d` and inserts        *)
(* `(dst, src_block) -> d` ONLY when `ended(task, ok = TRUE)`; subsequent    *)
(* owners in the SAME session `dst` zero-copy mount `Held::Shared(d)` and    *)
(* same-session `Request::Take` may adopt `d`. Closing `dst` atomically      *)
(* removes every `imported_sources` entry owned by `dst` and releases        *)
(* unpinned blocks.                                                          *)
(*                                                                           *)
(* Hazards switched on by name in `Hazards`:                                 *)
(*   - `CrossSessionDedupLeak`: `StartImportHit` reuses an entry owned by    *)
(*     another session `other # dst`.                                        *)
(*   - `UnfinishedImportDedup`: `StartImportMiss` inserts into `imported`    *)
(*     before `FinishImport(ok = TRUE)`.                                     *)
(*   - `LeakedImportDedupOnClose`: `CloseSession(s)` omits clearing          *)
(*     `imported[<<s, src>>]`.                                               *)
EXTENDS Naturals, FiniteSets

CONSTANTS
    Sessions,  \* finite set of session ids
    Owners,    \* finite set of owner ids per session
    SrcBlocks, \* finite set of immutable predecessor source blocks
    DstBlocks, \* finite set of destination pool blocks
    SrcOwner,  \* [SrcBlocks -> Sessions]: predecessor session of each source block
    Hazards    \* active hazard names ({} for the design)

NONE == "none"
On(hz) == hz \in Hazards

AllTasks ==
    [dst : Sessions, owner : Owners, src : SrcBlocks, blk : DstBlocks]

VARIABLES
    open,         \* SUBSET Sessions: currently open sessions
    cache,        \* SUBSET DstBlocks: new epoch's prefix cache (must stay empty)
    imported,     \* [Sessions \X SrcBlocks -> DstBlocks \cup {NONE}]
    dstOwner,     \* [DstBlocks -> Sessions \cup {NONE}]
    pinnedBy,     \* [DstBlocks -> SUBSET (Sessions \X Owners)]
    inflight,     \* SUBSET AllTasks: active Request::Import copy tasks
    reused,       \* witness: zero-copy dedup hit occurred
    failed,       \* witness: failed import occurred
    closed,       \* witness: session close occurred
    adopted       \* witness: same-session Take adoption occurred

vars == <<open, cache, imported, dstOwner, pinnedBy, inflight,
          reused, failed, closed, adopted>>

InflightBlocks == {t.blk : t \in inflight}

Init ==
    /\ open = Sessions
    /\ cache = {}
    /\ imported = [p \in Sessions \X SrcBlocks |-> NONE]
    /\ dstOwner = [d \in DstBlocks |-> NONE]
    /\ pinnedBy = [d \in DstBlocks |-> {}]
    /\ inflight = {}
    /\ reused = FALSE
    /\ failed = FALSE
    /\ closed = FALSE
    /\ adopted = FALSE

\* Zero-copy dedup hit: `owner` of open session `dst` imports `src` from an open
\* predecessor session `SrcOwner[src] # dst` when an entry already stands in
\* `imported`. Under `CrossSessionDedupLeak`, allows hitting another session's
\* entry `other # dst`.
StartImportHit(dst, owner, src) ==
    /\ dst \in open
    /\ owner \in Owners
    /\ src \in SrcBlocks
    /\ SrcOwner[src] \in open
    /\ SrcOwner[src] # dst
    /\ \E lookupSess \in Sessions :
         /\ IF On("CrossSessionDedupLeak") THEN TRUE ELSE lookupSess = dst
         /\ imported[<<lookupSess, src>>] # NONE
         /\ LET d == imported[<<lookupSess, src>>]
            IN /\ <<dst, owner>> \notin pinnedBy[d]
               /\ pinnedBy' = [pinnedBy EXCEPT ![d] = @ \cup {<<dst, owner>>}]
    /\ reused' = TRUE
    /\ UNCHANGED <<open, cache, imported, dstOwner, inflight,
                   failed, closed, adopted>>

\* Dedup miss: allocate free destination block `d` and start an in-flight copy
\* task for `(dst, owner, src)`. Under `UnfinishedImportDedup`, prematurely
\* publishes `(dst, src) -> d` into `imported` before `FinishImport(ok = TRUE)`.
StartImportMiss(dst, owner, src, d) ==
    /\ dst \in open
    /\ owner \in Owners
    /\ src \in SrcBlocks
    /\ d \in DstBlocks
    /\ SrcOwner[src] \in open
    /\ SrcOwner[src] # dst
    /\ imported[<<dst, src>>] = NONE
    /\ dstOwner[d] = NONE
    /\ d \notin InflightBlocks
    /\ ~\E t \in inflight : t.dst = dst /\ t.owner = owner
    /\ dstOwner' = [dstOwner EXCEPT ![d] = dst]
    /\ inflight' = inflight \cup {[dst |-> dst, owner |-> owner, src |-> src, blk |-> d]}
    /\ imported' = IF On("UnfinishedImportDedup")
                   THEN [imported EXCEPT ![<<dst, src>>] = d]
                   ELSE imported
    /\ UNCHANGED <<open, cache, pinnedBy,
                   reused, failed, closed, adopted>>

\* Transfer Server finishes copy task `t` with `ok \in BOOLEAN`.
\* Only `ok = TRUE` with `t.dst \in open` populates `imported` and mounts
\* `Held::Shared` (never touching `cache`). On failure or concurrent race,
\* `t.blk` is reclaimed cleanly.
FinishImport(t, ok) ==
    /\ t \in inflight
    /\ ok \in BOOLEAN
    /\ inflight' = inflight \ {t}
    /\ IF ok /\ t.dst \in open
       THEN IF imported[<<t.dst, t.src>>] = NONE
            THEN /\ imported' = [imported EXCEPT ![<<t.dst, t.src>>] = t.blk]
                 /\ pinnedBy' = [pinnedBy EXCEPT ![t.blk] = @ \cup {<<t.dst, t.owner>>}]
                 /\ UNCHANGED <<dstOwner, failed>>
            ELSE LET existing == imported[<<t.dst, t.src>>]
                 IN /\ pinnedBy' = [pinnedBy EXCEPT ![existing] = @ \cup {<<t.dst, t.owner>>}]
                    /\ dstOwner' = IF existing = t.blk
                                   THEN dstOwner
                                   ELSE [dstOwner EXCEPT ![t.blk] = NONE]
                    /\ UNCHANGED <<imported, failed>>
       ELSE /\ dstOwner' = IF \E p \in Sessions \X SrcBlocks : imported[p] = t.blk
                           THEN dstOwner
                           ELSE [dstOwner EXCEPT ![t.blk] = NONE]
            /\ failed' = TRUE
            /\ UNCHANGED <<imported, pinnedBy>>
    /\ UNCHANGED <<open, cache, reused, closed, adopted>>

\* Same-session `Request::Take` adoption (mirrors `take.rs` `usable_block`):
\* transfers a deduped `Holder` block to a continuation owner within the SAME
\* open session `dst`.
TakeAdopt(dst, fromOwner, toOwner, d) ==
    /\ dst \in open
    /\ fromOwner \in Owners
    /\ toOwner \in Owners
    /\ fromOwner # toOwner
    /\ d \in DstBlocks
    /\ <<dst, fromOwner>> \in pinnedBy[d]
    /\ \E src \in SrcBlocks : imported[<<dst, src>>] = d
    /\ pinnedBy' = [pinnedBy EXCEPT ![d] = (@ \ {<<dst, fromOwner>>}) \cup {<<dst, toOwner>>}]
    /\ adopted' = TRUE
    /\ UNCHANGED <<open, cache, imported, dstOwner, inflight,
                   reused, failed, closed>>

\* Detach an owner from session `dst`, unpinning every block it holds and
\* reclaiming any unpinned block whose source session closed (`unimport_stale`).
DetachOwner(dst, owner) ==
    /\ dst \in open
    /\ owner \in Owners
    /\ \E d \in DstBlocks : <<dst, owner>> \in pinnedBy[d]
    /\ LET newPinned == [d \in DstBlocks |-> pinnedBy[d] \ {<<dst, owner>>}]
           stale(p) == imported[p] # NONE
                       /\ SrcOwner[p[2]] \notin open
                       /\ newPinned[imported[p]] = {}
                       /\ imported[p] \notin InflightBlocks
           dropped == {imported[p] : p \in {q \in Sessions \X SrcBlocks : stale(q)}}
       IN /\ pinnedBy' = newPinned
          /\ imported' = [p \in Sessions \X SrcBlocks |->
                            IF stale(p) THEN NONE ELSE imported[p]]
          /\ dstOwner' = [d \in DstBlocks |->
                            IF d \in dropped THEN NONE ELSE dstOwner[d]]
    /\ UNCHANGED <<open, cache, inflight,
                   reused, failed, closed, adopted>>

\* Arena shrink (`evict_imported_past`): evict an unpinned `imported_sources`
\* entry so shrinking is never blocked by an unheld dedup block.
EvictPast(dst, src) ==
    /\ dst \in Sessions
    /\ src \in SrcBlocks
    /\ imported[<<dst, src>>] # NONE
    /\ LET d == imported[<<dst, src>>]
       IN /\ pinnedBy[d] = {}
          /\ d \notin InflightBlocks
          /\ imported' = [imported EXCEPT ![<<dst, src>>] = NONE]
          /\ dstOwner' = [dstOwner EXCEPT ![d] = NONE]
    /\ UNCHANGED <<open, cache, pinnedBy, inflight,
                   reused, failed, closed, adopted>>

\* Session close (`sessions.rs::close`): removes `s` from `open`, unpins all
\* owners of `s`, clears all `imported[<<s, _>>]` (unless
\* `LeakedImportDedupOnClose`), and reclaims any unpinned stale entries whose
\* source session is `s`.
CloseSession(s) ==
    /\ s \in open
    /\ ~\E t \in inflight : t.dst = s
    /\ open' = open \ {s}
    /\ LET newPinned == [d \in DstBlocks |->
                            {x \in pinnedBy[d] : x[1] # s}]
           clearEntry(p) ==
               imported[p] # NONE
               /\ (   (p[1] = s /\ ~On("LeakedImportDedupOnClose"))
                   \/ (SrcOwner[p[2]] = s /\ newPinned[imported[p]] = {}
                       /\ imported[p] \notin InflightBlocks))
           newImported == [p \in Sessions \X SrcBlocks |->
                            IF clearEntry(p) THEN NONE ELSE imported[p]]
           stillIndexed(d) == \E p \in Sessions \X SrcBlocks : newImported[p] = d
       IN /\ pinnedBy' = newPinned
          /\ imported' = newImported
          /\ dstOwner' = [d \in DstBlocks |->
                            IF dstOwner[d] # NONE
                               /\ newPinned[d] = {}
                               /\ d \notin InflightBlocks
                               /\ ~stillIndexed(d)
                            THEN NONE
                            ELSE dstOwner[d]]
    /\ closed' = TRUE
    /\ UNCHANGED <<cache, inflight, reused, failed, adopted>>

Next ==
    \/ \E dst \in Sessions, o \in Owners, src \in SrcBlocks :
         StartImportHit(dst, o, src)
    \/ \E dst \in Sessions, o \in Owners, src \in SrcBlocks, d \in DstBlocks :
         StartImportMiss(dst, o, src, d)
    \/ \E t \in inflight, ok \in BOOLEAN :
         FinishImport(t, ok)
    \/ \E dst \in Sessions, o1, o2 \in Owners, d \in DstBlocks :
         TakeAdopt(dst, o1, o2, d)
    \/ \E dst \in Sessions, o \in Owners :
         DetachOwner(dst, o)
    \/ \E dst \in Sessions, src \in SrcBlocks :
         EvictPast(dst, src)
    \/ \E s \in Sessions :
         CloseSession(s)

Spec == Init /\ [][Next]_vars

FairSpec ==
    /\ Spec
    /\ \A t \in AllTasks : WF_vars(\E ok \in BOOLEAN : FinishImport(t, ok))

=============================================================================
