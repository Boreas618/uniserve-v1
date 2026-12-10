------------------------------ MODULE DualPool ------------------------------
(***************************************************************************)
(* Formal model of HLSE's rank-local single-pool dual-arena manager        *)
(* (`core/src/dual_pool/mod.rs::DualPool`) and dual-arena expansion        *)
(* admission policy (`core/src/dual_pool/expand.rs::DualExpandPolicy`).    *)
(*                                                                         *)
(* Models:                                                                 *)
(* 1. Physical slot layout `[ImmutableArena | GuardPage | MutableArena]`   *)
(*    plus parked `freeSlots`, with physical conservation                  *)
(*    `Len(roSlots) + Len(rwSlots) + Len(freeSlots) <= Cap` and            *)
(*    `GuardPage` VA isolation at index `Cap`.                             *)
(* 2. Two-phase non-blocking retire/migration (`BeginRetire`,              *)
(*    `ObserveLeaseDrain`, `ObservePublishDrain`, `CompleteRetire`,        *)
(*    `CancelRetire`) enforcing `SlideGuardAfterObserved`.                 *)
(* 3. Owner-exact, hole-free, bound-respecting symmetrical `Detach` &      *)
(*    `Restore` (`OwnerExactDetach`, `NoBorrowedPeerDetach`,               *)
(*    `NoUnboundedDetach`).                                                *)
(* 4. `DualExpandPolicy` admission & event-driven pinned-donor backoff     *)
(*    (`ExpandSingleSession`, `NoExpandDuringDrain`,                       *)
(*    `NoConcurrentExpandOrBound`, `NoRwToRoStealWhileRoReclaimable`,      *)
(*    `NoPinnedDonorSpin`).                                                *)
(*                                                                         *)
(* Each defect class is switched on by name in `Hazards`.                  *)
(***************************************************************************)

EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Cap,            \* physical segment capacity N >= 1
    MaxSessions,    \* upper bound on open session count >= 2
    Hazards         \* named defect switches ({} for the design)

Sides == {"ro", "rw"}
OtherSide(s) == IF s = "ro" THEN "rw" ELSE "ro"
RetireKinds == {"migrate_ro_to_rw", "migrate_rw_to_ro", "park_ro", "park_rw"}

NeedsPublishDrain(k) == k \in {"migrate_ro_to_rw", "migrate_rw_to_ro", "park_ro"}
RetireSource(k) ==
    IF k \in {"migrate_ro_to_rw", "park_ro"} THEN "ro" ELSE "rw"

RevSuffix(seq, count) == [i \in 1..count |-> seq[Len(seq) - i + 1]]

RepeatSide(side, n) == [i \in 1..n |-> side]

MatchIdx(seq, side) == {i \in 1..Len(seq) : seq[i] = side}

CountSide(seq, side) == Cardinality(MatchIdx(seq, side))

PrefixMatches(seq, side, i) == Cardinality({j \in 1..i : seq[j] = side})

SuffixMatches(seq, side, i) == Cardinality({j \in i..Len(seq) : seq[j] = side})

DroppedFrontSet(seq, side, k) ==
    {i \in 1..Len(seq) : seq[i] = side /\ PrefixMatches(seq, side, i) <= k}

DroppedBackSet(seq, side, k) ==
    {i \in 1..Len(seq) : seq[i] = side /\ SuffixMatches(seq, side, i) <= k}

NthIn(S, p) == CHOOSE x \in S : Cardinality({y \in S : y <= x}) = p

SubseqBySet(seq, S) == [p \in 1..Cardinality(S) |-> seq[NthIn(S, p)]]

MapFreePicked(seq, target, count) ==
    LET own == CountSide(seq, target)
    IN IF count <= own
       THEN RepeatSide(target, count)
       ELSE RepeatSide(target, own) \o RepeatSide(OtherSide(target), count - own)

MapFreeRest(seq, target, count) ==
    LET own == CountSide(seq, target)
    IN IF count <= own
       THEN IF target = "ro"
            THEN SubseqBySet(seq, (1..Len(seq)) \ DroppedFrontSet(seq, target, count))
            ELSE SubseqBySet(seq, (1..Len(seq)) \ DroppedBackSet(seq, target, count))
       ELSE RepeatSide(OtherSide(target), Len(seq) - count)

H(name) == name \in Hazards

VARIABLES
    (* --- DualPool physical layout & two-phase retire --- *)
    roSlots,        \* Seq(Sides): mapped ImmutableArena handles (owner tags)
    rwSlots,        \* Seq(Sides): mapped MutableArena handles (owner tags)
    freeSlots,      \* Seq(Sides): parked physical handles
    pending,        \* "none" or [kind, count, leaseDrained, publishDrained]
    slidBeforeObserved, \* TRUE if CompleteRetire ran before required drains observed
    droppedForeign,     \* TRUE if Detach dropped a peer-owned handle
    detachedWhileBorrowed, \* TRUE if Detach ran while peer mapped sub-owned handles
    detachedBelowBound,    \* TRUE if Detach shrank mapped slots below scheduler bound

    (* --- DualExpandPolicy admission & hysteresis --- *)
    sessions,       \* 1..MaxSessions: open session count across the dual pair
    draining,       \* BOOLEAN: scheduler drain state
    resizing,       \* BOOLEAN: whether either side has an active Resize
    bounded,        \* BOOLEAN: whether either side has an active Bound
    roReclaimable,  \* BOOLEAN: whether RO still has unheld cached / returning blocks
    donorPinned,    \* [Sides -> BOOLEAN]: event-driven pinned-donor bits
    expandFlight,   \* "none" or [target, donor, fromFree, units]
    expandedWhileShared,       \* TRUE if cross-frontier Expand admitted with sessions > 1
    expandedDuringDrain,       \* TRUE if Expand admitted while draining
    expandedWhileConcurrent,   \* TRUE if Expand admitted while resizing or bounded
    stoleRwWhileRoReclaimable, \* TRUE if RwToRo Expand admitted while roReclaimable
    spunOnPinnedDonor,         \* TRUE if cross-frontier Expand admitted with donorPinned

    (* --- Non-vacuity witnesses --- *)
    everMigrated,
    everDetachedWithPeer,
    everExpandedFromDonor

poolVars == <<roSlots, rwSlots, freeSlots, pending, slidBeforeObserved, droppedForeign,
              detachedWhileBorrowed, detachedBelowBound>>
policyVars == <<sessions, draining, resizing, bounded, roReclaimable, donorPinned, expandFlight,
                expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                stoleRwWhileRoReclaimable, spunOnPinnedDonor>>
witnessVars == <<everMigrated, everDetachedWithPeer, everExpandedFromDonor>>
vars == <<roSlots, rwSlots, freeSlots, pending, slidBeforeObserved, droppedForeign,
          detachedWhileBorrowed, detachedBelowBound,
          sessions, draining, resizing, bounded, roReclaimable, donorPinned, expandFlight,
          expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
          stoleRwWhileRoReclaimable, spunOnPinnedDonor,
          everMigrated, everDetachedWithPeer, everExpandedFromDonor>>

TotalHeld == Len(roSlots) + Len(rwSlots) + Len(freeSlots)

PeerBorrowed(sub) ==
    IF sub = "ro"
    THEN \E i \in 1..Len(rwSlots) : rwSlots[i] = "ro"
    ELSE \E i \in 1..Len(roSlots) : roSlots[i] = "rw"

PendingRec ==
    [active : BOOLEAN, kind : RetireKinds, count : 1..Cap,
     leaseDrained : BOOLEAN, publishDrained : BOOLEAN]

NoPending ==
    [active |-> FALSE, kind |-> "park_ro", count |-> 1,
     leaseDrained |-> FALSE, publishDrained |-> FALSE]

FlightRec ==
    [active : BOOLEAN, target : Sides, donor : Sides, fromFree : BOOLEAN, units : 1..Cap]

NoFlight ==
    [active |-> FALSE, target |-> "ro", donor |-> "rw", fromFree |-> FALSE, units |-> 1]

(* ========================================================================= *)
(* Initial State                                                             *)
(* ========================================================================= *)

Init ==
    /\ roSlots = <<"ro">>
    /\ rwSlots = IF Cap >= 2 THEN <<"rw">> ELSE <<>>
    /\ freeSlots = <<>>
    /\ pending = NoPending
    /\ slidBeforeObserved = FALSE
    /\ droppedForeign = FALSE
    /\ detachedWhileBorrowed = FALSE
    /\ detachedBelowBound = FALSE
    /\ sessions = 1
    /\ draining = FALSE
    /\ resizing = FALSE
    /\ bounded = FALSE
    /\ roReclaimable = FALSE
    /\ donorPinned = [s \in Sides |-> FALSE]
    /\ expandFlight = NoFlight
    /\ expandedWhileShared = FALSE
    /\ expandedDuringDrain = FALSE
    /\ expandedWhileConcurrent = FALSE
    /\ stoleRwWhileRoReclaimable = FALSE
    /\ spunOnPinnedDonor = FALSE
    /\ everMigrated = FALSE
    /\ everDetachedWithPeer = FALSE
    /\ everExpandedFromDonor = FALSE

(* ========================================================================= *)
(* Part 1: DualPool Actions (`core/src/dual_pool/mod.rs`)                        *)
(* ========================================================================= *)

(* Map `count` parked handles from `freeSlots` into `target`, preferring `target`-owned
   handles first (front-to-back for `"ro"`, back-to-front for `"rw"`) before borrowing
   peer-owned handles (`OwnerFirstMapFree`). *)
MapFree(target, count) ==
    /\ ~pending.active
    /\ target \in Sides
    /\ count \in 1..Len(freeSlots)
    /\ IF target = "ro"
       THEN /\ roSlots' = roSlots \o MapFreePicked(freeSlots, "ro", count)
            /\ rwSlots' = rwSlots
            /\ freeSlots' = MapFreeRest(freeSlots, "ro", count)
       ELSE /\ roSlots' = roSlots
            /\ rwSlots' = rwSlots \o MapFreePicked(freeSlots, "rw", count)
            /\ freeSlots' = MapFreeRest(freeSlots, "rw", count)
    /\ UNCHANGED <<pending, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Phase 1 (non-blocking): begin retiring `count` tail segments for `kind`. *)
BeginRetire(kind, count) ==
    /\ ~pending.active
    /\ kind \in RetireKinds
    /\ LET src == RetireSource(kind)
           srcLen == IF src = "ro" THEN Len(roSlots) ELSE Len(rwSlots)
       IN /\ count \in 1..srcLen
          /\ pending' = [active |-> TRUE, kind |-> kind, count |-> count,
                         leaseDrained |-> FALSE,
                         publishDrained |-> ~NeedsPublishDrain(kind)]
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Record observation that all launch leases covering the retiring range returned. *)
ObserveLeaseDrain ==
    /\ pending.active
    /\ ~pending.leaseDrained
    /\ pending' = [pending EXCEPT !.leaseDrained = TRUE]
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Record observation that all in-flight Publisher copies finished. *)
ObservePublishDrain ==
    /\ pending.active
    /\ ~pending.publishDrained
    /\ pending' = [pending EXCEPT !.publishDrained = TRUE]
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Phase 2: complete VMM range move/park once required drains are observed.
   Hazard SlideGuardBeforeObserved completes even before drains are observed. *)
CompleteRetire ==
    /\ pending.active
    /\ LET ready == pending.leaseDrained /\ (~NeedsPublishDrain(pending.kind) \/ pending.publishDrained)
           k == pending.kind
           c == pending.count
       IN /\ ready \/ H("SlideGuardBeforeObserved")
          /\ slidBeforeObserved' = (slidBeforeObserved \/ ~ready)
          /\ pending' = NoPending
          /\ IF k = "migrate_ro_to_rw" THEN
                 /\ roSlots' = SubSeq(roSlots, 1, Len(roSlots) - c)
                 /\ rwSlots' = rwSlots \o RevSuffix(roSlots, c)
                 /\ freeSlots' = freeSlots
                 /\ everMigrated' = TRUE
             ELSE IF k = "migrate_rw_to_ro" THEN
                 /\ rwSlots' = SubSeq(rwSlots, 1, Len(rwSlots) - c)
                 /\ roSlots' = roSlots \o RevSuffix(rwSlots, c)
                 /\ freeSlots' = freeSlots
                 /\ everMigrated' = TRUE
             ELSE IF k = "park_ro" THEN
                 /\ roSlots' = SubSeq(roSlots, 1, Len(roSlots) - c)
                 /\ rwSlots' = rwSlots
                 /\ freeSlots' = SubSeq(roSlots, Len(roSlots) - c + 1, Len(roSlots)) \o freeSlots
                 /\ UNCHANGED everMigrated
             ELSE \* "park_rw"
                 /\ rwSlots' = SubSeq(rwSlots, 1, Len(rwSlots) - c)
                 /\ roSlots' = roSlots
                 /\ freeSlots' = freeSlots \o RevSuffix(rwSlots, c)
                 /\ UNCHANGED everMigrated
    /\ UNCHANGED <<droppedForeign, detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED <<everDetachedWithPeer, everExpandedFromDonor>>

(* Cancel a pending retire before VMM remapping. *)
CancelRetire ==
    /\ pending.active
    /\ pending' = NoPending
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Symmetrical detach of 1 owned tail handle (when freeSlots holds no sub-owned handle).
   Segmented `"ro"` forbids detaching while `"rw"` still borrows `"ro"` handles (ordinal hole);
   unsegmented `"rw"` has no Storage Server segment table and may detach its own free/tail
   handles while `"ro"` borrows `"rw"` handles without touching `roSlots`.
   Hazards:
   - DropForeignHandleOnDetach drops the tail even if peer-owned.
   - DetachWhilePeerBorrows detaches `"ro"` while `"rw"` still maps `"ro"`-owned handles.
   - DetachUnboundedMapped shrinks mapped slots below the scheduler's bound. *)
DetachOwnedTail(sub) ==
    /\ ~pending.active
    /\ sub \in Sides
    /\ \A i \in 1..Len(freeSlots) : freeSlots[i] # sub
    /\ (sub = "rw" \/ ~PeerBorrowed("ro")) \/ H("DetachWhilePeerBorrows")
    /\ detachedWhileBorrowed' = (detachedWhileBorrowed \/ (sub = "ro" /\ PeerBorrowed("ro")))
    /\ \E bound \in 0..Cap :
         IF sub = "ro" THEN
             /\ Len(roSlots) >= 1
             /\ roSlots[Len(roSlots)] = "ro" \/ H("DropForeignHandleOnDetach")
             /\ (Len(roSlots) - 1 >= bound) \/ H("DetachUnboundedMapped")
             /\ droppedForeign' = (droppedForeign \/ (roSlots[Len(roSlots)] # "ro"))
             /\ detachedBelowBound' = (detachedBelowBound \/ (Len(roSlots) - 1 < bound))
             /\ roSlots' = SubSeq(roSlots, 1, Len(roSlots) - 1)
             /\ UNCHANGED <<rwSlots, freeSlots>>
         ELSE
             /\ Len(rwSlots) >= 1
             /\ rwSlots[Len(rwSlots)] = "rw" \/ H("DropForeignHandleOnDetach")
             /\ (Len(rwSlots) - 1 >= bound) \/ H("DetachUnboundedMapped")
             /\ droppedForeign' = (droppedForeign \/ (rwSlots[Len(rwSlots)] # "rw"))
             /\ detachedBelowBound' = (detachedBelowBound \/ (Len(rwSlots) - 1 < bound))
             /\ rwSlots' = SubSeq(rwSlots, 1, Len(rwSlots) - 1)
             /\ UNCHANGED <<roSlots, freeSlots>>
    /\ UNCHANGED <<pending, slidBeforeObserved>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Symmetrical detach when 1 borrowed peer handle sits atop an owned handle at the tail:
   parks the peer handle into freeSlots and releases ONLY the sub-owned handle below it. *)
DetachWithPeerTail(sub) ==
    /\ ~pending.active
    /\ sub \in Sides
    /\ \A i \in 1..Len(freeSlots) : freeSlots[i] # sub
    /\ (sub = "rw" \/ ~PeerBorrowed("ro")) \/ H("DetachWhilePeerBorrows")
    /\ detachedWhileBorrowed' = (detachedWhileBorrowed \/ (sub = "ro" /\ PeerBorrowed("ro")))
    /\ \E bound \in 0..Cap :
         IF sub = "ro" THEN
             /\ Len(roSlots) >= 2
             /\ roSlots[Len(roSlots)] = "rw"
             /\ roSlots[Len(roSlots) - 1] = "ro"
             /\ (Len(roSlots) - 2 >= bound) \/ H("DetachUnboundedMapped")
             /\ detachedBelowBound' = (detachedBelowBound \/ (Len(roSlots) - 2 < bound))
             /\ roSlots' = SubSeq(roSlots, 1, Len(roSlots) - 2)
             /\ freeSlots' = <<roSlots[Len(roSlots)]>> \o freeSlots
             /\ UNCHANGED rwSlots
         ELSE
             /\ Len(rwSlots) >= 2
             /\ rwSlots[Len(rwSlots)] = "ro"
             /\ rwSlots[Len(rwSlots) - 1] = "rw"
             /\ (Len(rwSlots) - 2 >= bound) \/ H("DetachUnboundedMapped")
             /\ detachedBelowBound' = (detachedBelowBound \/ (Len(rwSlots) - 2 < bound))
             /\ rwSlots' = SubSeq(rwSlots, 1, Len(rwSlots) - 2)
             /\ freeSlots' = freeSlots \o <<rwSlots[Len(rwSlots)]>>
             /\ UNCHANGED roSlots
    /\ everDetachedWithPeer' = TRUE
    /\ UNCHANGED <<pending, slidBeforeObserved, droppedForeign>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED <<everMigrated, everExpandedFromDonor>>

(* Symmetrical detach of 1 sub-owned handle parked at the back of freeSlots. *)
DetachParkedOwned(sub) ==
    /\ ~pending.active
    /\ sub \in Sides
    /\ (sub = "rw" \/ ~PeerBorrowed("ro")) \/ H("DetachWhilePeerBorrows")
    /\ detachedWhileBorrowed' = (detachedWhileBorrowed \/ (sub = "ro" /\ PeerBorrowed("ro")))
    /\ Len(freeSlots) >= 1
    /\ freeSlots[Len(freeSlots)] = sub
    /\ freeSlots' = SubSeq(freeSlots, 1, Len(freeSlots) - 1)
    /\ UNCHANGED <<roSlots, rwSlots, pending, slidBeforeObserved, droppedForeign, detachedBelowBound>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Restore 1 sub-owned handle into sub (direct-mapped if no peer-owned handle in sub,
   else parked into freeSlots). *)
RestoreOne(sub) ==
    /\ ~pending.active
    /\ sub \in Sides
    /\ TotalHeld < Cap
    /\ IF sub = "ro" THEN
           IF \A i \in 1..Len(roSlots) : roSlots[i] = "ro"
           THEN /\ roSlots' = Append(roSlots, "ro")
                /\ UNCHANGED <<rwSlots, freeSlots>>
           ELSE /\ freeSlots' = Append(freeSlots, "ro")
                /\ UNCHANGED <<roSlots, rwSlots>>
       ELSE
           IF \A i \in 1..Len(rwSlots) : rwSlots[i] = "rw"
           THEN /\ rwSlots' = Append(rwSlots, "rw")
                /\ UNCHANGED <<roSlots, freeSlots>>
           ELSE /\ freeSlots' = Append(freeSlots, "rw")
                /\ UNCHANGED <<roSlots, rwSlots>>
    /\ UNCHANGED <<pending, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Atomically transfer ownership of all peer-owned handles currently mapped in `target`
   to `target` (`DualPoolInput::Rehome { target }`), clearing `PeerBorrowed(OtherSide(target))`. *)
Rehome(target) ==
    /\ ~pending.active
    /\ target \in Sides
    /\ PeerBorrowed(OtherSide(target))
    /\ IF target = "ro"
       THEN /\ roSlots' = RepeatSide("ro", Len(roSlots))
            /\ UNCHANGED rwSlots
       ELSE /\ rwSlots' = RepeatSide("rw", Len(rwSlots))
            /\ UNCHANGED roSlots
    /\ UNCHANGED <<freeSlots, pending, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* ========================================================================= *)
(* Part 2: DualExpandPolicy Actions (`core/src/dual_pool/expand.rs`)         *)
(* ========================================================================= *)

SetSessions(n) ==
    /\ n \in 1..MaxSessions
    /\ n # sessions
    /\ sessions' = n
    /\ expandFlight' = IF n > 1 /\ expandFlight.active /\ ~expandFlight.fromFree
                       THEN NoFlight ELSE expandFlight
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<draining, resizing, bounded, roReclaimable, donorPinned,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   stoleRwWhileRoReclaimable, spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

SetDraining(d) ==
    /\ d \in BOOLEAN /\ d # draining
    /\ draining' = d
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, resizing, bounded, roReclaimable, donorPinned, expandFlight,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   stoleRwWhileRoReclaimable, spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

SetResizing(r) ==
    /\ r \in BOOLEAN /\ r # resizing
    /\ resizing' = r
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, draining, bounded, roReclaimable, donorPinned, expandFlight,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   stoleRwWhileRoReclaimable, spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

SetBounded(b) ==
    /\ b \in BOOLEAN /\ b # bounded
    /\ bounded' = b
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, draining, resizing, roReclaimable, donorPinned, expandFlight,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   stoleRwWhileRoReclaimable, spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

SetRoReclaimable(r) ==
    /\ r \in BOOLEAN /\ r # roReclaimable
    /\ roReclaimable' = r
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, draining, resizing, bounded, donorPinned, expandFlight,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   stoleRwWhileRoReclaimable, spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

(* Event-driven wake: pages/blocks freed on `side`, clearing `donorPinned[side]`. *)
DonorFreed(side) ==
    /\ side \in Sides
    /\ donorPinned[side]
    /\ donorPinned' = [donorPinned EXCEPT ![side] = FALSE]
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, draining, resizing, bounded, roReclaimable, expandFlight,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   stoleRwWhileRoReclaimable, spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

(* Request an expansion of `target` by 1 unit (enforcing all 5 policy gates). *)
RequestExpand(target) ==
    /\ target \in Sides
    /\ ~expandFlight.active
    /\ ~draining \/ H("ExpandDuringDrain")
    /\ (~resizing /\ ~bounded) \/ H("ExpandDuringResizeOrBound")
    /\ LET donor == OtherSide(target)
           donorUnits == IF donor = "ro" THEN Len(roSlots) ELSE Len(rwSlots)
           freeUnits == Len(freeSlots)
           fromFree == freeUnits > 0
       IN /\ freeUnits > 0 \/ donorUnits > 0
          /\ ~fromFree =>
                /\ sessions <= 1 \/ H("ExpandWhileShared")
                /\ ~donorPinned[donor] \/ H("SpinOnPinnedDonor")
                /\ (target = "ro" => (~roReclaimable \/ H("RwToRoStealWhileRoReclaimable")))
          /\ expandFlight' = [active |-> TRUE, target |-> target, donor |-> donor,
                              fromFree |-> fromFree, units |-> 1]
          /\ expandedDuringDrain' = (expandedDuringDrain \/ draining)
          /\ expandedWhileConcurrent' = (expandedWhileConcurrent \/ resizing \/ bounded)
          /\ expandedWhileShared' = (expandedWhileShared \/ (~fromFree /\ sessions > 1))
          /\ stoleRwWhileRoReclaimable' =
                (stoleRwWhileRoReclaimable \/ (~fromFree /\ target = "ro" /\ roReclaimable))
          /\ spunOnPinnedDonor' = (spunOnPinnedDonor \/ (~fromFree /\ donorPinned[donor]))
          /\ everExpandedFromDonor' = (everExpandedFromDonor \/ ~fromFree)
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, draining, resizing, bounded, roReclaimable, donorPinned>>
    /\ UNCHANGED <<everMigrated, everDetachedWithPeer>>

(* Resized completion for the active `expandFlight`: `grew = TRUE` clears `donorPinned` on
   `target` (which just gained segments) and on `donor` (for cross-frontier shifts), matching
   `DualExpandPolicy::resized`; `grew = FALSE` on a cross-frontier shift marks
   `donorPinned[donor] = TRUE`. *)
ExpandResized(grew) ==
    /\ expandFlight.active
    /\ grew \in BOOLEAN
    /\ LET f == expandFlight
       IN /\ expandFlight' = NoFlight
          /\ donorPinned' =
               IF grew
               THEN [donorPinned EXCEPT ![f.target] = FALSE,
                                        ![f.donor] = IF ~f.fromFree THEN FALSE ELSE donorPinned[f.donor]]
               ELSE IF ~f.fromFree
               THEN [donorPinned EXCEPT ![f.donor] = TRUE]
               ELSE donorPinned
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, draining, resizing, bounded, roReclaimable,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   stoleRwWhileRoReclaimable, spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

(* ========================================================================= *)
(* Next-State Relation, Specification & Liveness                             *)
(* ========================================================================= *)

Next ==
    \/ \E t \in Sides, c \in 1..Cap : MapFree(t, c)
    \/ \E k \in RetireKinds, c \in 1..Cap : BeginRetire(k, c)
    \/ ObserveLeaseDrain
    \/ ObservePublishDrain
    \/ CompleteRetire
    \/ CancelRetire
    \/ \E s \in Sides : DetachOwnedTail(s) \/ DetachWithPeerTail(s) \/ DetachParkedOwned(s) \/ RestoreOne(s) \/ Rehome(s)
    \/ \E n \in 1..MaxSessions : SetSessions(n)
    \/ \E b \in BOOLEAN : SetDraining(b) \/ SetResizing(b) \/ SetBounded(b) \/ SetRoReclaimable(b)
    \/ \E s \in Sides : DonorFreed(s) \/ RequestExpand(s)
    \/ \E g \in BOOLEAN : ExpandResized(g)

Spec == Init /\ [][Next]_vars

Fairness ==
    /\ WF_vars(ObserveLeaseDrain)
    /\ WF_vars(ObservePublishDrain)
    /\ WF_vars(CompleteRetire)
    /\ WF_vars(\E g \in BOOLEAN : ExpandResized(g))

LiveSpec == Spec /\ Fairness

(* ========================================================================= *)
(* Safety Invariants, Liveness Properties & Non-Vacuity Witnesses            *)
(* ========================================================================= *)

TypeOK ==
    /\ roSlots \in Seq(Sides)
    /\ rwSlots \in Seq(Sides)
    /\ freeSlots \in Seq(Sides)
    /\ pending \in PendingRec
    /\ slidBeforeObserved \in BOOLEAN
    /\ droppedForeign \in BOOLEAN
    /\ detachedWhileBorrowed \in BOOLEAN
    /\ detachedBelowBound \in BOOLEAN
    /\ sessions \in 1..MaxSessions
    /\ draining \in BOOLEAN
    /\ resizing \in BOOLEAN
    /\ bounded \in BOOLEAN
    /\ roReclaimable \in BOOLEAN
    /\ donorPinned \in [Sides -> BOOLEAN]
    /\ expandFlight \in FlightRec
    /\ expandedWhileShared \in BOOLEAN
    /\ expandedDuringDrain \in BOOLEAN
    /\ expandedWhileConcurrent \in BOOLEAN
    /\ stoleRwWhileRoReclaimable \in BOOLEAN
    /\ spunOnPinnedDonor \in BOOLEAN
    /\ everMigrated \in BOOLEAN
    /\ everDetachedWithPeer \in BOOLEAN
    /\ everExpandedFromDonor \in BOOLEAN

DualPoolConservation == TotalHeld <= Cap

GuardPageIsolation ==
    /\ Len(roSlots) <= Cap
    /\ Len(rwSlots) <= Cap
    /\ TotalHeld <= Cap

SlideGuardAfterObserved == ~slidBeforeObserved

OwnerExactDetach == ~droppedForeign

NoBorrowedPeerDetach == ~detachedWhileBorrowed

NoUnboundedDetach == ~detachedBelowBound

ExpandSingleSession ==
    /\ ~expandedWhileShared
    /\ (expandFlight.active /\ ~expandFlight.fromFree) => sessions <= 1

NoExpandDuringDrain == ~expandedDuringDrain

NoConcurrentExpandOrBound == ~expandedWhileConcurrent

NoRwToRoStealWhileRoReclaimable == ~stoleRwWhileRoReclaimable

NoPinnedDonorSpin == ~spunOnPinnedDonor

(* Liveness properties (checked without SYMMETRY in MC_DualPoolLive). *)
PendingRetireCompletes == pending.active ~> ~pending.active
ExpandFlightCompletes == expandFlight.active ~> ~expandFlight.active

(* Non-vacuity witnesses. *)
NoMigrateWitness == ~everMigrated
NoDetachParkWitness == ~everDetachedWithPeer
NoExpandDonorWitness == ~everExpandedFromDonor

=============================================================================
