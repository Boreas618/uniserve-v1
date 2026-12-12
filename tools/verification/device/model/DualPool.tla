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
(*    `NoConcurrentExpandOrBound`, `NoPinnedDonorSpin`).                   *)
(* 5. Page relocation (`DualPoolInput::Relocate`): a side gives back the   *)
(*    peer-owned handles it maps; the side-owned handles above its new top *)
(*    are mapped a second time into the holes the peer handles leave, so   *)
(*    their pages keep their bytes and change only their address. The old  *)
(*    addresses stay mapped as aliases until every page on them was        *)
(*    repointed and no launch issued against them is in flight (`Unalias`).*)
(*    Pages and in-flight launches are ghost state per address, switched   *)
(*    on by `Traffic` (`NoPageLost`, `NoRebindUnderLaunch`,                *)
(*    `NoUnaliasUnderLaunch`, `NoMapOverAlias`, `AliasInsideCapacity`,     *)
(*    `RelocateKeepsOwned`, `RelocationCompletes`).                        *)
(*                                                                         *)
(* Each defect class is switched on by name in `Hazards`.                  *)
(***************************************************************************)

EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Cap,            \* physical segment capacity N >= 1
    MaxSessions,    \* upper bound on open session count >= 2
    Hazards,        \* named defect switches ({} for the design)
    Traffic         \* BOOLEAN: whether steps place pages and issue launches (relocation ghost state)

Sides == {"ro", "rw"}
OtherSide(s) == IF s = "ro" THEN "rw" ELSE "ro"
RetireKinds == {"migrate_ro_to_rw", "migrate_rw_to_ro", "park_ro", "park_rw"}
(* A relocation of a side is pending while the old addresses of its moved handles are aliases. *)
RelocateKinds == {"relocate_ro", "relocate_rw"}
RelocateKind(side) == IF side = "ro" THEN "relocate_ro" ELSE "relocate_rw"

NeedsPublishDrain(k) == k \in {"migrate_ro_to_rw", "migrate_rw_to_ro", "park_ro"}
RetireSource(k) ==
    IF k \in {"migrate_ro_to_rw", "park_ro", "relocate_ro"} THEN "ro" ELSE "rw"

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
    donorPinned,    \* [Sides -> BOOLEAN]: event-driven pinned-donor bits
    expandFlight,   \* "none" or [target, donor, fromFree, units]
    expandedWhileShared,       \* TRUE if cross-frontier Expand admitted with sessions > 1
    expandedDuringDrain,       \* TRUE if Expand admitted while draining
    expandedWhileConcurrent,   \* TRUE if Expand admitted while resizing or bounded
    spunOnPinnedDonor,         \* TRUE if cross-frontier Expand admitted with donorPinned

    (* --- Page relocation: aliases and the ghost state of pages and launches --- *)
    pages,          \* [Sides -> SUBSET 1..Cap]: the slot positions whose handle holds a live page
    launches,       \* SUBSET (Sides \X 1..Cap): the addresses in-flight launches were issued against
    aliases,        \* SUBSET AliasRec: old addresses of moved handles, still mapped, and their new slots
    repointed,      \* SUBSET 1..Cap: alias sources whose pages the tables now address at the new slot
    lostPage,             \* TRUE if a handle holding a live page left the side's mapped slots
    reboundUnderLaunch,   \* TRUE if Relocate unmapped or rebound an address an in-flight launch uses
    unaliasedUnderLaunch, \* TRUE if an alias was unmapped before its pages moved and its launches ended
    brokeOwnership,       \* TRUE if Relocate changed an owned count, kept a borrowed handle, or left a mover

    (* --- Non-vacuity witnesses --- *)
    everMigrated,
    everDetachedWithPeer,
    everExpandedFromDonor,
    everRelocatedPage,
    everUnaliased

relocVars == <<pages, launches, aliases, repointed, lostPage, reboundUnderLaunch,
               unaliasedUnderLaunch, brokeOwnership>>
poolVars == <<roSlots, rwSlots, freeSlots, pending, slidBeforeObserved, droppedForeign,
              detachedWhileBorrowed, detachedBelowBound, relocVars>>
policyVars == <<sessions, draining, resizing, bounded, donorPinned, expandFlight,
                expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                spunOnPinnedDonor>>
witnessVars == <<everMigrated, everDetachedWithPeer, everExpandedFromDonor, everRelocatedPage,
                 everUnaliased>>
vars == <<roSlots, rwSlots, freeSlots, pending, slidBeforeObserved, droppedForeign,
          detachedWhileBorrowed, detachedBelowBound,
          sessions, draining, resizing, bounded, donorPinned, expandFlight,
          expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
          spunOnPinnedDonor,
          everMigrated, everDetachedWithPeer, everExpandedFromDonor, everRelocatedPage,
          everUnaliased, relocVars>>

TotalHeld == Len(roSlots) + Len(rwSlots) + Len(freeSlots)

PeerBorrowed(sub) ==
    IF sub = "ro"
    THEN \E i \in 1..Len(rwSlots) : rwSlots[i] = "ro"
    ELSE \E i \in 1..Len(roSlots) : roSlots[i] = "rw"

PendingRec ==
    [active : BOOLEAN, kind : RetireKinds \cup RelocateKinds, count : 1..Cap,
     leaseDrained : BOOLEAN, publishDrained : BOOLEAN]

(* An alias: the handle mapped at `dst` of `side` is also still mapped at its old slot `src`. *)
AliasRec == [side : Sides, src : 1..Cap, dst : 1..Cap]

SlotsOf(side) == IF side = "ro" THEN roSlots ELSE rwSlots

(* The handles `owner` owns across both sides and the parked handles. *)
TotalOwned(ro, rw, free, owner) == CountSide(ro, owner) + CountSide(rw, owner) + CountSide(free, owner)

(* The page at `pos` of `side` sits on a moved handle whose tables still name the old address. *)
ViaAlias(side, pos) == \E a \in aliases : a.side = side /\ a.dst = pos /\ a.src \notin repointed

(* The address a step's tables name for a page held at `pos` of `side`. *)
TableAddress(side, pos) ==
    IF ViaAlias(side, pos)
    THEN (CHOOSE a \in aliases : a.side = side /\ a.dst = pos).src
    ELSE pos

(* No page lies on, and no launch was issued against, the positions of `side` from `from` on:
   what the scheduler's bound and the pool's stamps establish before a tail leaves a side. *)
TailClear(side, from) ==
    /\ \A p \in pages[side] : p < from
    /\ \A l \in launches : l[1] = side => l[2] < from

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
    /\ donorPinned = [s \in Sides |-> FALSE]
    /\ expandFlight = NoFlight
    /\ expandedWhileShared = FALSE
    /\ expandedDuringDrain = FALSE
    /\ expandedWhileConcurrent = FALSE
    /\ spunOnPinnedDonor = FALSE
    /\ pages = [s \in Sides |-> {}]
    /\ launches = {}
    /\ aliases = {}
    /\ repointed = {}
    /\ lostPage = FALSE
    /\ reboundUnderLaunch = FALSE
    /\ unaliasedUnderLaunch = FALSE
    /\ brokeOwnership = FALSE
    /\ everMigrated = FALSE
    /\ everDetachedWithPeer = FALSE
    /\ everExpandedFromDonor = FALSE
    /\ everRelocatedPage = FALSE
    /\ everUnaliased = FALSE

(* ========================================================================= *)
(* Part 1: DualPool Actions (`core/src/dual_pool/mod.rs`)                        *)
(* ========================================================================= *)

(* Map `count` parked handles from `freeSlots` into `target`, preferring `target`-owned
   handles first (front-to-back for `"ro"`, back-to-front for `"rw"`) before borrowing
   peer-owned handles (`OwnerFirstMapFree`). The next slots of a side may be the old addresses
   of its moved handles, so nothing maps while a relocation keeps them as aliases.
   Hazard MapOverAlias maps into the relocating side while its aliases are still mapped. *)
MapFree(target, count) ==
    /\ ~pending.active
       \/ (H("MapOverAlias") /\ pending.kind \in RelocateKinds
           /\ RetireSource(pending.kind) = target)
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
    /\ UNCHANGED relocVars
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
    /\ UNCHANGED relocVars
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Record observation that all launch leases covering the retiring range returned. A
   relocation's observation is `ObserveAliasDrain`, which states what its leases cover. *)
ObserveLeaseDrain ==
    /\ pending.active
    /\ pending.kind \in RetireKinds
    /\ ~pending.leaseDrained
    /\ pending' = [pending EXCEPT !.leaseDrained = TRUE]
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED relocVars
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Record observation that all in-flight Publisher copies finished. *)
ObservePublishDrain ==
    /\ pending.active
    /\ ~pending.publishDrained
    /\ pending' = [pending EXCEPT !.publishDrained = TRUE]
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED relocVars
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Phase 2: complete VMM range move/park once required drains are observed. The retiring tail
   holds no page and no launch by then: the scheduler's bound kept pages out of it and the pool's
   stamps let none leave before its readers ended (`TailClear`). A relocation completes by
   `Unalias` instead.
   Hazard SlideGuardBeforeObserved completes even before drains are observed. *)
CompleteRetire ==
    /\ pending.active
    /\ pending.kind \in RetireKinds
    /\ LET ready == pending.leaseDrained /\ (~NeedsPublishDrain(pending.kind) \/ pending.publishDrained)
           k == pending.kind
           c == pending.count
       IN /\ ready \/ H("SlideGuardBeforeObserved")
          /\ TailClear(RetireSource(k), Len(SlotsOf(RetireSource(k))) - c + 1)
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
    /\ UNCHANGED relocVars
    /\ UNCHANGED policyVars
    /\ UNCHANGED <<everDetachedWithPeer, everExpandedFromDonor, everRelocatedPage, everUnaliased>>

(* Cancel a pending retire before VMM remapping. A relocation is not cancelled: its peer handles
   left and its moved handles are already mapped at their new slots; it completes by `Unalias`. *)
CancelRetire ==
    /\ pending.active
    /\ pending.kind \in RetireKinds
    /\ pending' = NoPending
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED relocVars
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
    /\ TailClear(sub, Len(SlotsOf(sub)))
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
    /\ UNCHANGED relocVars
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Symmetrical detach when 1 borrowed peer handle sits atop an owned handle at the tail:
   parks the peer handle into freeSlots and releases ONLY the sub-owned handle below it. *)
DetachWithPeerTail(sub) ==
    /\ ~pending.active
    /\ sub \in Sides
    /\ TailClear(sub, Len(SlotsOf(sub)) - 1)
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
    /\ UNCHANGED relocVars
    /\ UNCHANGED policyVars
    /\ UNCHANGED <<everMigrated, everExpandedFromDonor, everRelocatedPage, everUnaliased>>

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
    /\ UNCHANGED relocVars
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
    /\ UNCHANGED relocVars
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
    /\ UNCHANGED relocVars
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* ========================================================================= *)
(* Part 2: Page Relocation (`DualPoolInput::Relocate`) and its ghost traffic  *)
(* ========================================================================= *)

(* Steps place a page on a mapped slot of a side; a retiring tail takes none, as the extent the
   retire shrank bounds the scheduler's placements. A page on a borrowed handle is ordinary until
   the side relocates. *)
PlacePage(side, pos) ==
    /\ Traffic
    /\ side \in Sides
    /\ pos \in 1..Len(SlotsOf(side))
    /\ pos \notin pages[side]
    /\ ~(pending.active /\ pending.kind \in RetireKinds /\ RetireSource(pending.kind) = side
         /\ pos > Len(SlotsOf(side)) - pending.count)
    /\ pages' = [pages EXCEPT ![side] = @ \cup {pos}]
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, pending, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED <<launches, aliases, repointed, lostPage, reboundUnderLaunch,
                   unaliasedUnderLaunch, brokeOwnership>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* A step is launched against the address its tables name for a page: the old address of a
   moved handle until its pages were repointed, the slot itself otherwise. *)
Launch(side, pos) ==
    /\ Traffic
    /\ side \in Sides
    /\ \E q \in pages[side] : TableAddress(side, q) = pos
    /\ <<side, pos>> \notin launches
    /\ launches' = launches \cup {<<side, pos>>}
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, pending, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED <<pages, aliases, repointed, lostPage, reboundUnderLaunch,
                   unaliasedUnderLaunch, brokeOwnership>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* The device passed a launch and the host observed it. *)
LaunchEnd(l) ==
    /\ l \in launches
    /\ launches' = launches \ {l}
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, pending, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED <<pages, aliases, repointed, lostPage, reboundUnderLaunch,
                   unaliasedUnderLaunch, brokeOwnership>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* A page leaves its slot (its request handed over, or its block released): the pool returns its
   bytes only once every step that read it ended (the stamps of its readers). *)
ReleasePage(side, pos) ==
    /\ side \in Sides
    /\ pos \in pages[side]
    /\ <<side, pos>> \notin launches
    /\ <<side, TableAddress(side, pos)>> \notin launches
    /\ pages' = [pages EXCEPT ![side] = @ \ {pos}]
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, pending, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED <<launches, aliases, repointed, lostPage, reboundUnderLaunch,
                   unaliasedUnderLaunch, brokeOwnership>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Phase 1 (`DualPoolInput::Relocate`): `side` gives back every peer-owned handle it maps. Its
   new top is `L`, its slot count less the borrowed handles; the borrowed slots below `L` are
   holes, the side-owned handles above `L` move, the p-th mover into the p-th hole, both in
   ascending slot order. Every borrowed handle is parked (at the back for `"rw"`, at the front
   for `"ro"`, as a park of the side's tail does); each mover is mapped a second time at its
   hole, so its pages keep their bytes, and its old slot stays mapped as an alias until
   `Unalias`. The borrowed slots must hold no page and no launch: the pool returned their pages
   only after their readers' stamps, and the scheduler's fence placed none there since.
   Hazard RelocateUndrained relocates while a borrowed slot still holds a page or a launch. *)
Relocate(side) ==
    LET S        == SlotsOf(side)
        peer     == OtherSide(side)
        borrowed == {i \in 1..Len(S) : S[i] = peer}
        L        == Len(S) - Cardinality(borrowed)
        holes    == {i \in 1..L : S[i] = peer}
        movers   == {i \in (L + 1)..Len(S) : S[i] = side}
        moved    == {[side |-> side, src |-> NthIn(movers, p), dst |-> NthIn(holes, p)] :
                        p \in 1..Cardinality(holes)}
        parked   == RepeatSide(peer, Cardinality(borrowed))
        newS     == RepeatSide(side, L)
        newRo    == IF side = "ro" THEN newS ELSE roSlots
        newRw    == IF side = "rw" THEN newS ELSE rwSlots
        newFree  == IF side = "rw" THEN freeSlots \o parked ELSE parked \o freeSlots
    IN
    /\ ~pending.active
    /\ side \in Sides
    /\ borrowed # {}
    /\ (\A i \in borrowed : i \notin pages[side] /\ <<side, i>> \notin launches)
       \/ H("RelocateUndrained")
    /\ roSlots' = newRo
    /\ rwSlots' = newRw
    /\ freeSlots' = newFree
    /\ pages' = [pages EXCEPT ![side] =
                    {i \in pages[side] : i <= L /\ S[i] = side}
                    \cup {a.dst : a \in {b \in moved : b.src \in pages[side]}}]
    /\ aliases' = moved
    /\ repointed' = {}
    /\ pending' = IF holes = {}
                  THEN NoPending
                  ELSE [active |-> TRUE, kind |-> RelocateKind(side), count |-> Cardinality(holes),
                        leaseDrained |-> FALSE, publishDrained |-> TRUE]
    /\ lostPage' = (lostPage \/ borrowed \cap pages[side] # {})
    /\ reboundUnderLaunch' = (reboundUnderLaunch \/ \E i \in borrowed : <<side, i>> \in launches)
    /\ brokeOwnership' =
         \/ brokeOwnership
         \/ \E o \in Sides : TotalOwned(newRo, newRw, newFree, o)
                                # TotalOwned(roSlots, rwSlots, freeSlots, o)
         \/ \E i \in 1..L : newS[i] # side
         \/ Cardinality(holes) # Cardinality(movers)
    /\ everRelocatedPage' = (everRelocatedPage \/ \E a \in moved : a.src \in pages[side])
    /\ UNCHANGED <<launches, slidBeforeObserved, droppedForeign, detachedWhileBorrowed,
                   detachedBelowBound, unaliasedUnderLaunch>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED <<everMigrated, everDetachedWithPeer, everExpandedFromDonor, everUnaliased>>

(* Phase 2: the pool repointed the pages of one moved handle (moves whose source and destination
   are the same bytes, carried out with no copy): steps launched from now on name the new slot,
   steps launched before may still read the old address. *)
Repoint(a) ==
    /\ a \in aliases
    /\ a.src \notin repointed
    /\ repointed' = repointed \cup {a.src}
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, pending, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED <<pages, launches, aliases, lostPage, reboundUnderLaunch,
                   unaliasedUnderLaunch, brokeOwnership>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Phase 3a: the launches issued against the old addresses returned, observed only once every
   moved handle's pages were repointed (the extent shrinks then, `Extent::is_returned`). *)
ObserveAliasDrain ==
    /\ pending.active
    /\ pending.kind \in RelocateKinds
    /\ ~pending.leaseDrained
    /\ \A a \in aliases : a.src \in repointed /\ <<a.side, a.src>> \notin launches
    /\ pending' = [pending EXCEPT !.leaseDrained = TRUE]
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED relocVars
    /\ UNCHANGED policyVars
    /\ UNCHANGED witnessVars

(* Phase 3b (`CompleteRetire` of a relocation): the old addresses are unmapped.
   Hazard UnaliasBeforeDrain unmaps them before the drain was observed. *)
Unalias ==
    /\ pending.active
    /\ pending.kind \in RelocateKinds
    /\ pending.leaseDrained \/ H("UnaliasBeforeDrain")
    /\ unaliasedUnderLaunch' =
         (unaliasedUnderLaunch
          \/ \E a \in aliases : a.src \notin repointed \/ <<a.side, a.src>> \in launches)
    /\ aliases' = {}
    /\ repointed' = {}
    /\ pending' = NoPending
    /\ everUnaliased' = TRUE
    /\ UNCHANGED <<roSlots, rwSlots, freeSlots, slidBeforeObserved, droppedForeign,
                   detachedWhileBorrowed, detachedBelowBound>>
    /\ UNCHANGED <<pages, launches, lostPage, reboundUnderLaunch, brokeOwnership>>
    /\ UNCHANGED policyVars
    /\ UNCHANGED <<everMigrated, everDetachedWithPeer, everExpandedFromDonor, everRelocatedPage>>

(* ========================================================================= *)
(* Part 3: DualExpandPolicy Actions (`core/src/dual_pool/expand.rs`)         *)
(* ========================================================================= *)

SetSessions(n) ==
    /\ n \in 1..MaxSessions
    /\ n # sessions
    /\ sessions' = n
    /\ expandFlight' = IF n > 1 /\ expandFlight.active /\ ~expandFlight.fromFree
                       THEN NoFlight ELSE expandFlight
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<draining, resizing, bounded, donorPinned,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

SetDraining(d) ==
    /\ d \in BOOLEAN /\ d # draining
    /\ draining' = d
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, resizing, bounded, donorPinned, expandFlight,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

SetResizing(r) ==
    /\ r \in BOOLEAN /\ r # resizing
    /\ resizing' = r
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, draining, bounded, donorPinned, expandFlight,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

SetBounded(b) ==
    /\ b \in BOOLEAN /\ b # bounded
    /\ bounded' = b
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, draining, resizing, donorPinned, expandFlight,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

(* Event-driven wake: pages/blocks freed on `side`, clearing `donorPinned[side]`. *)
DonorFreed(side) ==
    /\ side \in Sides
    /\ donorPinned[side]
    /\ donorPinned' = [donorPinned EXCEPT ![side] = FALSE]
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, draining, resizing, bounded, expandFlight,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

(* Request an expansion of `target` by 1 unit (enforcing the four policy gates: drain, resize
   or bound, single session and pinned donor). RO takes RW's surplus before it evicts cached
   blocks, so no gate keeps RW from giving RO a segment while RO holds unheld blocks. *)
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
          /\ expandFlight' = [active |-> TRUE, target |-> target, donor |-> donor,
                              fromFree |-> fromFree, units |-> 1]
          /\ expandedDuringDrain' = (expandedDuringDrain \/ draining)
          /\ expandedWhileConcurrent' = (expandedWhileConcurrent \/ resizing \/ bounded)
          /\ expandedWhileShared' = (expandedWhileShared \/ (~fromFree /\ sessions > 1))
          /\ spunOnPinnedDonor' = (spunOnPinnedDonor \/ (~fromFree /\ donorPinned[donor]))
          /\ everExpandedFromDonor' = (everExpandedFromDonor \/ ~fromFree)
    /\ UNCHANGED poolVars
    /\ UNCHANGED <<sessions, draining, resizing, bounded, donorPinned>>
    /\ UNCHANGED <<everMigrated, everDetachedWithPeer, everRelocatedPage, everUnaliased>>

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
    /\ UNCHANGED <<sessions, draining, resizing, bounded,
                   expandedWhileShared, expandedDuringDrain, expandedWhileConcurrent,
                   spunOnPinnedDonor>>
    /\ UNCHANGED witnessVars

(* ========================================================================= *)
(* Next-State Relation, Specification & Liveness                             *)
(* ========================================================================= *)

(* The pool's own actions: its slots, its two-phase retires, detach, restore, rehome, and the
   relocation with the pages and launches of steps. *)
PoolNext ==
    \/ \E t \in Sides, c \in 1..Cap : MapFree(t, c)
    \/ \E k \in RetireKinds, c \in 1..Cap : BeginRetire(k, c)
    \/ ObserveLeaseDrain
    \/ ObservePublishDrain
    \/ CompleteRetire
    \/ CancelRetire
    \/ \E s \in Sides : DetachOwnedTail(s) \/ DetachWithPeerTail(s) \/ DetachParkedOwned(s) \/ RestoreOne(s) \/ Rehome(s)
    \/ \E s \in Sides : Relocate(s)
    \/ \E a \in aliases : Repoint(a)
    \/ ObserveAliasDrain
    \/ Unalias
    \/ \E s \in Sides, p \in 1..Cap : PlacePage(s, p) \/ Launch(s, p) \/ ReleasePage(s, p)
    \/ \E l \in launches : LaunchEnd(l)

(* The expansion policy's environment and admissions; they change no pool variable. *)
PolicyNext ==
    \/ \E n \in 1..MaxSessions : SetSessions(n)
    \/ \E b \in BOOLEAN : SetDraining(b) \/ SetResizing(b) \/ SetBounded(b)
    \/ \E s \in Sides : DonorFreed(s) \/ RequestExpand(s)
    \/ \E g \in BOOLEAN : ExpandResized(g)

Next == PoolNext \/ PolicyNext

Spec == Init /\ [][Next]_vars

(* The pool alone: the relocation configurations check pages and launches without the policy,
   whose actions change no pool variable. *)
PoolSpec == Init /\ [][PoolNext]_vars

(* A relocation ends once its moved pages were repointed and the launches against their old
   addresses ended, each of which happens under weak fairness. *)
RelocationFairness ==
    /\ \A a \in AliasRec : WF_vars(Repoint(a))
    /\ \A s \in Sides, p \in 1..Cap : WF_vars(LaunchEnd(<<s, p>>))
    /\ WF_vars(ObserveAliasDrain)
    /\ WF_vars(Unalias)

Fairness ==
    /\ WF_vars(ObserveLeaseDrain)
    /\ WF_vars(ObservePublishDrain)
    /\ WF_vars(CompleteRetire)
    /\ WF_vars(\E g \in BOOLEAN : ExpandResized(g))
    /\ RelocationFairness

LiveSpec == Spec /\ Fairness

PoolLiveSpec == PoolSpec /\ RelocationFairness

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
    /\ donorPinned \in [Sides -> BOOLEAN]
    /\ expandFlight \in FlightRec
    /\ expandedWhileShared \in BOOLEAN
    /\ expandedDuringDrain \in BOOLEAN
    /\ expandedWhileConcurrent \in BOOLEAN
    /\ spunOnPinnedDonor \in BOOLEAN
    /\ everMigrated \in BOOLEAN
    /\ everDetachedWithPeer \in BOOLEAN
    /\ everExpandedFromDonor \in BOOLEAN

(* The types of the relocation's variables, apart from `TypeOK` so the slot-level safety proof
   (`proof/DualPoolProof.tla`) reads only the variables its properties state. *)
RelocTypeOK ==
    /\ pages \in [Sides -> SUBSET (1..Cap)]
    /\ launches \subseteq Sides \X (1..Cap)
    /\ aliases \subseteq AliasRec
    /\ repointed \subseteq 1..Cap
    /\ lostPage \in BOOLEAN
    /\ reboundUnderLaunch \in BOOLEAN
    /\ unaliasedUnderLaunch \in BOOLEAN
    /\ brokeOwnership \in BOOLEAN
    /\ everRelocatedPage \in BOOLEAN
    /\ everUnaliased \in BOOLEAN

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

NoPinnedDonorSpin == ~spunOnPinnedDonor

(* Every page lies on a mapped slot of its side, and no handle holding a live page was parked. *)
NoPageLost ==
    /\ ~lostPage
    /\ \A s \in Sides : pages[s] \subseteq 1..Len(SlotsOf(s))

(* Relocate never unmapped or rebound an address a launch in flight was issued against. *)
NoRebindUnderLaunch == ~reboundUnderLaunch

(* An alias is unmapped only once its pages were repointed and no launch against it is in
   flight. *)
NoUnaliasUnderLaunch == ~unaliasedUnderLaunch

(* No handle is mapped at an old address while it is an alias. *)
NoMapOverAlias == \A a \in aliases : a.src > Len(SlotsOf(a.side))

(* An alias lies inside the side's window and names a lower slot the side maps. *)
AliasInsideCapacity ==
    \A a \in aliases : /\ a.src \in 1..Cap
                        /\ a.dst \in 1..Len(SlotsOf(a.side))
                        /\ a.dst < a.src

(* Relocate keeps every owner's handle count, maps only side-owned handles in the side, moves
   every side-owned handle above the new top (one per hole), and while its aliases are mapped
   the side borrows no handle and the relocation is the one pending operation. *)
RelocateKeepsOwned ==
    /\ ~brokeOwnership
    /\ \A a \in aliases : ~PeerBorrowed(OtherSide(a.side))
    /\ (aliases # {}) => (pending.active /\ pending.kind \in RelocateKinds)

(* Liveness properties (checked without SYMMETRY in MC_DualPoolLive). *)
PendingRetireCompletes == pending.active ~> ~pending.active
ExpandFlightCompletes == expandFlight.active ~> ~expandFlight.active
RelocationCompletes == (aliases # {}) ~> (aliases = {})

(* Non-vacuity witnesses. *)
NoMigrateWitness == ~everMigrated
NoDetachParkWitness == ~everDetachedWithPeer
NoExpandDonorWitness == ~everExpandedFromDonor
NoRelocatedPageWitness == ~everRelocatedPage
NoUnaliasWitness == ~everUnaliased

=============================================================================
