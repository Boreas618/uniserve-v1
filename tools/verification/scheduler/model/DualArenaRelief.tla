--------------------------- MODULE DualArenaRelief ---------------------------
(***************************************************************************)
(* Formal model of dual-arena (`[rw, ro]`) shortage relief isolation,      *)
(* zero-page preemption rejection, shortage-wait parking/waking, and       *)
(* zero-placed withheld-deadline guard (`core/src/serving/ops/`            *)
(* `{preemption,blocks,decision}.rs`, Track 1A-4).                         *)
(*                                                                         *)
(* Hazards switched on by name in `Hazards`:                               *)
(*   - `EvictRoCacheOnRwShortage`: an `rw` shortage evicts unheld cached   *)
(*     blocks from `ro` (`DualArenaReliefIsolation`).                      *)
(*   - `CreditRoEvictToRw`: an `ro` cache eviction is falsely credited as  *)
(*     `rw` room (`DualArenaReliefIsolation`).                             *)
(*   - `PreemptZeroPageVictim`: shortage relief preempts a candidate       *)
(*     holding zero `rw` pages (`NoZeroPagePreemption`).                   *)
(*   - `StarveDecodeBehindGrowingShortage`: growing prefills that hit      *)
(*     shortage stay ready instead of parking in `short_wait`, starving    *)
(*     ready decode continuations (`DecodeProgress`).                      *)
(*   - `SpinOnZeroPlaced`: `withheld_due` returns a deadline even when     *)
(*     zero rows of the open answer are placed (`NoZeroPlacedBusySpin`).   *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS
    Reqs,         \* finite set of active requests on the worker group
    IsDecode,     \* [Reqs -> BOOLEAN]: decode continuations vs prefills
    InitHeldRw,   \* [Reqs -> Nat]: initial `rw` pages held per request (may be 0)
    RwUnits,      \* total `rw` arena units
    RoUnits,      \* total `ro` arena units
    RoCachedInit, \* initial unheld prefix cache blocks in `ro` (<= RoUnits)
    Hazards       \* active hazard names ({} for the design)

On(hz) == hz \in Hazards

VARIABLES
    rwFree,          \* 0..RwUnits: free pages in `rw` arena
    roCached,        \* 0..RoUnits: unheld cached blocks in `ro` arena
    heldRw,          \* [Reqs -> 0..RwUnits]: pages each request holds in `rw`
    st,              \* [Reqs -> {"ready", "short_wait", "preempted", "done"}]
    growing,         \* BOOLEAN: `rw` arena has growth outstanding
    openPlaced,      \* 0..2: placed rows in the open decision answer
    openUnplaced,    \* 0..2: unplaced rows in the open decision answer
    withheldDue,     \* BOOLEAN: `withheld_due_at` returned `Some(...)`
    badRoEvict,      \* history: `rw` shortage or post-preemption reclaim evicted `ro`
    badRoCredit,     \* history: `ro` eviction was credited toward `rw` room
    badZeroPreempt,  \* history: a zero-page candidate (`heldRw = 0`) was preempted
    badZeroSpin,     \* history: `withheldDue` was TRUE while `openPlaced = 0`
    didPreempt,      \* witness: a positive-page victim was preempted
    didParkAndWake   \* witness: a shortage-parked request was woken

vars == <<rwFree, roCached, heldRw, st, growing, openPlaced, openUnplaced, withheldDue,
          badRoEvict, badRoCredit, badZeroPreempt, badZeroSpin, didPreempt, didParkAndWake>>

\* True iff an unparked growing prefill is currently saturating `Pick` with doomed
\* shortage retries (`rwFree = 0 /\ growing`).
GrowingPrefillReady ==
    \E p \in Reqs : ~IsDecode[p] /\ st[p] = "ready"

Init ==
    /\ rwFree = 0
    /\ roCached = RoCachedInit
    /\ heldRw = InitHeldRw
    /\ st = [r \in Reqs |-> "ready"]
    /\ growing = TRUE
    /\ openPlaced = 0
    /\ openUnplaced = 1
    /\ withheldDue = FALSE
    /\ badRoEvict = FALSE
    /\ badRoCredit = FALSE
    /\ badZeroPreempt = FALSE
    /\ badZeroSpin = FALSE
    /\ didPreempt = FALSE
    /\ didParkAndWake = FALSE

\* A growing prefill hitting shortage with no immediate relief parks in `short_wait`
\* (`Input::DeferShortage`), removing itself from `Pick` so ready decodes run.
\* Under `StarveDecodeBehindGrowingShortage`, it stays `"ready"` and retries forever.
PrefillShortagePark(r) ==
    /\ r \in Reqs
    /\ ~IsDecode[r]
    /\ st[r] = "ready"
    /\ rwFree = 0
    /\ growing
    /\ IF On("StarveDecodeBehindGrowingShortage")
       THEN st' = st
       ELSE st' = [st EXCEPT ![r] = "short_wait"]
    /\ UNCHANGED <<rwFree, roCached, heldRw, growing, openPlaced, openUnplaced, withheldDue,
                   badRoEvict, badRoCredit, badZeroPreempt, badZeroSpin, didPreempt, didParkAndWake>>

\* A ready decode continuation runs once no unparked growing prefill starves `Pick`,
\* finishes, releases its `rw` pages, and wakes shortage-parked requests.
DecodeStep(r) ==
    /\ r \in Reqs
    /\ IsDecode[r]
    /\ st[r] = "ready"
    /\ ~(growing /\ rwFree = 0 /\ GrowingPrefillReady)
    /\ rwFree + heldRw[r] <= RwUnits
    /\ rwFree' = rwFree + heldRw[r]
    /\ heldRw' = [heldRw EXCEPT ![r] = 0]
    /\ st' = [u \in Reqs |->
                IF u = r THEN "done"
                ELSE IF st[u] = "short_wait" THEN "ready"
                ELSE st[u]]
    /\ didParkAndWake' = (didParkAndWake \/ (\E u \in Reqs : st[u] = "short_wait"))
    /\ UNCHANGED <<roCached, growing, openPlaced, openUnplaced, withheldDue,
                   badRoEvict, badRoCredit, badZeroPreempt, badZeroSpin, didPreempt>>

\* Dual-arena `rw` shortage relief: must never evict or credit `ro` cached blocks
\* (`DualArenaReliefIsolation`) and must never preempt a zero-page candidate
\* (`NoZeroPagePreemption`).
RelieveRwShortage(r, v) ==
    /\ r \in Reqs /\ v \in Reqs
    /\ st[r] = "ready"
    /\ st[v] \in {"ready", "short_wait"}
    /\ rwFree = 0
    /\ ~growing
    /\ (heldRw[v] > 0 \/ On("PreemptZeroPageVictim"))
    /\ LET evictRo == On("EvictRoCacheOnRwShortage") /\ roCached > 0
           creditRo == On("CreditRoEvictToRw") /\ roCached > 0
           freedRw == heldRw[v]
           nextRw == IF creditRo THEN rwFree + freedRw + 1 ELSE rwFree + freedRw
       IN /\ nextRw <= RwUnits
          /\ roCached' = IF evictRo \/ creditRo THEN roCached - 1 ELSE roCached
          /\ rwFree' = nextRw
          /\ heldRw' = [heldRw EXCEPT ![v] = 0]
          /\ st' = [st EXCEPT ![v] = "preempted"]
          /\ badRoEvict' = (badRoEvict \/ evictRo)
          /\ badRoCredit' = (badRoCredit \/ creditRo)
          /\ badZeroPreempt' = (badZeroPreempt \/ heldRw[v] = 0)
          /\ didPreempt' = (didPreempt \/ heldRw[v] > 0)
    /\ UNCHANGED <<growing, openPlaced, openUnplaced, withheldDue, badZeroSpin, didParkAndWake>>

\* A ready prefill finishes once `rw` room is available.
PrefillFinish(r) ==
    /\ r \in Reqs
    /\ ~IsDecode[r]
    /\ st[r] = "ready"
    /\ rwFree > 0
    /\ rwFree + heldRw[r] <= RwUnits
    /\ rwFree' = rwFree + heldRw[r]
    /\ heldRw' = [heldRw EXCEPT ![r] = 0]
    /\ st' = [st EXCEPT ![r] = "done"]
    /\ UNCHANGED <<roCached, growing, openPlaced, openUnplaced, withheldDue,
                   badRoEvict, badRoCredit, badZeroPreempt, badZeroSpin, didPreempt, didParkAndWake>>

\* Arena growth finishes (`Message::Growing(_, None)`), waking parked requests.
GrowthArrives ==
    /\ growing
    /\ growing' = FALSE
    /\ st' = [u \in Reqs |-> IF st[u] = "short_wait" THEN "ready" ELSE st[u]]
    /\ didParkAndWake' = (didParkAndWake \/ (\E u \in Reqs : st[u] = "short_wait"))
    /\ UNCHANGED <<rwFree, roCached, heldRw, openPlaced, openUnplaced, withheldDue,
                   badRoEvict, badRoCredit, badZeroPreempt, badZeroSpin, didPreempt>>

\* A preempted request readmits once room is available.
Readmit(r) ==
    /\ r \in Reqs
    /\ st[r] = "preempted"
    /\ rwFree > 0
    /\ st' = [st EXCEPT ![r] = "ready"]
    /\ UNCHANGED <<rwFree, roCached, heldRw, growing, openPlaced, openUnplaced, withheldDue,
                   badRoEvict, badRoCredit, badZeroPreempt, badZeroSpin, didPreempt, didParkAndWake>>

\* Open decision answer update (`Serving::withheld_due_at`):
\* `withheldDue` is TRUE only when at least one row is placed beside an unplaced row
\* (`NoZeroPlacedBusySpin`). Under `SpinOnZeroPlaced`, any unplaced row sets it TRUE.
UpdateOpenAnswer(p, u) ==
    /\ p \in 0..2 /\ u \in 0..2 /\ p + u >= 1
    /\ LET due == IF On("SpinOnZeroPlaced") THEN (u > 0) ELSE (p > 0 /\ u > 0)
       IN /\ openPlaced' = p
          /\ openUnplaced' = u
          /\ withheldDue' = due
          /\ badZeroSpin' = (badZeroSpin \/ (p = 0 /\ due))
    /\ UNCHANGED <<rwFree, roCached, heldRw, st, growing,
                   badRoEvict, badRoCredit, badZeroPreempt, didPreempt, didParkAndWake>>

Next ==
    \/ \E r \in Reqs : PrefillShortagePark(r) \/ DecodeStep(r) \/ PrefillFinish(r) \/ Readmit(r)
    \/ \E r \in Reqs, v \in Reqs : RelieveRwShortage(r, v)
    \/ GrowthArrives
    \/ \E p \in 0..2, u \in 0..2 : UpdateOpenAnswer(p, u)

Spec == Init /\ [][Next]_vars

\* Fairness on parking growing prefills and stepping ready decodes: decode progress
\* must hold BEFORE `GrowthArrives` (no fairness needed on `GrowthArrives`).
FairSpec ==
    /\ Spec
    /\ \A r \in Reqs : WF_vars(PrefillShortagePark(r)) /\ WF_vars(DecodeStep(r)) /\ WF_vars(Readmit(r))
=============================================================================
