---------------------------- MODULE SharedCapTail ----------------------------
(***************************************************************************)
(* Formal model of `BufferPool` authoritative shared-region session caps,  *)
(* active-writer classification, `Output::RegionCapLifted`, and dual-arena *)
(* tail reclaim ordering (`core/src/buffer_pool/{sessions,pages,state}.rs` *)
(* Track 1A-2 & 1A-3).                                                     *)
(*                                                                         *)
(* Hazards switched on by name in `Hazards`:                               *)
(*   - `UncappedSharedResizePastPeerMapped`: `Resize` ignores              *)
(*     `ActivePeerCap(s)` and resizes past an active writer peer's mapped  *)
(*     ceiling (violates `ActiveWriterCapExact`).                          *)
(*   - `DeadlockedDrainedLenderCap`: `IsActiveWriter` treats a drained     *)
(*     predecessor holding only lent owners (`activeOwners = 0 /\          *)
(*     lentOwners > 0`) as an active writer, deadlocking successor growth  *)
(*     (violates `DrainedLenderUnblocksSuccessor`).                        *)
(*   - `AdmittingIdlePeerUncapped`: `IsActiveWriter` treats an older peer  *)
(*     with no active owner as passive while its admission is still open,  *)
(*     so a successor grows past the units of a peer that may attach an    *)
(*     owner and step there (violates `ActiveWriterCapExact`).             *)
(*   - WaitingForLendReturn makes a short reclaim wait for a drained      *)
(*     lender's pages. Returning the lend requires the very growth that   *)
(*     this wait prevents.                                                *)
(*   - `ReclaimBelowReach`: `SafeReclaimBound` drops below `running_reach` *)
(*     (violates `TailReclaimSafe`).                                       *)
(*   - `ReclaimRwBeforeRoUnpinned`: `TailReclaim` selects mutable `rw`     *)
(*     before retained immutable `ro` while `ro` still has releasable      *)
(*     segments (violates `TailReclaimSafe`).                              *)
(*   - `DeadlockedWriteArenaBound`: non-preempting `TailReclaimRw` bounds  *)
(*     mutable `rw` at or below `rwRunReach` while `rwRunReach > 0`        *)
(*     (violates `TailReclaimSafe`).                                       *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS
    Sessions,    \* finite set of sessions sharing a device region
    Epoch,       \* [Sessions -> Nat]: epoch number per session
    Successor,   \* the promoted successor session (element of Sessions)
    MaxUnits,    \* maximum addressable units of the shared region (>= 2)
    MaxOwners,   \* maximum owners per session (>= 1)
    Hazards      \* active hazard names ({} for the design)

On(hz) == hz \in Hazards

Min2(a, b) == IF a <= b THEN a ELSE b
Max2(a, b) == IF a >= b THEN a ELSE b

VARIABLES
    open,          \* SUBSET Sessions: currently open sessions
    admits,        \* [Sessions -> BOOLEAN]: admission open (`Request::Admission`)
    mapped,        \* [Sessions -> 0..MaxUnits]: authoritative mapped ceiling per session
    activeOwners,  \* [Sessions -> 0..MaxOwners]: un-lent active owners per session
    lentOwners,    \* [Sessions -> 0..MaxOwners]: lent owners awaiting borrower import
    ledgerSize,    \* 0..MaxUnits: authoritative arena ledger size
    capLifted,     \* BOOLEAN: Output::RegionCapLifted emitted
    roReach,       \* 0..MaxUnits: authoritative reach on retained immutable `ro`
    roRunReach,    \* 0..MaxUnits: authoritative running_reach on `ro`
    rwReach,       \* 0..MaxUnits: authoritative reach on local mutable `rw`
    rwRunReach,    \* 0..MaxUnits: authoritative running_reach on `rw`
    badCapResize,  \* history flag: Resize exceeded an active writer peer's mapped ceiling
    badTailBelow,  \* history flag: TailReclaim shrunk below running_reach
    badTailOrder,  \* history flag: TailReclaim picked `rw` while `ro` still had releasable tail
    badRwStarve,   \* history flag: TailReclaimRw bounded `rw` <= `rwRunReach` while running > 0
    roReclaimed    \* history flag: retained `ro` tail was reclaimed (witness)

vars == <<open, admits, mapped, activeOwners, lentOwners, ledgerSize, capLifted,
          roReach, roRunReach, rwReach, rwRunReach,
          badCapResize, badTailBelow, badTailOrder, badRwStarve, roReclaimed>>

\* Whether `peer` runs no step: an older peer whose admission is closed attaches no owner, and
\* one with no active (unlent) owner grows none (`BufferPool::session_passive_spec`).
Passive(caller, peer) ==
    /\ Epoch[peer] < Epoch[caller]
    /\ ~admits[peer]
    /\ activeOwners[peer] = 0

\* True active-writer predicate (`BufferPool::peer_active_writer_spec`): every open peer but a
\* passive one may still step, and its steps are placed within the region's units.
TrueActiveWriter(caller, peer) ==
    /\ peer \in open
    /\ peer # caller
    /\ ~Passive(caller, peer)

\* Implementation active-writer predicate (with optional `DeadlockedDrainedLenderCap` and
\* `AdmittingIdlePeerUncapped`).
ImplActiveWriter(caller, peer) ==
    /\ peer \in open
    /\ peer # caller
    /\ \/ ~(/\ Epoch[peer] < Epoch[caller]
             /\ (~admits[peer] \/ On("AdmittingIdlePeerUncapped"))
             /\ activeOwners[peer] = 0)
       \/ (On("DeadlockedDrainedLenderCap") /\ lentOwners[peer] > 0)

\* Minimum mapped ceiling across active writer peers (`BufferPool::active_peer_cap`).
ActivePeerCap(caller) ==
    LET peers == {p \in open : ImplActiveWriter(caller, p)}
        caps  == {MaxUnits} \cup {mapped[p] : p \in peers}
    IN CHOOSE c \in caps : \A x \in caps : c <= x

\* Safe reclaim lower bound (`safe_reclaim_bound`).
SafeReclaimBound(runReach, reach) ==
    IF On("ReclaimBelowReach") THEN 0 ELSE Min2(runReach, reach)

\* Retained `ro` still holds releasable tail segments (`NoReclaimRwBeforeRoReleasable`).
RoHasReleasable == roReach > 0

\* Non-preempting switch reclaim bound admission (`allows_switch_reclaim_bound`).
AllowsSwitchReclaimBound(retained, hasRoReleasable, runReach, target) ==
    retained \/ (~hasRoReleasable /\ (runReach = 0 \/ target > runReach))

Init ==
    /\ open = Sessions
    /\ admits = [s \in Sessions |-> TRUE]
    /\ mapped = [s \in Sessions |-> IF s = Successor THEN MaxUnits ELSE 1]
    /\ activeOwners = [s \in Sessions |-> IF s = Successor THEN 0 ELSE 1]
    /\ lentOwners = [s \in Sessions |-> 0]
    /\ ledgerSize = 1
    /\ capLifted = FALSE
    /\ roReach = MaxUnits
    /\ roRunReach = 1
    /\ rwReach = MaxUnits
    /\ rwRunReach = 1
    /\ badCapResize = FALSE
    /\ badTailBelow = FALSE
    /\ badTailOrder = FALSE
    /\ badRwStarve = FALSE
    /\ roReclaimed = FALSE

\* A session maps additional segments up to `MaxUnits`.
GrowMapped(s, u) ==
    /\ s \in open
    /\ u \in 1..MaxUnits
    /\ u > mapped[s]
    /\ mapped' = [mapped EXCEPT ![s] = u]
    /\ UNCHANGED <<open, admits, activeOwners, lentOwners, ledgerSize, capLifted,
                   roReach, roRunReach, rwReach, rwRunReach,
                   badCapResize, badTailBelow, badTailOrder, badRwStarve, roReclaimed>>

\* A session whose admission is open attaches an owner (`Request::Attach`), which steps.
AttachOwner(s) ==
    /\ s \in open
    /\ admits[s]
    /\ activeOwners[s] + lentOwners[s] < MaxOwners
    /\ activeOwners' = [activeOwners EXCEPT ![s] = @ + 1]
    /\ UNCHANGED <<open, admits, mapped, lentOwners, ledgerSize, capLifted,
                   roReach, roRunReach, rwReach, rwRunReach,
                   badCapResize, badTailBelow, badTailOrder, badRwStarve, roReclaimed>>

\* A session closes its admission (`Request::Admission`), as an engine does when its drain
\* begins; with no active owner left it is passive at once and emits
\* `Output::RegionCapLifted`.
CloseAdmission(s) ==
    /\ s \in open
    /\ admits[s]
    /\ admits' = [admits EXCEPT ![s] = FALSE]
    /\ capLifted' = (capLifted \/ activeOwners[s] = 0)
    /\ UNCHANGED <<open, mapped, activeOwners, lentOwners, ledgerSize,
                   roReach, roRunReach, rwReach, rwRunReach,
                   badCapResize, badTailBelow, badTailOrder, badRwStarve, roReclaimed>>

\* An owner ends (`Request::Detach`): a request finished, or a drain that recomputes its
\* requests ended it; a session whose admission is closed is passive once its last one ends.
DetachOwner(s) ==
    /\ s \in open
    /\ activeOwners[s] > 0
    /\ activeOwners' = [activeOwners EXCEPT ![s] = @ - 1]
    /\ capLifted' = (capLifted \/ (activeOwners[s] = 1 /\ ~admits[s]))
    /\ UNCHANGED <<open, admits, mapped, lentOwners, ledgerSize,
                   roReach, roRunReach, rwReach, rwRunReach,
                   badCapResize, badTailBelow, badTailOrder, badRwStarve, roReclaimed>>

\* A session lends an active owner; when the last active owner of a session whose admission is
\* closed is lent, it is passive and emits `Output::RegionCapLifted`.
LendOwner(s) ==
    /\ s \in open
    /\ activeOwners[s] > 0
    /\ lentOwners[s] < MaxOwners
    /\ activeOwners' = [activeOwners EXCEPT ![s] = @ - 1]
    /\ lentOwners' = [lentOwners EXCEPT ![s] = @ + 1]
    /\ capLifted' = (capLifted \/ (activeOwners[s] = 1 /\ ~admits[s]))
    /\ UNCHANGED <<open, admits, mapped, ledgerSize,
                   roReach, roRunReach, rwReach, rwRunReach,
                   badCapResize, badTailBelow, badTailOrder, badRwStarve, roReclaimed>>

\* A lent owner returns once the successor has grown to full capacity to import it.
ReturnLent(s) ==
    /\ s \in open
    /\ lentOwners[s] > 0
    /\ ledgerSize = MaxUnits
    /\ lentOwners' = [lentOwners EXCEPT ![s] = @ - 1]
    /\ UNCHANGED <<open, admits, mapped, activeOwners, ledgerSize, capLifted,
                   roReach, roRunReach, rwReach, rwRunReach,
                   badCapResize, badTailBelow, badTailOrder, badRwStarve, roReclaimed>>

\* An idle session with no active or lent owners closes, lifting peer caps.
CloseSession(s) ==
    /\ s \in open
    /\ s # Successor
    /\ activeOwners[s] = 0
    /\ lentOwners[s] = 0
    /\ open' = open \ {s}
    /\ capLifted' = TRUE
    /\ UNCHANGED <<admits, mapped, activeOwners, lentOwners, ledgerSize,
                   roReach, roRunReach, rwReach, rwRunReach,
                   badCapResize, badTailBelow, badTailOrder, badRwStarve, roReclaimed>>

\* Once only borrowed pages remain, a short reclaim must answer Held so
\* growth can use another region. Waiting for Freed here depends on
\* ReturnLent, whose guard in turn requires the importer's growth.
AwaitReturn(s) ==
    /\ s = Successor
    /\ roReach <= roRunReach
    /\ ~\E t \in 0..MaxUnits :
           t < rwReach /\ AllowsSwitchReclaimBound(FALSE, RoHasReleasable, rwRunReach, t)
    /\ \E p \in open : p # s /\ activeOwners[p] = 0 /\ lentOwners[p] > 0
    /\ On("WaitingForLendReturn")

\* `BufferPool::resize`: clamps `target` to `ActivePeerCap(s)` (unless hazard).
Resize(s, target) ==
    /\ s \in open
    /\ target \in 1..MaxUnits
    /\ target <= mapped[s]
    /\ target > ledgerSize => ~AwaitReturn(s)
    /\ LET cap == ActivePeerCap(s)
           eff == IF On("UncappedSharedResizePastPeerMapped")
                  THEN target
                  ELSE Min2(target, cap)
           viol == \E p \in open : TrueActiveWriter(s, p) /\ eff > mapped[p]
       IN /\ eff # ledgerSize
          /\ ledgerSize' = eff
          /\ badCapResize' = (badCapResize \/ viol)
    /\ UNCHANGED <<open, admits, mapped, activeOwners, lentOwners, capLifted,
                   roReach, roRunReach, rwReach, rwRunReach,
                   badTailBelow, badTailOrder, badRwStarve, roReclaimed>>

\* Dual-arena `refill_immutable` + `evacuate_tail` compacts live blocks in `ro`
\* downward below a lowered bound while active decode continues in `rw`.
CompactRoTail ==
    /\ roRunReach > 0
    /\ roRunReach' = roRunReach - 1
    /\ UNCHANGED <<open, admits, mapped, activeOwners, lentOwners, ledgerSize, capLifted,
                   roReach, rwReach, rwRunReach,
                   badCapResize, badTailBelow, badTailOrder, badRwStarve, roReclaimed>>

\* `BufferPool` tail reclaim: prioritizes retained `ro` strictly before local
\* `rw`, never shrinks below `SafeReclaimBound(runReach, reach)`, and never
\* starves active decode by bounding `rw` at or below `rwRunReach`.
TailReclaimRo(target) ==
    /\ target \in 0..MaxUnits
    /\ roReach > roRunReach
    /\ LET bound == SafeReclaimBound(roRunReach, roReach)
           newReach == Max2(target, bound)
       IN /\ newReach < roReach
          /\ roReach' = newReach
          /\ badTailBelow' = (badTailBelow \/ newReach < roRunReach)
          /\ roReclaimed' = TRUE
    /\ UNCHANGED <<open, admits, mapped, activeOwners, lentOwners, ledgerSize, capLifted,
                   roRunReach, rwReach, rwRunReach, badCapResize, badTailOrder, badRwStarve>>

TailReclaimRw(target) ==
    /\ target \in 0..MaxUnits
    /\ rwReach > 0
    /\ (~RoHasReleasable \/ On("ReclaimRwBeforeRoUnpinned"))
    /\ ((rwRunReach = 0 \/ target > rwRunReach) \/ On("DeadlockedWriteArenaBound"))
    /\ LET bound == SafeReclaimBound(rwRunReach, rwReach)
           newReach == IF On("DeadlockedWriteArenaBound") THEN target ELSE Max2(target, bound)
       IN /\ newReach < rwReach
          /\ rwReach' = newReach
          /\ badTailBelow' = (badTailBelow \/ newReach < rwRunReach)
          /\ badTailOrder' = (badTailOrder \/ RoHasReleasable)
          /\ badRwStarve' = (badRwStarve \/ (rwRunReach > 0 /\ target <= rwRunReach))
    /\ UNCHANGED <<open, admits, mapped, activeOwners, lentOwners, ledgerSize, capLifted,
                   roReach, roRunReach, rwRunReach, badCapResize, roReclaimed>>

Next ==
    \/ \E s \in Sessions, u \in 1..MaxUnits : GrowMapped(s, u) \/ Resize(s, u)
    \/ \E s \in Sessions :
           \/ AttachOwner(s) \/ CloseAdmission(s) \/ DetachOwner(s)
           \/ LendOwner(s) \/ ReturnLent(s) \/ CloseSession(s)
    \/ CompactRoTail
    \/ \E t \in 0..MaxUnits : TailReclaimRo(t) \/ TailReclaimRw(t)

Spec == Init /\ [][Next]_vars

FairSpec ==
    /\ Spec
    /\ \A s \in Sessions : WF_vars(LendOwner(s)) /\ WF_vars(ReturnLent(s))
    /\ WF_vars(Resize(Successor, MaxUnits))

-----------------------------------------------------------------------------
(* Safety, liveness, and reachability witnesses.                           *)

TypeOK ==
    /\ open \subseteq Sessions
    /\ admits \in [Sessions -> BOOLEAN]
    /\ mapped \in [Sessions -> 0..MaxUnits]
    /\ activeOwners \in [Sessions -> 0..MaxOwners]
    /\ lentOwners \in [Sessions -> 0..MaxOwners]
    /\ ledgerSize \in 0..MaxUnits
    /\ capLifted \in BOOLEAN
    /\ roReach \in 0..MaxUnits
    /\ roRunReach \in 0..MaxUnits
    /\ rwReach \in 0..MaxUnits
    /\ rwRunReach \in 0..MaxUnits
    /\ badCapResize \in BOOLEAN
    /\ badTailBelow \in BOOLEAN
    /\ badTailOrder \in BOOLEAN
    /\ badRwStarve \in BOOLEAN
    /\ roReclaimed \in BOOLEAN

ActiveWriterCapExact == ~badCapResize

TailReclaimSafe ==
    /\ ~badTailBelow
    /\ ~badTailOrder
    /\ ~badRwStarve
    /\ roRunReach <= roReach
    /\ rwRunReach <= rwReach

Safety == ActiveWriterCapExact /\ TailReclaimSafe

\* Symmetry-free liveness: once every other open session is an older one that is passive (its
\* admission closed and no active owner left, whether it lent its owners or they ended), the
\* successor unblocks and grows `ledgerSize` to `MaxUnits`, even while drained lenders still
\* hold lent owners awaiting import and before any of them closes.
DrainedLenderUnblocksSuccessor ==
    ((\A p \in open : p = Successor \/ Passive(Successor, p))
      /\ Successor \in open /\ mapped[Successor] = MaxUnits)
    ~> (ledgerSize = MaxUnits)

\* Reachability witnesses (each violated under design).
NoCapLift == ~capLifted
NoRoReclaim == ~roReclaimed
NoFullGrow == ledgerSize < MaxUnits
=============================================================================
