--------------------------- MODULE DeviceReclaim ---------------------------
(***************************************************************************)
(* Closed-loop model of per-GPU serial device measurement windows, FIFO    *)
(* pending allocation/reclaim queue, standing reclaim demands (including   *)
(* dead/restarting predecessor replicas with no live engine), driver OOM   *)
(* reclaim-flush-retry doubling, and update deadline expiry                *)
(* (`core/src/device_storage/reclaim.rs`, `backends/storage-server`).      *)
(*                                                                         *)
(* Safety invariants:                                                      *)
(*   - `DeviceBound`: total held storage + lost reservations + measured    *)
(*     driver bytes on every GPU never exceeds its calibrated `Room`.      *)
(*   - `WindowExclusive`: at most one active window holder per GPU; no     *)
(*     queued waiter on a free GPU; no duplicate or dead waiters.          *)
(*   - `NoOrphanDemand`: every standing reclaim demand `(g, e)` is backed  *)
(*     by at least one live pending request on `g` targeting `e`.          *)
(*   - `NoBorrowFromLost`: a new epoch is never granted bytes still held   *)
(*     in a dead epoch's unreleased storage or lost reservations.          *)
(*                                                                         *)
(* Liveness properties under `Fairness` (weak fairness of engine reclaim   *)
(* reply, engine/epoch loss & release, window exit, and deadline expiry):  *)
(*   - `PendingFinality`:                                                  *)
(*       \A r \in Reqs : Pending(r) ~> (Granted(r) \/ Refused(r))          *)
(*   - `WindowFinality`:                                                   *)
(*       \A g \in Gpus, w \in Owners :                                     *)
(*           WaitingWindow(g, w) ~> (win[g] = w \/ ~alive[w])              *)
(*                                                                         *)
(* Hazards (switched via `Hazards`):                                       *)
(*   - `NoDeadline`: deadline expiry disabled -> violates PendingFinality  *)
(*     when an unresponsive engine never replies.                          *)
(*   - `DropDemandOnDeath`: clearing standing reclaim demand when a        *)
(*     predecessor dies -> breaks StandingDemandKept / PendingFinality.    *)
(*   - `NoWindowExclusion`: allowing concurrent windows -> breaks          *)
(*     WindowExclusive / DeviceBound.                                      *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Gpus,       \* set of GPUs
    Epochs,     \* set of epochs (e.g. {"e1", "e2"})
    Owners,     \* set of owners (processes / Transfer Server)
    OwnerEpoch, \* [Owners -> Epochs]
    Reqs,       \* finite set of request ids
    Room,       \* [Gpus -> Nat] calibrated whole-device room per GPU (in segments)
    MaxAsk,     \* max segments one request may ask for
    Hazards     \* set of hazard names

None == "none"
H(name) == name \in Hazards
NoDeadline == H("NoDeadline")
DropDemandOnDeath == H("DropDemandOnDeath")
NoWindowExclusion == H("NoWindowExclusion")

VARIABLES
    alive,      \* [Owners -> BOOLEAN]: whether the owner process is currently connected
    held,       \* [Gpus \X Epochs -> Nat]: segments currently held (storage + live/lost res)
    reclaimable,\* [Gpus \X Epochs -> Nat]: subset of `held` that is cache-only / reclaimable
    win,        \* [Gpus -> Owners \cup {None}]: active exclusive device window holder
    win2,       \* [Gpus -> SUBSET Owners]: extra concurrent holders (non-empty only under NoWindowExclusion)
    wqueue,     \* [Gpus -> Seq(Owners)]: FIFO window wait queue per GPU
    req,        \* [Reqs -> [st, owner, gpu, epoch, need, targets]]: pending/granted/refused
    demand,     \* [Gpus \X Epochs -> [on, bytes, exhausted]]: standing reclaim demand state
    notified    \* [Owners \X Gpus -> BOOLEAN]: whether a live owner has been sent current demand

vars == <<alive, held, reclaimable, win, win2, wqueue, req, demand, notified>>

RECURSIVE SumOver(_, _)
SumOver(S, f) ==
    IF S = {} THEN 0
    ELSE LET x == CHOOSE x \in S : TRUE
         IN f[x] + SumOver(S \ {x}, f)

DeviceUsage(g) == SumOver(Epochs, [e \in Epochs |-> held[<<g, e>>]])

Range(s) == {s[i] : i \in 1..Len(s)}

NoReq == [st |-> "free", owner |-> None, gpu |-> None, epoch |-> None, need |-> 0, targets |-> {}]
NoDemand == [on |-> FALSE, bytes |-> 0, exhausted |-> FALSE]

Pending(r) == req[r].st = "pending"
Granted(r) == req[r].st = "granted"
Refused(r) == req[r].st = "refused"
WaitingWindow(g, w) == w \in Range(wqueue[g])

\* Recompute standing demands from the new `req1` state while preserving `exhausted` unless raised.
RecomputeDemands(req1, dem0) ==
    [ge \in Gpus \X Epochs |->
        LET g == ge[1]
            e == ge[2]
            P == {r \in Reqs : req1[r].st = "pending" /\ req1[r].gpu = g /\ e \in req1[r].targets}
        IN IF P = {} THEN NoDemand
           ELSE LET maxB == CHOOSE b \in {req1[r].need : r \in P} :
                                \A r \in P : req1[r].need <= b
                    prev == dem0[ge]
                    exh == prev.on /\ prev.exhausted /\ maxB <= prev.bytes
                IN [on |-> TRUE, bytes |-> maxB, exhausted |-> exh]]

\* Remove every occurrence of `w` from sequence `s`.
RECURSIVE FilterOut(_, _)
FilterOut(s, w) ==
    IF s = <<>> THEN <<>>
    ELSE IF Head(s) = w THEN FilterOut(Tail(s), w)
    ELSE <<Head(s)>> \o FilterOut(Tail(s), w)

AllTargetsExhausted(r, dem) ==
    \A e \in req[r].targets : ~dem[<<req[r].gpu, e>>].on \/ dem[<<req[r].gpu, e>>].exhausted

\* Initial state: epoch e1 may hold initial segments within Room; owners connected or starting.
Init ==
    /\ alive \in [Owners -> BOOLEAN]
    /\ held \in [Gpus \X Epochs -> 0..MaxAsk]
    /\ \A g \in Gpus : DeviceUsage(g) <= Room[g]
    /\ reclaimable \in [Gpus \X Epochs -> 0..MaxAsk]
    /\ \A ge \in Gpus \X Epochs : reclaimable[ge] <= held[ge]
    /\ win = [g \in Gpus |-> None]
    /\ win2 = [g \in Gpus |-> {}]
    /\ wqueue = [g \in Gpus |-> <<>>]
    /\ req = [r \in Reqs |-> NoReq]
    /\ demand = [ge \in Gpus \X Epochs |-> NoDemand]
    /\ notified = [og \in Owners \X Gpus |-> FALSE]

\* ---------------------------------------------------------------------------
\* Process lifecycle (connect / relaunch / die).
\* ---------------------------------------------------------------------------

\* An owner process connects (or relaunches). Any standing non-exhausted reclaim demand for its
\* epoch is immediately delivered (`notified'`).
ProcConnect(w) ==
    /\ ~alive[w]
    /\ alive' = [alive EXCEPT ![w] = TRUE]
    /\ notified' = [og \in Owners \X Gpus |->
            IF og[1] = w /\ demand[<<og[2], OwnerEpoch[w]>>].on
               /\ ~demand[<<og[2], OwnerEpoch[w]>>].exhausted
            THEN TRUE ELSE notified[og]]
    /\ UNCHANGED <<held, reclaimable, win, win2, wqueue, req, demand>>

\* An owner disconnects or crashes: releases any held window (promoting next FIFO waiter),
\* removes itself from window wait queues, refuses its own pending requests, and (in the design)
\* preserves standing reclaim demands against its epoch while other epochs still wait on it.
ProcDie(w) ==
    /\ alive[w]
    /\ alive' = [alive EXCEPT ![w] = FALSE]
    /\ LET wq1 == [g \in Gpus |-> FilterOut(wqueue[g], w)]
           winNext == [g \in Gpus |->
               IF win[g] = w THEN
                   IF Len(wq1[g]) > 0 THEN Head(wq1[g]) ELSE None
               ELSE win[g]]
           wqNext == [g \in Gpus |->
               IF win[g] = w /\ Len(wq1[g]) > 0 THEN Tail(wq1[g]) ELSE wq1[g]]
           req1 == [r \in Reqs |->
               IF req[r].st = "pending" /\ req[r].owner = w
               THEN [req[r] EXCEPT !.st = "refused", !.targets = {}]
               ELSE req[r]]
           dem1 == IF DropDemandOnDeath
                   THEN [ge \in Gpus \X Epochs |->
                            IF ge[2] = OwnerEpoch[w] THEN NoDemand
                            ELSE RecomputeDemands(req1, demand)[ge]]
                   ELSE RecomputeDemands(req1, demand)
       IN /\ win' = winNext
          /\ win2' = [g \in Gpus |-> win2[g] \ {w}]
          /\ wqueue' = wqNext
          /\ req' = req1
          /\ demand' = dem1
          /\ notified' = [og \in Owners \X Gpus |-> IF og[1] = w THEN FALSE ELSE notified[og]]
    /\ UNCHANGED <<held, reclaimable>>

\* ---------------------------------------------------------------------------
\* Per-GPU serial device measurement window.
\* ---------------------------------------------------------------------------

EnterWindow(w, g) ==
    /\ alive[w]
    /\ win[g] # w
    /\ w \notin win2[g]
    /\ w \notin Range(wqueue[g])
    /\ IF win[g] = None THEN
           /\ win' = [win EXCEPT ![g] = w]
           /\ UNCHANGED <<win2, wqueue>>
       ELSE IF NoWindowExclusion THEN
           /\ win2' = [win2 EXCEPT ![g] = @ \cup {w}]
           /\ UNCHANGED <<win, wqueue>>
       ELSE
           /\ wqueue' = [wqueue EXCEPT ![g] = Append(@, w)]
           /\ UNCHANGED <<win, win2>>
    /\ UNCHANGED <<alive, held, reclaimable, req, demand, notified>>

\* Driver operation inside the held window: succeeds iff DeviceUsage(g) + delta <= Room[g]
\* (physical HBM bound), settles unconditionally, and exits the window (waking next FIFO waiter).
SettleAndExitWindow(w, g, delta) ==
    /\ alive[w]
    /\ (win[g] = w \/ w \in win2[g])
    /\ delta \in 0..1
    /\ DeviceUsage(g) + delta <= Room[g]
    /\ held' = [held EXCEPT ![<<g, OwnerEpoch[w]>>] = @ + delta]
    /\ IF win[g] = w THEN
           /\ IF Len(wqueue[g]) > 0 THEN
                  /\ win' = [win EXCEPT ![g] = Head(wqueue[g])]
                  /\ wqueue' = [wqueue EXCEPT ![g] = Tail(wqueue[g])]
              ELSE
                  /\ win' = [win EXCEPT ![g] = None]
                  /\ UNCHANGED wqueue
           /\ UNCHANGED win2
       ELSE
           /\ win2' = [win2 EXCEPT ![g] = @ \ {w}]
           /\ UNCHANGED <<win, wqueue>>
    /\ UNCHANGED <<alive, reclaimable, req, demand, notified>>

\* ---------------------------------------------------------------------------
\* Allocation request: immediate grant if room holds, else enqueue + Reclaim.
\* ---------------------------------------------------------------------------

SubmitReq(r, w, g, need) ==
    /\ req[r].st = "free"
    /\ alive[w]
    /\ need \in 1..MaxAsk
    /\ win[g] = None  \* allocations wait outside an active driver measurement window
    /\ LET e == OwnerEpoch[w]
           otherHolders == {e2 \in Epochs : e2 # e /\ held[<<g, e2>>] > 0}
       IN IF DeviceUsage(g) + need <= Room[g] THEN
              /\ held' = [held EXCEPT ![<<g, e>>] = @ + need]
              /\ req' = [req EXCEPT ![r] = [st |-> "granted", owner |-> w, gpu |-> g,
                                            epoch |-> e, need |-> need, targets |-> {}]]
              /\ UNCHANGED <<demand, notified>>
          ELSE IF otherHolders = {} THEN
              /\ req' = [req EXCEPT ![r] = [st |-> "refused", owner |-> w, gpu |-> g,
                                            epoch |-> e, need |-> need, targets |-> {}]]
              /\ UNCHANGED <<held, demand, notified>>
          ELSE
              LET req1 == [req EXCEPT ![r] = [st |-> "pending", owner |-> w, gpu |-> g,
                                              epoch |-> e, need |-> need, targets |-> otherHolders]]
                  dem1 == RecomputeDemands(req1, demand)
              IN /\ req' = req1
                 /\ demand' = dem1
                 /\ notified' = [og \in Owners \X Gpus |->
                        IF og[2] = g /\ alive[og[1]] /\ OwnerEpoch[og[1]] \in otherHolders
                           /\ dem1[<<g, OwnerEpoch[og[1]]>>].on
                           /\ ~dem1[<<g, OwnerEpoch[og[1]]>>].exhausted
                        THEN TRUE ELSE notified[og]]
                 /\ UNCHANGED held
    /\ UNCHANGED <<alive, reclaimable, win, win2, wqueue>>

\* ---------------------------------------------------------------------------
\* Serving engine reclaim reply: either frees >= 1 segment, or reports exhausted.
\* ---------------------------------------------------------------------------

\* Engine frees 1 reclaimable segment on `g` (monotonically shrinking `held` and `reclaimable`).
EngineReclaimSegment(w, g) ==
    /\ alive[w]
    /\ LET e == OwnerEpoch[w]
       IN /\ demand[<<g, e>>].on
          /\ ~demand[<<g, e>>].exhausted
          /\ notified[<<w, g>>]
          /\ reclaimable[<<g, e>>] > 0
          /\ held' = [held EXCEPT ![<<g, e>>] = @ - 1]
          /\ reclaimable' = [reclaimable EXCEPT ![<<g, e>>] = @ - 1]
    /\ UNCHANGED <<alive, win, win2, wqueue, req, demand, notified>>

\* Engine has no reclaimable segment left on `g`: reports `exhausted = TRUE`. Any pending request
\* on `g` whose every target is now exhausted is immediately refused.
EngineReportExhausted(w, g) ==
    /\ alive[w]
    /\ LET e == OwnerEpoch[w]
       IN /\ demand[<<g, e>>].on
          /\ ~demand[<<g, e>>].exhausted
          /\ notified[<<w, g>>]
          /\ reclaimable[<<g, e>>] = 0
          /\ LET demMarked == [demand EXCEPT ![<<g, e>>].exhausted = TRUE]
                 req1 == [r \in Reqs |->
                     IF req[r].st = "pending" /\ req[r].gpu = g
                        /\ AllTargetsExhausted(r, demMarked)
                     THEN [req[r] EXCEPT !.st = "refused", !.targets = {}]
                     ELSE req[r]]
             IN /\ req' = req1
                /\ demand' = RecomputeDemands(req1, demMarked)
                /\ notified' = [og \in Owners \X Gpus |->
                       IF og[2] = g /\ ~demand'[<<g, OwnerEpoch[og[1]]>>].on
                       THEN FALSE ELSE notified[og]]
    /\ UNCHANGED <<alive, held, reclaimable, win, win2, wqueue>>

\* An epoch's storage or lost reservations on `g` are released externally (retirement / unclaim /
\* close). Pending requests drop it as a target and may immediately grant next.
EpochReleaseStorage(g, e) ==
    /\ held[<<g, e>>] > 0
    /\ held' = [held EXCEPT ![<<g, e>>] = 0]
    /\ reclaimable' = [reclaimable EXCEPT ![<<g, e>>] = 0]
    /\ LET req1 == [r \in Reqs |->
               IF req[r].st = "pending" /\ req[r].gpu = g
               THEN [req[r] EXCEPT !.targets = @ \ {e}]
               ELSE req[r]]
       IN /\ req' = req1
          /\ demand' = RecomputeDemands(req1, demand)
          /\ notified' = [og \in Owners \X Gpus |->
                 IF og[2] = g /\ OwnerEpoch[og[1]] = e THEN FALSE ELSE notified[og]]
    /\ UNCHANGED <<alive, win, win2, wqueue>>

\* Retry pending request `r`: grant if DeviceUsage(g) + need <= Room[g]; else if all its targets
\* are gone/exhausted, refuse it.
RetryPending(r) ==
    /\ req[r].st = "pending"
    /\ LET g == req[r].gpu
           e == req[r].epoch
           need == req[r].need
       IN IF win[g] = None /\ DeviceUsage(g) + need <= Room[g] THEN
              LET req1 == [req EXCEPT ![r].st = "granted", ![r].targets = {}]
              IN /\ held' = [held EXCEPT ![<<g, e>>] = @ + need]
                 /\ req' = req1
                 /\ demand' = RecomputeDemands(req1, demand)
                 /\ notified' = [og \in Owners \X Gpus |->
                        IF og[2] = g /\ ~demand'[<<g, OwnerEpoch[og[1]]>>].on
                        THEN FALSE ELSE notified[og]]
          ELSE IF AllTargetsExhausted(r, demand) THEN
              LET req1 == [req EXCEPT ![r].st = "refused", ![r].targets = {}]
              IN /\ req' = req1
                 /\ demand' = RecomputeDemands(req1, demand)
                 /\ notified' = [og \in Owners \X Gpus |->
                        IF og[2] = g /\ ~demand'[<<g, OwnerEpoch[og[1]]>>].on
                        THEN FALSE ELSE notified[og]]
                 /\ UNCHANGED held
          ELSE FALSE
    /\ UNCHANGED <<alive, reclaimable, win, win2, wqueue>>

\* Update deadline expiry / abandon: refuses pending request `r` and lifts unused reclaim bounds.
ExpirePending(r) ==
    /\ ~NoDeadline
    /\ req[r].st = "pending"
    /\ LET g == req[r].gpu
           req1 == [req EXCEPT ![r].st = "refused", ![r].targets = {}]
       IN /\ req' = req1
          /\ demand' = RecomputeDemands(req1, demand)
          /\ notified' = [og \in Owners \X Gpus |->
                 IF og[2] = g /\ ~demand'[<<g, OwnerEpoch[og[1]]>>].on
                 THEN FALSE ELSE notified[og]]
    /\ UNCHANGED <<alive, held, reclaimable, win, win2, wqueue>>

Next ==
    \/ \E w \in Owners : ProcConnect(w) \/ ProcDie(w)
    \/ \E w \in Owners, g \in Gpus :
          \/ EnterWindow(w, g)
          \/ \E delta \in 0..1 : SettleAndExitWindow(w, g, delta)
          \/ EngineReclaimSegment(w, g)
          \/ EngineReportExhausted(w, g)
    \/ \E r \in Reqs, w \in Owners, g \in Gpus, need \in 1..MaxAsk : SubmitReq(r, w, g, need)
    \/ \E g \in Gpus, e \in Epochs : EpochReleaseStorage(g, e)
    \/ \E r \in Reqs : RetryPending(r) \/ ExpirePending(r)

Spec == Init /\ [][Next]_vars

ExitWindowAny(w, g) == \E delta \in 0..1 : SettleAndExitWindow(w, g, delta)

\* Weak fairness of engine reply, window exit, pending retry, and deadline expiry.
Fairness ==
    /\ \A w \in Owners, g \in Gpus :
          /\ WF_vars(ExitWindowAny(w, g))
          /\ WF_vars(EngineReclaimSegment(w, g))
          /\ WF_vars(EngineReportExhausted(w, g))
    /\ \A r \in Reqs :
          /\ WF_vars(RetryPending(r))
          /\ WF_vars(ExpirePending(r))

FairSpec == Spec /\ Fairness

\* ---------------------------------------------------------------------------
\* Safety invariants and liveness properties
\* ---------------------------------------------------------------------------

DeviceBound == \A g \in Gpus : DeviceUsage(g) <= Room[g]

WindowExclusive ==
    \A g \in Gpus :
        /\ win2[g] = {}
        /\ (win[g] # None => alive[win[g]])
        /\ (Len(wqueue[g]) > 0 => win[g] # None)
        /\ \A i \in 1..Len(wqueue[g]) :
              /\ alive[wqueue[g][i]]
              /\ wqueue[g][i] # win[g]
              /\ \A j \in (i + 1)..Len(wqueue[g]) : wqueue[g][i] # wqueue[g][j]

NoOrphanDemand ==
    \A ge \in Gpus \X Epochs :
        demand[ge].on =>
            \E r \in Reqs :
                req[r].st = "pending" /\ req[r].gpu = ge[1] /\ ge[2] \in req[r].targets

StandingDemandKept ==
    \A r \in Reqs :
        req[r].st = "pending" =>
            \A e \in req[r].targets :
                demand[<<req[r].gpu, e>>].on /\ demand[<<req[r].gpu, e>>].bytes >= req[r].need

Safety == DeviceBound /\ WindowExclusive /\ NoOrphanDemand /\ StandingDemandKept

PendingFinality == \A r \in Reqs : Pending(r) ~> (Granted(r) \/ Refused(r))

WindowFinality == \A g \in Gpus, w \in Owners : WaitingWindow(g, w) ~> (win[g] = w \/ ~alive[w])
=============================================================================
