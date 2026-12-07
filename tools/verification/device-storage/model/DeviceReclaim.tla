--------------------------- MODULE DeviceReclaim ---------------------------
(***************************************************************************)
(* Closed-loop model of per-GPU serial device measurement windows, unified *)
(* FIFO pending admission/reclaim queue (including zero-shortfall window   *)
(* waiters and in-place head promotion), standing reclaim demands shared   *)
(* across pending requests and physical driver overruns (surviving dead or *)
(* restarting predecessor replicas with no live engine), and update        *)
(* deadline expiry (`core/src/device_storage/reclaim.rs`,                  *)
(* `backends/storage-server`).                                             *)
(*                                                                         *)
(* Safety invariants (`Safety`):                                           *)
(*   - `DeviceBound`: total booked storage + reservations on every GPU     *)
(*     never exceeds its calibrated `Room`.                                *)
(*   - `WindowExclusive`: at most one active window holder per GPU; no     *)
(*     queued waiter on a free GPU; no duplicate or dead waiters.          *)
(*   - `QueueWellFormed`: `pqueue[g]` contains exactly the pending         *)
(*     requests on `g`, with no duplicates, live owners, and               *)
(*     `targets # {} => need > 0`.                                         *)
(*   - `NoOrphanDemand`: every standing reclaim demand `(g, e)` is backed  *)
(*     by at least one live pending request or active overrun on `g`       *)
(*     targeting `e`.                                                      *)
(*   - `StandingDemandKept`: every pending request's targets are covered   *)
(*     by a standing demand with `bytes >= need`.                          *)
(*   - `OverrunDemandKept`: every active overrun's targets are covered by  *)
(*     a standing demand with `bytes >= overrun.bytes`.                    *)
(*   - `NoWaitBehindDemandTargetingSelf`: no pending waiter on `g` belongs *)
(*     to an epoch targeted by an active standing demand on `g`.           *)
(*   - `NoExhaustedPending`: no positive-shortfall pending request with    *)
(*     non-empty targets stays queued once all its targets are exhausted.  *)
(*   - `NoZeroShortfallExhaustedRefusal`: reporting exhaustion never       *)
(*     refuses a zero-shortfall FIFO waiter (`need = 0, targets = {}`).    *)
(*   - `NoWindowBlockDrop`: a zero-shortfall request arriving behind a     *)
(*     transient window queues FIFO instead of being spuriously refused.   *)
(*                                                                         *)
(* Liveness properties under `FairSpec`:                                   *)
(*   - `PendingFinality`:                                                  *)
(*       \A r \in Reqs : Pending(r) ~> (Granted(r) \/ Refused(r))          *)
(*   - `WindowFinality`:                                                   *)
(*       \A g \in Gpus, w \in Owners :                                     *)
(*           WaitingWindow(g, w) ~> (win[g] = w \/ ~alive[w])              *)
(*                                                                         *)
(* Hazards (switched via `Hazards`):                                       *)
(*   - `NoDeadline`: deadline expiry disabled -> violates PendingFinality. *)
(*   - `DropDemandOnDeath`: clearing standing reclaim demand when a        *)
(*     predecessor dies -> breaks StandingDemandKept / OverrunDemandKept.  *)
(*   - `NoWindowExclusion`: allowing concurrent windows -> breaks          *)
(*     WindowExclusive.                                                    *)
(*   - `NoExhaustedCheckOnPromote`: skipping exhausted-target check on     *)
(*     in-place head promotion -> breaks NoExhaustedPending.               *)
(*   - `RefuseZeroShortfallOnExhausted`: omitting `need > 0` guard when    *)
(*     refusing exhausted pending entries -> breaks                        *)
(*     NoZeroShortfallExhaustedRefusal.                                    *)
(*   - `DropOverrunDemandOnDeath`: clearing overrun-backed standing demand *)
(*     when a predecessor dies -> breaks OverrunDemandKept.                *)
(*   - `WindowBlockDropsRequest`: dropping a zero-shortfall request behind *)
(*     an active window instead of queuing FIFO -> breaks                  *)
(*     NoWindowBlockDrop.                                                  *)
(*   - `AllowNewerEpochTarget`: allowing an older epoch to target a newer  *)
(*     epoch of the same deployment -> breaks EpochMonotoneTargets.        *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Gpus,       \* set of GPUs
    Epochs,     \* set of epochs (e.g. {"e1", "e2"})
    EpochRank,  \* [Epochs -> Nat]: strictly increasing epoch number within deployment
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
NoExhaustedCheckOnPromote == H("NoExhaustedCheckOnPromote")
RefuseZeroShortfallOnExhausted == H("RefuseZeroShortfallOnExhausted")
DropOverrunDemandOnDeath == H("DropOverrunDemandOnDeath")
WindowBlockDropsRequest == H("WindowBlockDropsRequest")
AllowNewerEpochTarget == H("AllowNewerEpochTarget")

VARIABLES
    alive,      \* [Owners -> BOOLEAN]: whether the owner process is currently connected
    held,       \* [Gpus \X Epochs -> Nat]: segments currently booked (within Room)
    reclaimable,\* [Gpus \X Epochs -> Nat]: subset of `held` that is cache-only / reclaimable
    win,        \* [Gpus -> Owners \cup {None}]: active exclusive device window holder
    win2,       \* [Gpus -> SUBSET Owners]: extra concurrent holders (only under NoWindowExclusion)
    wqueue,     \* [Gpus -> Seq(Owners)]: FIFO window wait queue per GPU
    pqueue,     \* [Gpus -> Seq(Reqs)]: unified FIFO pending queue (zero- and positive-shortfall)
    req,        \* [Reqs -> [st, owner, gpu, epoch, ask, need, targets]]
    overrun,    \* [Owners \X Gpus -> [bytes, targets]]: unabsorbed driver-measured overruns
    demand,     \* [Gpus \X Epochs -> [on, bytes, exhausted]]: unified standing reclaim demands
    notified    \* [Owners \X Gpus -> BOOLEAN]: whether a live owner has been sent current demand

vars == <<alive, held, reclaimable, win, win2, wqueue, pqueue, req, overrun, demand, notified>>

RECURSIVE SumOver(_, _)
SumOver(S, f) ==
    IF S = {} THEN 0
    ELSE LET x == CHOOSE x \in S : TRUE
         IN f[x] + SumOver(S \ {x}, f)

DeviceUsage(g) == SumOver(Epochs, [e \in Epochs |-> held[<<g, e>>]])

OverrunOn(g) == SumOver(Owners, [w \in Owners |-> overrun[<<w, g>>].bytes])

Range(s) == {s[i] : i \in 1..Len(s)}

NoReq == [
    st |-> "free",
    owner |-> None,
    gpu |-> None,
    epoch |-> None,
    ask |-> 0,
    need |-> 0,
    targets |-> {}
]
NoOverrun == [bytes |-> 0, targets |-> {}]
NoDemand == [on |-> FALSE, bytes |-> 0, exhausted |-> FALSE]

Pending(r) == req[r].st = "pending"
Granted(r) == req[r].st = "granted"
Refused(r) == req[r].st = "refused"
WaitingWindow(g, w) == w \in Range(wqueue[g])

\* Recompute unified standing demands from pending requests AND active overruns, preserving
\* `exhausted` unless the peak demand increases.
RecomputeDemands(req1, ov1, dem0) ==
    [ge \in Gpus \X Epochs |->
        LET g == ge[1]
            e == ge[2]
            P == {r \in Reqs : req1[r].st = "pending" /\ req1[r].gpu = g /\ e \in req1[r].targets}
            O == {w \in Owners : ov1[<<w, g>>].bytes > 0 /\ e \in ov1[<<w, g>>].targets}
            vals == {req1[r].need : r \in P} \cup {ov1[<<w, g>>].bytes : w \in O}
        IN IF vals = {} THEN NoDemand
           ELSE LET maxB == CHOOSE b \in vals : \A v \in vals : v <= b
                    prev == dem0[ge]
                    exh == prev.on /\ prev.exhausted /\ maxB <= prev.bytes
                IN [on |-> TRUE, bytes |-> maxB, exhausted |-> exh]]

\* Remove every occurrence of `x` from sequence `s`.
RECURSIVE FilterOut(_, _)
FilterOut(s, x) ==
    IF s = <<>> THEN <<>>
    ELSE IF Head(s) = x THEN FilterOut(Tail(s), x)
    ELSE <<Head(s)>> \o FilterOut(Tail(s), x)

\* Keep only elements of sequence `s` that belong to set `Keep`.
RECURSIVE FilterIn(_, _)
FilterIn(s, Keep) ==
    IF s = <<>> THEN <<>>
    ELSE IF Head(s) \in Keep THEN <<Head(s)>> \o FilterIn(Tail(s), Keep)
    ELSE FilterIn(Tail(s), Keep)

\* True iff `r` has targets and every target is absent or exhausted in `dem`.
AllTargetsExhausted(r, req1, dem) ==
    /\ req1[r].targets # {}
    /\ \A e \in req1[r].targets : ~dem[<<req1[r].gpu, e>>].on \/ dem[<<req1[r].gpu, e>>].exhausted

\* Vacuous check used only under `RefuseZeroShortfallOnExhausted` (omits `need > 0` / non-empty).
AllTargetsExhaustedVacuous(r, req1, dem) ==
    \A e \in req1[r].targets : ~dem[<<req1[r].gpu, e>>].on \/ dem[<<req1[r].gpu, e>>].exhausted

\* Refuse any pending waiter whose `(gpu, epoch)` is targeted by `dem` (enforces
\* `NoWaitBehindDemandTargetingSelf`) and remove it from `pq`.
EvictTargetedReqs(req0, dem) ==
    [r \in Reqs |->
        IF req0[r].st = "pending" /\ dem[<<req0[r].gpu, req0[r].epoch>>].on
        THEN [req0[r] EXCEPT !.st = "refused", !.need = 0, !.targets = {}]
        ELSE req0[r]]

SyncPendingQueues(pq0, req1) ==
    [g \in Gpus |-> FilterIn(pq0[g], {r \in Reqs : req1[r].st = "pending" /\ req1[r].gpu = g})]

NotifyTargets(not0, dem1, g, targets) ==
    [og \in Owners \X Gpus |->
        IF og[2] = g /\ alive[og[1]] /\ OwnerEpoch[og[1]] \in targets
           /\ dem1[<<g, OwnerEpoch[og[1]]>>].on
           /\ ~dem1[<<g, OwnerEpoch[og[1]]>>].exhausted
        THEN TRUE
        ELSE IF ~dem1[<<og[2], OwnerEpoch[og[1]]>>].on
        THEN FALSE
        ELSE not0[og]]

ClearLiftedNotified(not0, dem1) ==
    [og \in Owners \X Gpus |->
        IF ~dem1[<<og[2], OwnerEpoch[og[1]]>>].on THEN FALSE ELSE not0[og]]

Init ==
    /\ alive \in [Owners -> BOOLEAN]
    /\ held \in [Gpus \X Epochs -> 0..MaxAsk]
    /\ \A g \in Gpus : DeviceUsage(g) <= Room[g]
    /\ reclaimable \in [Gpus \X Epochs -> 0..MaxAsk]
    /\ \A ge \in Gpus \X Epochs : reclaimable[ge] <= held[ge]
    /\ win = [g \in Gpus |-> None]
    /\ win2 = [g \in Gpus |-> {}]
    /\ wqueue = [g \in Gpus |-> <<>>]
    /\ pqueue = [g \in Gpus |-> <<>>]
    /\ req = [r \in Reqs |-> NoReq]
    /\ overrun = [wg \in Owners \X Gpus |-> NoOverrun]
    /\ demand = [ge \in Gpus \X Epochs |-> NoDemand]
    /\ notified = [og \in Owners \X Gpus |-> FALSE]

\* ---------------------------------------------------------------------------
\* Process lifecycle (connect / relaunch / die).
\* ---------------------------------------------------------------------------

\* An owner process connects (or relaunches). Any standing non-exhausted reclaim demand for its
\* epoch (whether backed by pending requests OR overruns) is immediately delivered.
ProcConnect(w) ==
    /\ ~alive[w]
    /\ alive' = [alive EXCEPT ![w] = TRUE]
    /\ notified' = [og \in Owners \X Gpus |->
            IF og[1] = w /\ demand[<<og[2], OwnerEpoch[w]>>].on
               /\ ~demand[<<og[2], OwnerEpoch[w]>>].exhausted
            THEN TRUE ELSE notified[og]]
    /\ UNCHANGED <<held, reclaimable, win, win2, wqueue, pqueue, req, overrun, demand>>

\* An owner disconnects or crashes: releases any held window (promoting next FIFO waiter),
\* removes itself from window wait queues, refuses its own pending requests, clears its OWN
\* overruns, and preserves standing reclaim demands (pending and overrun) owned by other live
\* processes targeting its epoch.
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
               THEN [req[r] EXCEPT !.st = "refused", !.need = 0, !.targets = {}]
               ELSE req[r]]
           pq1 == SyncPendingQueues(pqueue, req1)
           ov1 == [wg \in Owners \X Gpus |->
               IF wg[1] = w THEN NoOverrun ELSE overrun[wg]]
           baseDem == RecomputeDemands(req1, ov1, demand)
           dem1 == IF DropDemandOnDeath THEN
                       [ge \in Gpus \X Epochs |->
                           IF ge[2] = OwnerEpoch[w] THEN NoDemand ELSE baseDem[ge]]
                   ELSE IF DropOverrunDemandOnDeath THEN
                       [ge \in Gpus \X Epochs |->
                           IF ge[2] = OwnerEpoch[w]
                              /\ ~\E r \in Reqs :
                                     req1[r].st = "pending"
                                     /\ req1[r].gpu = ge[1]
                                     /\ ge[2] \in req1[r].targets
                           THEN NoDemand
                           ELSE baseDem[ge]]
                   ELSE baseDem
       IN /\ win' = winNext
          /\ win2' = [g \in Gpus |-> win2[g] \ {w}]
          /\ wqueue' = wqNext
          /\ pqueue' = pq1
          /\ req' = req1
          /\ overrun' = ov1
          /\ demand' = dem1
          /\ notified' = [og \in Owners \X Gpus |->
                 IF og[1] = w \/ ~dem1[<<og[2], OwnerEpoch[og[1]]>>].on
                 THEN FALSE ELSE notified[og]]
    /\ UNCHANGED <<held, reclaimable>>

\* ---------------------------------------------------------------------------
\* Per-GPU serial device measurement window and overrun settlement/absorption.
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
    /\ UNCHANGED <<alive, held, reclaimable, pqueue, req, overrun, demand, notified>>

\* Holders on `g` eligible as reclaim targets for epoch `e` of the same deployment:
\* strictly older epochs (`EpochRank[e2] < EpochRank[e]`), unless `AllowNewerEpochTarget` is injected.
OlderHolders(g, e) ==
    IF AllowNewerEpochTarget
    THEN {e2 \in Epochs : e2 # e /\ held[<<g, e2>>] > 0}
    ELSE {e2 \in Epochs : EpochRank[e2] < EpochRank[e] /\ held[<<g, e2>>] > 0}

\* Driver operation inside the held window settles and exits the window:
\* - If `DeviceUsage(g) + delta <= Room[g]`, books `delta` directly into `held`.
\* - If `delta = 1` and `DeviceUsage(g) = Room[g]` (physical growth past soft/room bound), records
\*   an unabsorbed `overrun` of 1 segment targeting strictly older holders, or falling back to `e`
\*   itself (self-absorption) when no older holder exists; never targets a newer epoch of the same
\*   deployment.
SettleAndExitWindow(w, g, delta) ==
    /\ alive[w]
    /\ (win[g] = w \/ w \in win2[g])
    /\ delta \in 0..1
    /\ LET e == OwnerEpoch[w]
           olderHolders == OlderHolders(g, e)
           ovTargets == IF olderHolders # {} THEN olderHolders
                        ELSE IF held[<<g, e>>] > 0 THEN {e}
                        ELSE {}
           fits == DeviceUsage(g) + delta <= Room[g]
           canOverrun == ~fits /\ delta = 1 /\ overrun[<<w, g>>].bytes = 0 /\ ovTargets # {}
       IN /\ (fits \/ canOverrun)
          /\ IF fits THEN
                 /\ held' = [held EXCEPT ![<<g, e>>] = @ + delta]
                 /\ UNCHANGED <<pqueue, req, overrun, demand, notified>>
             ELSE
                 LET ov1 == [overrun EXCEPT ![<<w, g>>] = [bytes |-> 1, targets |-> ovTargets]]
                     demRaw == RecomputeDemands(req, ov1, demand)
                     reqEv == EvictTargetedReqs(req, demRaw)
                     dem1 == RecomputeDemands(reqEv, ov1, demRaw)
                 IN /\ overrun' = ov1
                    /\ req' = reqEv
                    /\ pqueue' = SyncPendingQueues(pqueue, reqEv)
                    /\ demand' = dem1
                    /\ notified' = NotifyTargets(notified, dem1, g, ovTargets)
                    /\ UNCHANGED held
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
    /\ UNCHANGED <<alive, reclaimable>>

\* Once space frees on `g`, absorb an active overrun back into `held` and lift any overrun-only
\* standing demand.
AbsorbOverrun(w, g) ==
    /\ alive[w]
    /\ overrun[<<w, g>>].bytes > 0
    /\ DeviceUsage(g) + overrun[<<w, g>>].bytes <= Room[g]
    /\ LET b == overrun[<<w, g>>].bytes
           ov1 == [overrun EXCEPT ![<<w, g>>] = NoOverrun]
           dem1 == RecomputeDemands(req, ov1, demand)
       IN /\ held' = [held EXCEPT ![<<g, OwnerEpoch[w]>>] = @ + b]
          /\ overrun' = ov1
          /\ demand' = dem1
          /\ notified' = ClearLiftedNotified(notified, dem1)
    /\ UNCHANGED <<alive, reclaimable, win, win2, wqueue, pqueue, req>>

\* ---------------------------------------------------------------------------
\* Allocation request: immediate grant, zero-shortfall FIFO wait behind active
\* window/queue/overrun, or positive-shortfall reclaim wait.
\* ---------------------------------------------------------------------------

SubmitReq(r, w, g, ask) ==
    /\ req[r].st = "free"
    /\ alive[w]
    /\ ask \in 1..MaxAsk
    /\ LET e == OwnerEpoch[w]
           otherHolders == OlderHolders(g, e)
           mustQueue == (win[g] # None /\ win[g] # w) \/ Len(pqueue[g]) > 0 \/ OverrunOn(g) > 0
           fits == DeviceUsage(g) + OverrunOn(g) + ask <= Room[g]
       IN IF demand[<<g, e>>].on THEN
              \* Never queue behind a standing demand targeting caller's own epoch.
              /\ req' = [req EXCEPT ![r] = [st |-> "refused", owner |-> w, gpu |-> g,
                                            epoch |-> e, ask |-> ask, need |-> 0, targets |-> {}]]
              /\ UNCHANGED <<held, pqueue, demand, notified>>
          ELSE IF ~mustQueue /\ fits THEN
              /\ held' = [held EXCEPT ![<<g, e>>] = @ + ask]
              /\ req' = [req EXCEPT ![r] = [st |-> "granted", owner |-> w, gpu |-> g,
                                            epoch |-> e, ask |-> ask, need |-> 0, targets |-> {}]]
              /\ UNCHANGED <<pqueue, demand, notified>>
          ELSE IF mustQueue /\ fits THEN
              \* Zero-shortfall waiter behind an active window, queue, or overrun.
              IF WindowBlockDropsRequest /\ win[g] # None THEN
                  /\ req' = [req EXCEPT ![r] = [st |-> "dropped", owner |-> w, gpu |-> g,
                                                epoch |-> e, ask |-> ask, need |-> 0, targets |-> {}]]
                  /\ UNCHANGED <<held, pqueue, demand, notified>>
              ELSE
                  /\ req' = [req EXCEPT ![r] = [st |-> "pending", owner |-> w, gpu |-> g,
                                                epoch |-> e, ask |-> ask, need |-> 0, targets |-> {}]]
                  /\ pqueue' = [pqueue EXCEPT ![g] = Append(@, r)]
                  /\ UNCHANGED <<held, demand, notified>>
          ELSE IF otherHolders = {} THEN
              /\ req' = [req EXCEPT ![r] = [st |-> "refused", owner |-> w, gpu |-> g,
                                            epoch |-> e, ask |-> ask, need |-> 0, targets |-> {}]]
              /\ UNCHANGED <<held, pqueue, demand, notified>>
          ELSE
              LET reqCand == [req EXCEPT ![r] = [st |-> "pending", owner |-> w, gpu |-> g,
                                                 epoch |-> e, ask |-> ask, need |-> ask,
                                                 targets |-> otherHolders]]
                  demCand == RecomputeDemands(reqCand, overrun, demand)
              IN IF AllTargetsExhausted(r, reqCand, demCand) THEN
                     /\ req' = [req EXCEPT ![r] = [st |-> "refused", owner |-> w, gpu |-> g,
                                                   epoch |-> e, ask |-> ask, need |-> 0,
                                                   targets |-> {}]]
                     /\ UNCHANGED <<held, pqueue, demand, notified>>
                 ELSE
                     LET reqEv == EvictTargetedReqs(reqCand, demCand)
                         dem1 == RecomputeDemands(reqEv, overrun, demCand)
                         pq1 == SyncPendingQueues([pqueue EXCEPT ![g] = Append(@, r)], reqEv)
                     IN /\ req' = reqEv
                        /\ pqueue' = pq1
                        /\ demand' = dem1
                        /\ notified' = NotifyTargets(notified, dem1, g, otherHolders)
                        /\ UNCHANGED held
    /\ UNCHANGED <<alive, reclaimable, win, win2, wqueue, overrun>>

\* ---------------------------------------------------------------------------
\* In-place FIFO head promotion for a zero-shortfall waiter whose shortfall
\* turned positive by the time the window cleared.
\* ---------------------------------------------------------------------------

PromoteHead(r) ==
    /\ req[r].st = "pending"
    /\ req[r].need = 0
    /\ LET g == req[r].gpu
           e == req[r].epoch
           ask == req[r].ask
           otherHolders == OlderHolders(g, e)
       IN /\ win[g] = None
          /\ Len(pqueue[g]) > 0 /\ Head(pqueue[g]) = r
          /\ DeviceUsage(g) + OverrunOn(g) + ask > Room[g]
          /\ IF otherHolders = {} THEN
                 LET req1 == [req EXCEPT ![r].st = "refused", ![r].need = 0, ![r].targets = {}]
                     dem1 == RecomputeDemands(req1, overrun, demand)
                 IN /\ req' = req1
                    /\ pqueue' = [pqueue EXCEPT ![g] = Tail(@)]
                    /\ demand' = dem1
                    /\ notified' = ClearLiftedNotified(notified, dem1)
             ELSE
                 LET reqCand == [req EXCEPT ![r].need = ask, ![r].targets = otherHolders]
                     demCand == RecomputeDemands(reqCand, overrun, demand)
                 IN IF ~NoExhaustedCheckOnPromote /\ AllTargetsExhausted(r, reqCand, demCand) THEN
                        LET req1 == [req EXCEPT ![r].st = "refused", ![r].need = 0, ![r].targets = {}]
                            dem1 == RecomputeDemands(req1, overrun, demand)
                        IN /\ req' = req1
                           /\ pqueue' = [pqueue EXCEPT ![g] = Tail(@)]
                           /\ demand' = dem1
                           /\ notified' = ClearLiftedNotified(notified, dem1)
                    ELSE
                        LET reqEv == EvictTargetedReqs(reqCand, demCand)
                            dem1 == RecomputeDemands(reqEv, overrun, demCand)
                        IN /\ req' = reqEv
                           /\ pqueue' = SyncPendingQueues(pqueue, reqEv)
                           /\ demand' = dem1
                           /\ notified' = NotifyTargets(notified, dem1, g, otherHolders)
    /\ UNCHANGED <<alive, held, reclaimable, win, win2, wqueue, overrun>>

\* ---------------------------------------------------------------------------
\* Serving engine reclaim reply: either frees >= 1 segment, or reports exhausted.
\* ---------------------------------------------------------------------------

EngineReclaimSegment(w, g) ==
    /\ alive[w]
    /\ LET e == OwnerEpoch[w]
       IN /\ demand[<<g, e>>].on
          /\ ~demand[<<g, e>>].exhausted
          /\ notified[<<w, g>>]
          /\ reclaimable[<<g, e>>] > 0
          /\ held' = [held EXCEPT ![<<g, e>>] = @ - 1]
          /\ reclaimable' = [reclaimable EXCEPT ![<<g, e>>] = @ - 1]
    /\ UNCHANGED <<alive, win, win2, wqueue, pqueue, req, overrun, demand, notified>>

\* Engine has no reclaimable segment left on `g`: reports `exhausted = TRUE`. Any positive-
\* shortfall pending request on `g` whose every target is now exhausted is immediately refused;
\* zero-shortfall FIFO waiters (`need = 0, targets = {}`) stay queued.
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
                        /\ IF RefuseZeroShortfallOnExhausted
                           THEN AllTargetsExhaustedVacuous(r, req, demMarked)
                           ELSE req[r].need > 0 /\ AllTargetsExhausted(r, req, demMarked)
                     THEN [req[r] EXCEPT
                              !.st = IF req[r].need = 0 THEN "zero_refused" ELSE "refused",
                              !.need = 0,
                              !.targets = {}]
                     ELSE req[r]]
                 dem1 == RecomputeDemands(req1, overrun, demMarked)
             IN /\ req' = req1
                /\ pqueue' = SyncPendingQueues(pqueue, req1)
                /\ demand' = dem1
                /\ notified' = ClearLiftedNotified(notified, dem1)
    /\ UNCHANGED <<alive, held, reclaimable, win, win2, wqueue, overrun>>

\* An epoch's storage on `g` is released externally (retirement / unclaim / close). Pending
\* requests and active overruns drop it as a target.
EpochReleaseStorage(g, e) ==
    /\ held[<<g, e>>] > 0
    /\ held' = [held EXCEPT ![<<g, e>>] = 0]
    /\ reclaimable' = [reclaimable EXCEPT ![<<g, e>>] = 0]
    /\ LET req1 == [r \in Reqs |->
               IF req[r].st = "pending" /\ req[r].gpu = g
               THEN [req[r] EXCEPT !.targets = @ \ {e}]
               ELSE req[r]]
           ov1 == [wg \in Owners \X Gpus |->
               IF wg[2] = g /\ overrun[wg].bytes > 0
               THEN [overrun[wg] EXCEPT !.targets = @ \ {e}]
               ELSE overrun[wg]]
           dem1 == RecomputeDemands(req1, ov1, demand)
       IN /\ req' = req1
          /\ overrun' = ov1
          /\ demand' = dem1
          /\ notified' = [og \in Owners \X Gpus |->
                 IF og[2] = g /\ (OwnerEpoch[og[1]] = e \/ ~dem1[<<g, OwnerEpoch[og[1]]>>].on)
                 THEN FALSE ELSE notified[og]]
    /\ UNCHANGED <<alive, win, win2, wqueue, pqueue>>

\* Retry the FIFO head pending request `r`: grant if window is free, no overrun remains, and
\* room fits; else if `need > 0` and all targets are gone/exhausted, refuse it.
RetryPending(r) ==
    /\ req[r].st = "pending"
    /\ LET g == req[r].gpu
           e == req[r].epoch
           ask == req[r].ask
       IN /\ Len(pqueue[g]) > 0 /\ Head(pqueue[g]) = r
          /\ IF win[g] = None /\ OverrunOn(g) = 0 /\ DeviceUsage(g) + ask <= Room[g] THEN
                 LET req1 == [req EXCEPT ![r].st = "granted", ![r].need = 0, ![r].targets = {}]
                     dem1 == RecomputeDemands(req1, overrun, demand)
                 IN /\ held' = [held EXCEPT ![<<g, e>>] = @ + ask]
                    /\ req' = req1
                    /\ pqueue' = [pqueue EXCEPT ![g] = Tail(@)]
                    /\ demand' = dem1
                    /\ notified' = ClearLiftedNotified(notified, dem1)
             ELSE IF req[r].need > 0 /\ (req[r].targets = {} \/ AllTargetsExhausted(r, req, demand)) THEN
                 LET req1 == [req EXCEPT ![r].st = "refused", ![r].need = 0, ![r].targets = {}]
                     dem1 == RecomputeDemands(req1, overrun, demand)
                 IN /\ req' = req1
                    /\ pqueue' = [pqueue EXCEPT ![g] = Tail(@)]
                    /\ demand' = dem1
                    /\ notified' = ClearLiftedNotified(notified, dem1)
                    /\ UNCHANGED held
             ELSE FALSE
    /\ UNCHANGED <<alive, reclaimable, win, win2, wqueue, overrun>>

\* Update deadline expiry / abandon: refuses pending request `r` and lifts unused demands.
ExpirePending(r) ==
    /\ ~NoDeadline
    /\ req[r].st = "pending"
    /\ LET req1 == [req EXCEPT ![r].st = "refused", ![r].need = 0, ![r].targets = {}]
           dem1 == RecomputeDemands(req1, overrun, demand)
       IN /\ req' = req1
          /\ pqueue' = SyncPendingQueues(pqueue, req1)
          /\ demand' = dem1
          /\ notified' = ClearLiftedNotified(notified, dem1)
    /\ UNCHANGED <<alive, held, reclaimable, win, win2, wqueue, overrun>>

Next ==
    \/ \E w \in Owners : ProcConnect(w) \/ ProcDie(w)
    \/ \E w \in Owners, g \in Gpus :
          \/ EnterWindow(w, g)
          \/ \E delta \in 0..1 : SettleAndExitWindow(w, g, delta)
          \/ AbsorbOverrun(w, g)
          \/ EngineReclaimSegment(w, g)
          \/ EngineReportExhausted(w, g)
    \/ \E r \in Reqs, w \in Owners, g \in Gpus, ask \in 1..MaxAsk : SubmitReq(r, w, g, ask)
    \/ \E g \in Gpus, e \in Epochs : EpochReleaseStorage(g, e)
    \/ \E r \in Reqs : PromoteHead(r) \/ RetryPending(r) \/ ExpirePending(r)

Spec == Init /\ [][Next]_vars

ExitWindowAny(w, g) == \E delta \in 0..1 : SettleAndExitWindow(w, g, delta)

\* Weak fairness of window exit, overrun absorption, engine reply, head promotion, pending retry,
\* and deadline expiry.
Fairness ==
    /\ \A w \in Owners, g \in Gpus :
          /\ WF_vars(ExitWindowAny(w, g))
          /\ WF_vars(AbsorbOverrun(w, g))
          /\ WF_vars(EngineReclaimSegment(w, g))
          /\ WF_vars(EngineReportExhausted(w, g))
    /\ \A r \in Reqs :
          /\ WF_vars(PromoteHead(r))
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

QueueWellFormed ==
    /\ \A g \in Gpus :
          /\ \A i \in 1..Len(pqueue[g]) :
                LET r == pqueue[g][i]
                IN /\ req[r].st = "pending"
                   /\ req[r].gpu = g
                   /\ alive[req[r].owner]
                   /\ \A j \in (i + 1)..Len(pqueue[g]) : pqueue[g][i] # pqueue[g][j]
    /\ \A r \in Reqs :
          req[r].st = "pending" =>
              /\ r \in Range(pqueue[req[r].gpu])
              /\ (req[r].targets # {} => req[r].need > 0)

NoOrphanDemand ==
    \A ge \in Gpus \X Epochs :
        demand[ge].on =>
            \/ \E r \in Reqs :
                   req[r].st = "pending" /\ req[r].gpu = ge[1] /\ ge[2] \in req[r].targets
            \/ \E w \in Owners :
                   overrun[<<w, ge[1]>>].bytes > 0 /\ ge[2] \in overrun[<<w, ge[1]>>].targets

StandingDemandKept ==
    \A r \in Reqs :
        req[r].st = "pending" =>
            \A e \in req[r].targets :
                demand[<<req[r].gpu, e>>].on /\ demand[<<req[r].gpu, e>>].bytes >= req[r].need

OverrunDemandKept ==
    \A w \in Owners, g \in Gpus :
        overrun[<<w, g>>].bytes > 0 =>
            \A e \in overrun[<<w, g>>].targets :
                /\ demand[<<g, e>>].on
                /\ demand[<<g, e>>].bytes >= overrun[<<w, g>>].bytes

NoWaitBehindDemandTargetingSelf ==
    \A r \in Reqs :
        req[r].st = "pending" => ~demand[<<req[r].gpu, req[r].epoch>>].on

NoExhaustedPending ==
    \A r \in Reqs :
        (req[r].st = "pending" /\ req[r].need > 0) => ~AllTargetsExhausted(r, req, demand)

NoZeroShortfallExhaustedRefusal ==
    \A r \in Reqs : req[r].st # "zero_refused"

NoWindowBlockDrop ==
    \A r \in Reqs : req[r].st # "dropped"

EpochMonotoneTargets ==
    /\ \A r \in Reqs :
          req[r].st = "pending" =>
              \A e \in req[r].targets : EpochRank[e] < EpochRank[req[r].epoch]
    /\ \A w \in Owners, g \in Gpus :
          overrun[<<w, g>>].bytes > 0 =>
              \A e \in overrun[<<w, g>>].targets : EpochRank[e] <= EpochRank[OwnerEpoch[w]]

Safety ==
    /\ DeviceBound
    /\ WindowExclusive
    /\ QueueWellFormed
    /\ NoOrphanDemand
    /\ StandingDemandKept
    /\ OverrunDemandKept
    /\ NoWaitBehindDemandTargetingSelf
    /\ NoExhaustedPending
    /\ NoZeroShortfallExhaustedRefusal
    /\ NoWindowBlockDrop
    /\ EpochMonotoneTargets

PendingFinality == \A r \in Reqs : Pending(r) ~> (Granted(r) \/ Refused(r))

WindowFinality == \A g \in Gpus, w \in Owners : WaitingWindow(g, w) ~> (win[g] = w \/ ~alive[w])
=============================================================================
