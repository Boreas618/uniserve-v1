---------------------------- MODULE DeviceStorage ----------------------------
(***************************************************************************)
(* The design model of the Storage Server's device storage and of its      *)
(* Transfer Server (`backends/storage-server`, the machine                 *)
(* `core/src/device_storage/`): claims of a deployment by its heads, the   *)
(* scopes and epochs that retain tensors, the epochs a head claims,        *)
(* publishes and retires, the storages the server allocates for a worker   *)
(* at the size its allocator observed, read-only and exclusive tensors     *)
(* packed in those storages with their writer and standbys, the shoot-down *)
(* of the processes a claim or a writer supersedes, the GPUs' quotas with  *)
(* what the processes reserve and what a lost process leaves for its       *)
(* relaunch, each GPU's room as the server found it free at its start and  *)
(* every byte the server counts on the GPU within it (items inside a       *)
(* deployment's quota and outside it on the device), a head's weight moves *)
(* that relocate tensors between storages, the engines' buffer pool        *)
(* sessions opened under the claim, the processes and heads the server     *)
(* forgets, the Transfer Server's tasks with their priorities,             *)
(* cancellations and deadlines, the Transfer Server's loss, storages a     *)
(* worker derives from tensors its epoch retains by a Transfer Server      *)
(* task, and the restart in place that hands everything to a successor.    *)
(*                                                                         *)
(* The server's state is what `DeviceStorage` holds: `dep` its             *)
(* deployments, `ten` its tensors, `sto` its storages, `shot` its          *)
(* processes' shoot-downs, `limits`, `res`, `lost` and `wonly` its quotas, *)
(* `sess` its sessions, `room` its GPUs' rooms; `ts` is the server's       *)
(* Transfer Server, `task` its tasks, `rs` its restart. The environment is *)
(* the heads and the worker processes (`hconn`, `proc`), which connect,    *)
(* end, die and send requests in any order, the allocator that reports an  *)
(* allocation's observed size, and the Transfer Server's process, which    *)
(* copies chunks of its tasks by priority and may die or lose its          *)
(* connection at any step. A worker process is one connection of a worker: *)
(* the server knows a process by the pidfd of its connection.              *)
(*                                                                         *)
(* Bytes are small numbers: the arithmetic of a quota is sums, maxima and  *)
(* one comparison. Each hazard is behaviour switched on by its name in     *)
(* `Hazards`: the code as it was built before the model found it wrong, or *)
(* a guard of the design taken away, which the configurations show breaks  *)
(* a property.                                                             *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS
    Deployments,  \* the deployments the server holds storage of
    Heads,        \* the heads (a daemon's connection, an engine's main process) of a deployment
    HeadOf,       \* [Heads -> Deployments]
    Procs,        \* worker processes, each connected once
    ProcOf,       \* [Procs -> [d: Deployments, s: Scopes, gen: Nat]]: a process's identity
    Scopes,       \* the scopes processes and claims name
    Epochs,       \* epoch numbers; a new head's epochs may take an earlier head's numbers
    Claimants,    \* who claims on an epoch's behalf: the engine's heads, the updater
    Keys,         \* tensor keys
    KeyAccess,    \* [Keys -> {"ro", "x"}]: read-only or exclusive
    KeyOffset,    \* [Keys -> Nat]: where a key lies in an allocation it is packed in, one byte long
    Locs,         \* the locations a storage may lie at
    Gpus,         \* the locations that are GPUs, whose storage the quotas count
    Storages,     \* storage numbers
    Sizes,        \* the bytes an allocation may be asked for, and observed at
    Items,        \* what a process reserves: a graph pool, process storage, staging, a context
    WorkerItems,  \* the items a worker reserves
    OutsideItems, \* the worker items outside a deployment's quota, on the device alone (a shadow sandbox)
    TransferItems, \* the items the Transfer Server reserves
    Limits,       \* the limits a worker may state for its epoch on a GPU
    DeviceRooms,  \* the bytes the server may find free on a GPU at its start
    Bytes,        \* the bytes a process may reserve of an item on a GPU
    Gens,         \* the launch generations of the engines whose sessions the server opens
    Tasks,        \* the Transfer Server's task numbers
    Priorities,   \* task priorities as numbers, a larger one copied first
    Chunks,       \* the chunks each task copies
    MaxClaims,    \* the claims a deployment's heads may make anew (a bound)
    MaxRestarts,  \* the restarts in place (a bound)
    MaxTsStarts,  \* the Transfer Server processes the server starts (a bound)
    Env,          \* the environment's optional behaviours a configuration searches: a fence
                  \* that fails ("fail"), an allocation freed before it is put ("unallocate"),
                  \* the server forgetting a process ("prune"), a worker deriving a storage
                  \* ("derive")
    Hazards       \* the hazards switched on

None == "none"
Ids == Keys \X Locs
Slots == Gpus \X Items
Sessions == Deployments \X Epochs \X Gens

(* The entry of a key at a location that holds no tensor, of a storage      *)
(* number that holds no storage, of a session not open, and of a task       *)
(* number not in use. A field holds values of one kind in every state (the  *)
(* storage numbers are positive, 0 is none), so that TLC compares states.   *)
NoTensor == [on |-> FALSE, acc |-> "ro", ret |-> {}, pub |-> <<None, 0>>, writer |-> None,
             standby |-> {}, sto |-> 0, wrote |-> {}, off |-> 0, len |-> 0]
NoStorage == [on |-> FALSE, size |-> 0, loc |-> None, dep |-> None, st |-> "none", holder |-> None,
              origin |-> None]
NoSession == [on |-> FALSE, opener |-> None, closing |-> FALSE, c |-> 0]
(* A task's `dst` is its derivation: "none" for a task that copies between *)
(* retained tensors, "copying" while it fills the storage `dsto` that the  *)
(* key `dkey` is derived into, then "published" or "failed".               *)
NoTask == [st |-> "free", owner |-> None, prio |-> 0, regions |-> {}, cancel |-> FALSE,
           deadline |-> FALSE, left |-> 0, inflight |-> FALSE, reaped |-> FALSE,
           dkey |-> None, dsto |-> 0, dst |-> "none"]

(***************************************************************************)
(* Hazards. The first eight reproduce earlier implementation defects       *)
(* caught by the model; the others take a guard of the design away.        *)
(***************************************************************************)
H(name) == name \in Hazards

\* A Transfer Server whose connection closed has its tasks ended at once, while
\* its process may still copy.
EarlyEnd == H("EarlyEnd")
\* A worker may state a limit below its quota's usage, which then exceeds it.
ShrinkingLimit == H("ShrinkingLimit")
\* A put that takes the place of a tensor its caller does not see brings storage of its own,
\* of the size it states, which no allocation counted.
UnadmittedReplace == H("UnadmittedReplace")
\* A process of a previous claim reads tensors, reserves and submits tasks.
StaleAccess == H("StaleAccess")
\* A process sees what another deployment published.
ForeignRead == H("ForeignRead")
\* The Transfer Server's reservations outlive the restart that stopped it.
KeptChildReservation == H("KeptChildReservation")
\* A process of an epoch its deployment does not hold reaches the deployment's tensors.
UnheldEpoch == H("UnheldEpoch")
\* A promotion takes a standby's tensor whether or not the standby still sees it.
BlindPromote == H("BlindPromote")
\* An allocation is made without admission against the quota.
NoAdmission == H("NoAdmission")
\* A write takes over an exclusive tensor without shooting its writer down.
UnfencedWriter == H("UnfencedWriter")
\* The Transfer Server copies a chunk of any task, whatever its priority.
PriorityBlind == H("PriorityBlind")
\* An epoch on trial's tensors are seen by every epoch.
TrialVisible == H("TrialVisible")
\* A restart in place hands over while a task runs, which no one then ends.
BusyHandover == H("BusyHandover")
\* An allocation's observed size is taken without admission: the quota trusts the size asked.
StatedAdmission == H("StatedAdmission")
\* A relocation merges a moved copy into another deployment's copy of its key.
ForeignMerge == H("ForeignMerge")
\* A session opens without the deployment's current claim, of an epoch it may not hold.
UnclaimedSession == H("UnclaimedSession")
\* A derived tensor is put at its derivation's submission, before its copies landed.
EarlyPublish == H("EarlyPublish")
\* An allocation, a derivation or a reservation is made without admission against its GPU's room.
NoDeviceAdmission == H("NoDeviceAdmission")
\* A put takes the place of a copy its caller does not see whatever epoch published it: the
\* copy of an epoch held and not published moves to the caller's storage with its retainers, and
\* the storage that epoch's processes read is released.
HiddenReplace == H("HiddenReplace")
\* A relocation merges a moved copy's retainers into the copy of its key at the target whatever
\* epoch published that copy: the retainers of an epoch that does not see the copy, which an
\* epoch held and not published put, come to lie on it.
HiddenMerge == H("HiddenMerge")
\* A head reclaims an epoch it previously discarded on trial under the same claim, and
\* publishing does not clear it from `disc`, leaving the committed epoch permanently private.
DiscardedReuse == H("DiscardedReuse")
\* A batch allocation is made without combined admission against the quota.
NoBatchAdmission == H("NoBatchAdmission")
\* A batch allocation's observed sizes are taken without combined admission against the quota.
BatchStatedAdmission == H("BatchStatedAdmission")
\* A batch allocation is made without combined admission against its GPU's room.
NoBatchDeviceAdmission == H("NoBatchDeviceAdmission")
\* A batch allocation whose combined observed sizes exceed the quota grants a fitting subset
\* and drops the rest, violating atomic all-or-nothing settlement.
PartialBatchGrant == H("PartialBatchGrant")
\* A disconnected process's outside-quota reservation is kept in `lost`, surviving its process.
LostOutside == H("LostOutside")
\* A worker reserves an outside-quota item without admission against its deployment's outside cap.
NoOutsideLimitAdmission == H("NoOutsideLimitAdmission")

VARIABLES
    dep,           \* [Deployments -> [claim, head, epochs, pub, disc, named]]
    hconn,         \* [Heads -> BOOLEAN]: the head's connection is open
    proc,          \* [Procs -> [st, e, c, alive]]: a worker process
    shot,          \* [Procs -> {"none", "killing", "done", "failed"}]: the server's shoot-down of it
    ten,           \* [Ids -> tensor record]: `NoTensor` where none lies
    sto,           \* [Storages -> storage record]: `NoStorage` where none is held
    limits,        \* [Deployments \X Gpus \X Epochs -> Nat]: a stated limit, 0 for none
    outsideLimits, \* [Deployments \X Gpus -> Nat]: a stated outside-quota cap, 0 for none
    res,           \* [Procs -> [Slots -> Nat]]: what a connected process reserves
    lost,          \* [Deployments \X Scopes \X Epochs -> [Slots -> Nat]]: kept for a relaunch
    wonly,         \* SUBSET (Deployments \X Epochs): epochs kept as their weights alone
    sess,          \* [Sessions -> session record]: `NoSession` for an engine with none open
    ts,            \* the Transfer Server: [st, conn, alive, res, starts]
    task,          \* [Tasks -> task record]: `NoTask` for a number not in use
    rs,            \* the restart in place: [st, n, handed]
    room           \* [Gpus -> [on, bytes]]: the bytes the server found free on the GPU at its start

vars == <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* What a restart in place hands over: the server's state, and the clients' *)
(* connections, which it passes on.                                         *)
carried == <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, room>>

Dep(p) == ProcOf[p].d
Scope(p) == ProcOf[p].s
Retainer(p) == <<Dep(p), Scope(p), proc[p].e>>

(***************************************************************************)
(* Sums and maxima.                                                        *)
(***************************************************************************)
SumOf(S, f) ==
    LET sum[T \in SUBSET S] == IF T = {} THEN 0 ELSE LET x == CHOOSE x \in T : TRUE IN f[x] + sum[T \ {x}]
    IN sum[S]
Max(S) == IF S = {} THEN 0 ELSE CHOOSE m \in S : \A n \in S : n <= m
Min(S) == CHOOSE m \in S : \A n \in S : m <= n

(***************************************************************************)
(* The server's view.                                                      *)
(***************************************************************************)
Connected(p) == proc[p].st = "connected"
Current(p) == proc[p].c = dep[Dep(p)].claim /\ proc[p].c > 0
(* A process of the current claim, of an epoch its deployment holds: only   *)
(* such a process reaches the deployment's tensors (`is_held`).             *)
Held(p) == Current(p) /\ (proc[p].e \in dep[Dep(p)].epochs \/ UnheldEpoch)
Private(d) == (dep[d].epochs \ dep[d].pub) \cup dep[d].disc
Named(e, named) == UNION {named[e][c] : c \in Claimants}

(* `sees`: a process reads a tensor its own epoch published, or one an      *)
(* epoch of its deployment published that every epoch reads.               *)
Sees(p, t) ==
    \/ t.pub = <<Dep(p), proc[p].e>>
    \/ /\ \/ t.pub[1] = Dep(p)
          \/ ForeignRead
       /\ \/ t.pub[2] \notin Private(t.pub[1])
          \/ TrialVisible

(* `dropped`: the epoch that published a tensor was discarded after a      *)
(* rolled-back trial, so no process reads the tensor as its epoch's own.   *)
Dropped(t) == t.pub[2] \in dep[t.pub[1]].disc

(* Every retainer of copy `t` reads copy `c` of its deployment: `c` is of  *)
(* the retainer's epoch or of an epoch that is not private, or `c`'s epoch *)
(* was discarded. A relocation merges `t` into `c` only then.              *)
SeenBy(t, c) ==
    \/ Dropped(c)
    \/ c.pub[2] \notin Private(c.pub[1])
    \/ \A r \in t.ret : r[3] = c.pub[2]

Exists(id) == ten[id].on
RetainedBy(id, d) == Exists(id) /\ \E r \in ten[id].ret : r[1] = d
(* A tensor names p as its writer, a standby or a process that wrote it.    *)
Refers(t, p) == t.writer = p \/ p \in t.standby \/ p \in t.wrote
(* An allocation no tensor lies in yet.                                     *)
Pending(s) == sto[s].st \in {"allocating", "allocated"}

(* A quota: per deployment and GPU, each storage the deployment owns there *)
(* (a pending allocation too: the GPU holds it), each scope and epoch's    *)
(* largest reservation of each item inside the quota (its processes' and   *)
(* what a lost one left), and the Transfer Server's reservations. An item  *)
(* outside the quota (`OutsideItems`) counts on its GPU's room alone.      *)
InsideItems == Items \ OutsideItems
StoragesOf(d, g) == {s \in Storages : sto[s].on /\ sto[s].loc = g /\ sto[s].dep = d}
WorkerRes(d, s, e, x, res1, lost1) ==
    Max({res1[q][x] : q \in {y \in Procs : Connected(y) /\ Dep(y) = d /\ Scope(y) = s /\ proc[y].e = e}}
        \cup {lost1[<<d, s, e>>][x]})
UsageOf(d, g, res1, lost1, tsres) ==
    SumOf(StoragesOf(d, g), [s \in Storages |-> sto[s].size])
    + SumOf(Scopes \X Epochs \X InsideItems,
            [y \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res1, lost1)])
    + SumOf(Items, [i \in Items |-> tsres[<<g, i>>]])
Usage(d, g) == UsageOf(d, g, res, lost, ts.res)
Stated(d, g, lims) == {lims[<<d, g, e>>] : e \in Epochs} \ {0}
HasLimit(d, g) == Stated(d, g, limits) # {}
Limit(d, g) == Min(Stated(d, g, limits))
Fits(d, g) == HasLimit(d, g) => Usage(d, g) <= Limit(d, g)
(* Whether `d`'s quota on `l` holds `bytes` more than it holds now, beyond   *)
(* `freed` bytes it holds already and gives back (`spec_fits_at`).          *)
Admits(d, l, bytes, freed) ==
    (l \in Gpus /\ HasLimit(d, l)) => Usage(d, l) + bytes <= Limit(d, l) + freed

(* A deployment's share of GPU g: each storage it owns there and each      *)
(* scope and epoch's largest reservation of every item, inside its quota   *)
(* and outside it.                                                          *)
DeviceShare(d, g, res1, lost1) ==
    SumOf(StoragesOf(d, g), [s \in Storages |-> sto[s].size])
    + SumOf(Scopes \X Epochs \X Items,
            [y \in Scopes \X Epochs \X Items |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res1, lost1)])
(* What the server counts on GPU g: every deployment's share and the        *)
(* Transfer Server's reservations, once. A GPU's room holds it once the     *)
(* server calibrated the room.                                              *)
DeviceUsageOf(g, res1, lost1, tsres) ==
    SumOf(Deployments, [d \in Deployments |-> DeviceShare(d, g, res1, lost1)])
    + SumOf(Items, [i \in Items |-> tsres[<<g, i>>]])
DeviceUsage(g) == DeviceUsageOf(g, res, lost, ts.res)
DeviceFits(g) == room[g].on => DeviceUsage(g) <= room[g].bytes
(* Whether g's room holds `bytes` more than the server counts on g now,     *)
(* beyond `freed` bytes counted already and given back.                     *)
DeviceAdmits(l, bytes, freed) ==
    (l \in Gpus /\ room[l].on) => DeviceUsage(l) + bytes <= room[l].bytes + freed
(* Whether g's room holds what the server counts on g with the reservations *)
(* `res1`, `lost1` and `tsres`.                                             *)
DeviceHolds(g, res1, lost1, tsres) ==
    room[g].on => DeviceUsageOf(g, res1, lost1, tsres) <= room[g].bytes

(* A deployment's worker outside-quota usage on GPU g: each scope and       *)
(* epoch's largest reservation of every item outside the deployment's quota.*)
OutsideUsageOf(d, g, res1, lost1) ==
    SumOf(Scopes \X Epochs \X OutsideItems,
          [y \in Scopes \X Epochs \X OutsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res1, lost1)])
OutsideUsage(d, g) == OutsideUsageOf(d, g, res, lost)
OutsideFits(d, g) == outsideLimits[<<d, g>>] > 0 => OutsideUsage(d, g) <= outsideLimits[<<d, g>>]
OutsideHolds(d, g, res1, lost1) ==
    outsideLimits[<<d, g>>] > 0 => OutsideUsageOf(d, g, res1, lost1) <= outsideLimits[<<d, g>>]

(* Whether a quota after a change exceeds its limit: the design refuses any *)
(* quota past its limit; the code as built refused only one that grew past  *)
(* it.                                                                      *)
Overrun(usage0, usage1, limit1) ==
    IF ShrinkingLimit THEN usage1 > limit1 /\ usage1 > usage0 ELSE usage1 > limit1

(***************************************************************************)
(* Initial state.                                                          *)
(***************************************************************************)
Init ==
    /\ dep = [d \in Deployments |-> [claim |-> 0, head |-> None, epochs |-> {}, pub |-> {},
                                     disc |-> {}, named |-> [e \in Epochs |-> [c \in Claimants |-> {}]]]]
    /\ hconn = [h \in Heads |-> FALSE]
    /\ proc = [p \in Procs |-> [st |-> "idle", e |-> 0, c |-> 0, alive |-> FALSE]]
    /\ shot = [p \in Procs |-> "none"]
    /\ ten = [id \in Ids |-> NoTensor]
    /\ sto = [s \in Storages |-> NoStorage]
    /\ limits = [x \in Deployments \X Gpus \X Epochs |-> 0]
    /\ outsideLimits = [x \in Deployments \X Gpus |-> 0]
    /\ res = [p \in Procs |-> [x \in Slots |-> 0]]
    /\ lost = [x \in Deployments \X Scopes \X Epochs |-> [y \in Slots |-> 0]]
    /\ wonly = {}
    /\ sess = [k \in Sessions |-> NoSession]
    /\ ts = [st |-> "down", conn |-> FALSE, alive |-> FALSE, res |-> [x \in Slots |-> 0], starts |-> 0]
    /\ task = [t \in Tasks |-> NoTask]
    /\ rs = [st |-> "none", n |-> 0, handed |-> 0]
    /\ room = [g \in Gpus |-> [on |-> FALSE, bytes |-> 0]]

(***************************************************************************)
(* Retention: the tensors left with no retainer are released, and with     *)
(* them the retained storages no tensor lies in; a pending allocation      *)
(* stays.                                                                  *)
(***************************************************************************)
(* `ten` once every retainer `Gone(id, r)` names leaves its tensor.        *)
Drop(Gone(_, _)) ==
    [id \in Ids |->
        IF ~Exists(id) THEN NoTensor
        ELSE LET kept == {r \in ten[id].ret : ~Gone(id, r)}
             IN IF kept = {} THEN NoTensor ELSE [ten[id] EXCEPT !.ret = kept]]

(* The tensors become `tens`, and the retained storages none of them lies   *)
(* in are released (`spec_settled`). A released storage leaves its quota    *)
(* at once, which holds of the GPU because the server responds to the      *)
(* request that released it only once the Transfer Server holds nothing of *)
(* it (`Request::Released`): no copy, mapping or creating handle, so its   *)
(* bytes have left the GPU before the requester can allocate them again.   *)
Settle(tens) ==
    /\ ten' = tens
    /\ sto' = [s \in Storages |->
                IF sto[s].on /\ (sto[s].st # "retained" \/ \E id \in Ids : tens[id].on /\ tens[id].sto = s)
                THEN sto[s] ELSE NoStorage]

(***************************************************************************)
(* The heads: connect, claim, unclaim, publish, keep weights, disconnect.  *)
(***************************************************************************)
HeadConnect(h) ==
    /\ ~hconn[h]
    /\ hconn' = [hconn EXCEPT ![h] = TRUE]
    /\ UNCHANGED <<dep, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* The head's connection closes: the deployment keeps its claim, with no   *)
(* head, until another head claims it; the head's tasks are cancelled, and  *)
(* the sessions it opened close once the engine's processes are out.        *)
HeadDisconnect(h) ==
    /\ hconn[h]
    /\ hconn' = [hconn EXCEPT ![h] = FALSE]
    /\ dep' = [dep EXCEPT ![HeadOf[h]].head = IF @ = h THEN None ELSE @]
    /\ sess' = [k \in Sessions |-> IF sess[k].on /\ sess[k].opener = h THEN [sess[k] EXCEPT !.closing = TRUE] ELSE sess[k]]
    /\ task' = [t \in Tasks |-> IF task[t].owner = h /\ task[t].st \in {"run", "lost"}
                                THEN [task[t] EXCEPT !.cancel = TRUE] ELSE task[t]]
    /\ UNCHANGED <<proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, rs, room>>

(* The connected head `t` takes its deployment's claim over from the       *)
(* connected head `f` that holds it (`Request::TakeClaim`): `t` becomes the *)
(* deployment's head, and the claim, its epochs and everything they hold    *)
(* stay as they are. `f` stays connected, holding nothing of the claim, and *)
(* keeps the tasks and sessions it opened until its connection closes.      *)
HeadMove(f, t) ==
    /\ f # t /\ hconn[f] /\ hconn[t] /\ HeadOf[t] = HeadOf[f]
    /\ dep[HeadOf[f]].head = f /\ dep[HeadOf[f]].claim > 0
    /\ dep' = [dep EXCEPT ![HeadOf[f]].head = t]
    /\ UNCHANGED <<hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* The processes that hold access to a deployment's tensors: their writer, *)
(* a standby, or a process that wrote one and whose fence did not end.      *)
Holders(d) ==
    {p \in Procs : Dep(p) = d /\ \E id \in Ids : Exists(id) /\ Refers(ten[id], p)}

(* The processes that must be out before a head that does not hold the      *)
(* claim claims: every connected worker of the deployment, and every holder *)
(* of its tensors under another claim; those whose shoot-down finished are   *)
(* out.                                                                     *)
ClaimVictims(d) ==
    {p \in Procs : shot[p] # "done" /\
        \/ Connected(p) /\ Dep(p) = d
        \/ p \in Holders(d) /\ (proc[p].c # dep[d].claim \/ dep[d].claim = 0)}

Claimable(h) ==
    LET d == HeadOf[h] IN
    /\ hconn[h]
    /\ IF dep[d].head \in {h, None} THEN TRUE ELSE ~hconn[dep[d].head]

(* A claim waits while victims are out of reach: each is shot down. A      *)
(* claim one of whose victims' fence failed is refused and shoots no one     *)
(* down: it could not succeed.                                              *)
ClaimWait(h) ==
    LET d == HeadOf[h] IN
    /\ Claimable(h)
    /\ dep[d].head # h
    /\ ClaimVictims(d) # {}
    /\ \A q \in ClaimVictims(d) : shot[q] # "failed"
    /\ shot' = [p \in Procs |-> IF p \in ClaimVictims(d) /\ shot[p] = "none" THEN "killing" ELSE shot[p]]
    /\ UNCHANGED <<dep, hconn, proc, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* `claim`: head h claims for claimant `cl` the scopes S of epoch e and     *)
(* retires the epochs R.                                                    *)
Claim(h, cl, S, e, R) ==
    LET d == HeadOf[h]
        held == dep[d].head = h
        trial == dep[d].epochs \ dep[d].pub
        retired == R \cup (IF held THEN {} ELSE trial \ {e})
        epochs1 == ((IF held THEN dep[d].epochs ELSE {}) \cup {e}) \ retired
        named0 == IF held THEN dep[d].named ELSE [x \in Epochs |-> [c \in Claimants |-> {}]]
        named1 == [x \in Epochs |-> IF x = e THEN [named0[x] EXCEPT ![cl] = S]
                                    ELSE IF x \in epochs1 THEN named0[x]
                                    ELSE [c \in Claimants |-> {}]]
        named == Named(e, named1)
        claim1 == IF held THEN dep[d].claim ELSE dep[d].claim + 1
    IN
    /\ Claimable(h)
    /\ ~held \/ e \notin dep[d].disc \/ DiscardedReuse
    /\ held \/ ClaimVictims(d) = {}
    /\ claim1 <= MaxClaims
    /\ dep' = [dep EXCEPT ![d] = [claim |-> claim1, head |-> h, epochs |-> epochs1,
                                  pub |-> (IF held THEN dep[d].pub ELSE {}) \cap epochs1,
                                  disc |-> IF held THEN dep[d].disc \cup (trial \cap retired) ELSE {},
                                  named |-> named1]]
    /\ Settle(Drop(LAMBDA id, r : r[1] = d /\ (r[3] \in retired \/ (r[3] = e /\ r[2] \notin named))))
    /\ limits' = [x \in DOMAIN limits |-> IF x[1] = d /\ x[3] \in retired THEN 0 ELSE limits[x]]
    /\ lost' = [x \in DOMAIN lost |-> IF x[1] = d /\ (~held \/ x[3] \in retired)
                                      THEN [y \in Slots |-> 0] ELSE lost[x]]
    /\ wonly' = {x \in wonly : x[1] # d \/ (held /\ x[2] \notin retired)}
    /\ UNCHANGED <<hconn, proc, shot, outsideLimits, res, sess, ts, task, rs, room>>

IsHead(h) == hconn[h] /\ dep[HeadOf[h]].head = h

(* `unclaim`: every claimant of e stops naming the scopes S, and e's        *)
(* retention of them ends.                                                  *)
Unclaim(h, e, S) ==
    LET d == HeadOf[h] IN
    /\ IsHead(h)
    /\ dep' = [dep EXCEPT ![d].named[e] = IF e \in dep[d].epochs THEN [c \in Claimants |-> @[c] \ S] ELSE @]
    /\ Settle(Drop(LAMBDA id, r : r[1] = d /\ r[3] = e /\ r[2] \in S))
    /\ UNCHANGED <<hconn, proc, shot, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* `publish`: the committed epochs E become readable by every epoch.        *)
Publish(h, E) ==
    LET d == HeadOf[h] IN
    /\ IsHead(h)
    /\ E \subseteq dep[d].epochs
    /\ dep' = [dep EXCEPT ![d].pub = @ \cup E,
                          ![d].disc = IF DiscardedReuse THEN @ ELSE @ \ E]
    /\ UNCHANGED <<hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* `keep_weights`: the epochs E keep their read-only tensors and the        *)
(* exclusive ones of the keys C alone; what their stopped processes         *)
(* reserved ends with them.                                                 *)
KeepWeights(h, E, C) ==
    LET d == HeadOf[h] IN
    /\ IsHead(h)
    /\ Settle(Drop(LAMBDA id, r : r[1] = d /\ r[3] \in E /\ ten[id].acc = "x" /\ id[1] \notin C))
    /\ lost' = [x \in DOMAIN lost |-> IF x[1] = d /\ x[3] \in E THEN [y \in Slots |-> 0] ELSE lost[x]]
    /\ wonly' = wonly \cup ({d} \X E)
    /\ UNCHANGED <<dep, hconn, proc, shot, limits, outsideLimits, res, sess, ts, task, rs, room>>

(***************************************************************************)
(* Worker processes: start, connect, die, and the server's view of a       *)
(* closed connection.                                                      *)
(***************************************************************************)
(* Process p starts as a worker of epoch e with the claim token c: one of   *)
(* the tokens its deployment's heads were given (`c` at most the current     *)
(* claim's), or none the server gave (0). A head launches the processes of  *)
(* its epochs with its own token; the environment may start any.            *)
Launch(p, e, c) ==
    /\ proc[p].st = "idle"
    /\ c <= dep[Dep(p)].claim
    /\ proc' = [proc EXCEPT ![p] = [st |-> "launched", e |-> e, c |-> c, alive |-> TRUE]]
    /\ UNCHANGED <<dep, hconn, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

Connect(p) ==
    /\ proc[p].st = "launched" /\ proc[p].alive
    /\ proc' = [proc EXCEPT ![p].st = "connected"]
    /\ UNCHANGED <<dep, hconn, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

Die(p) ==
    /\ proc[p].alive
    /\ proc' = [proc EXCEPT ![p].alive = FALSE]
    /\ UNCHANGED <<dep, hconn, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* The server sees p's connection close (`disconnect`): what p reserved and *)
(* no other process of its scope and epoch reserves is kept for its        *)
(* relaunch while its epoch is claimed and not kept as its weights; the     *)
(* tasks it submitted are cancelled; the allocations it was granted and did *)
(* not put are freed. A process that ends in order reserves nothing first.  *)
Disconnect(p) ==
    LET d == Dep(p)
        key == Retainer(p)
        others == {q \in Procs : q # p /\ Connected(q) /\ Retainer(q) = key}
        keep == proc[p].e \in dep[d].epochs /\ <<d, proc[p].e>> \notin wonly
    IN
    /\ Connected(p)
    /\ proc' = [proc EXCEPT ![p].st = "closed"]
    /\ res' = [res EXCEPT ![p] = [x \in Slots |-> 0]]
    /\ lost' = IF keep
               THEN [lost EXCEPT ![key] = [x \in Slots |->
                        IF (~LostOutside /\ x[2] \in OutsideItems) \/ (\E q \in others : res[q][x] > 0)
                        THEN @[x] ELSE Max({@[x], res[p][x]})]]
               ELSE lost
    /\ sto' = [s \in Storages |-> IF sto[s].on /\ sto[s].st = "allocated" /\ sto[s].holder = p
                                  THEN NoStorage ELSE sto[s]]
    /\ task' = [t \in Tasks |-> IF task[t].owner = p /\ task[t].st \in {"run", "lost"}
                                THEN [task[t] EXCEPT !.cancel = TRUE] ELSE task[t]]
    /\ UNCHANGED <<dep, hconn, shot, ten, limits, outsideLimits, wonly, sess, ts, rs, room>>

(* `ten` once process p is out: it writes, stands by for and wrote nothing. *)
Out(p) ==
    [id \in Ids |->
        IF ~Exists(id) THEN NoTensor
        ELSE [ten[id] EXCEPT !.writer = IF @ = p THEN None ELSE @, !.standby = @ \ {p}, !.wrote = @ \ {p}]]

(* A shoot-down finishes once its process left every GPU.                   *)
ShootDone(p) ==
    /\ shot[p] = "killing"
    /\ ~proc[p].alive
    /\ shot' = [shot EXCEPT ![p] = "done"]
    /\ ten' = Out(p)
    /\ UNCHANGED <<dep, hconn, proc, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* SIGKILL: a process being shot down dies.                                 *)
Kill(p) ==
    /\ shot[p] = "killing" /\ proc[p].alive
    /\ Die(p)

(* A fence's report that its process exited and left every GPU: it died and *)
(* its shoot-down finished, in one step (`Die(p)` then `ShootDone(p)`).     *)
Fenced(p) ==
    /\ shot[p] = "killing"
    /\ proc' = [proc EXCEPT ![p].alive = FALSE]
    /\ shot' = [shot EXCEPT ![p] = "done"]
    /\ ten' = Out(p)
    /\ UNCHANGED <<dep, hconn, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* A fence's report that its process did not leave its GPUs by the          *)
(* deadline: it keeps its access, and whatever waits for it is refused.     *)
ShootFail(p) ==
    /\ shot[p] = "killing"
    /\ shot' = [shot EXCEPT ![p] = "failed"]
    /\ UNCHANGED <<dep, hconn, proc, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(***************************************************************************)
(* Allocations: the server has its allocator create storage for a worker,  *)
(* counted on the quota at once, and counts the size the allocator         *)
(* observed from then on.                                                  *)
(***************************************************************************)
(* What a request of p may reach: a reservation or a task under its         *)
(* deployment's current claim, a tensor for an epoch the deployment holds.  *)
Admitted(p) == Connected(p) /\ (Current(p) \/ StaleAccess)
TensorAdmitted(p) == Connected(p) /\ (Held(p) \/ StaleAccess)

(* `allocate`: p asks for `bytes` at l; storage s is created for it,        *)
(* refused past its deployment's quota on l or past l's room.               *)
Allocate(p, s, l, bytes) ==
    LET d == Dep(p) IN
    /\ Connected(p) /\ Held(p)
    /\ ~sto[s].on
    /\ NoAdmission \/ Admits(d, l, bytes, 0)
    /\ NoDeviceAdmission \/ DeviceAdmits(l, bytes, 0)
    /\ sto' = [sto EXCEPT ![s] = [on |-> TRUE, size |-> bytes, loc |-> l, dep |-> d, st |-> "allocating",
                                  holder |-> p, origin |-> None]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* The allocator created s, `observed` bytes long, for a process still      *)
(* connected: its quota and its GPU's room count the observed size,       *)
(* refused past either.                                                     *)
Allocated(s, observed) ==
    /\ sto[s].on /\ sto[s].st = "allocating" /\ sto[s].holder \in Procs
    /\ Connected(sto[s].holder)
    /\ StatedAdmission \/ Admits(sto[s].dep, sto[s].loc, observed, sto[s].size)
    /\ StatedAdmission \/ NoDeviceAdmission \/ DeviceAdmits(sto[s].loc, observed, sto[s].size)
    /\ sto' = [sto EXCEPT ![s].st = "allocated", ![s].size = observed]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* A pending allocation is freed: its allocator failed, its holder left, a *)
(* quota refused its observed size, or its move failed. A derivation's     *)
(* storage is freed by its end alone (`DeriveEnd`).                         *)
Unallocate(s) ==
    /\ sto[s].on /\ Pending(s)
    /\ sto[s].holder # "derive"
    /\ sto' = [sto EXCEPT ![s] = NoStorage]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* `allocate_batch`: p asks for a non-empty batch of storages `B` (a        *)
(* function from fresh storage numbers to their requested bytes) at l,      *)
(* counted together on its deployment's quota and on l's room; refused      *)
(* whole past either.                                                       *)
AllocateBatch(p, l, B) ==
    LET d == Dep(p)
        S == DOMAIN B
        total == SumOf(S, B)
    IN
    /\ Connected(p) /\ Held(p)
    /\ S \subseteq Storages /\ S # {}
    /\ \A s \in S : ~sto[s].on
    /\ NoBatchAdmission \/ Admits(d, l, total, 0)
    /\ NoBatchDeviceAdmission \/ DeviceAdmits(l, total, 0)
    /\ sto' = [s \in Storages |->
                IF s \in S
                THEN [on |-> TRUE, size |-> B[s], loc |-> l, dep |-> d, st |-> "allocating",
                      holder |-> p, origin |-> None]
                ELSE sto[s]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* The allocator created every storage in `DOMAIN B` at the observed size   *)
(* `B[s]` for one connected worker at one location: either all storages of  *)
(* the batch are granted together if their combined observed size fits both *)
(* the quota and the GPU's room, or none are granted here (under            *)
(* `PartialBatchGrant`, an overflowing batch grants a fitting subset and    *)
(* drops the rest, violating `BatchAtomicity`).                             *)
AllocatedBatch(B) ==
    LET S == DOMAIN B
        s0 == CHOOSE s \in S : TRUE
        p == sto[s0].holder
        d == sto[s0].dep
        l == sto[s0].loc
        asked == SumOf(S, [s \in Storages |-> sto[s].size])
        obs == SumOf(S, B)
    IN
    /\ S \subseteq Storages /\ S # {}
    /\ \A s \in S :
          /\ sto[s].on /\ sto[s].st = "allocating" /\ sto[s].holder \in Procs
          /\ sto[s].holder = p /\ sto[s].dep = d /\ sto[s].loc = l
          /\ B[s] >= sto[s].size
    /\ Connected(p)
    /\ \/ /\ BatchStatedAdmission \/ Admits(d, l, obs, asked)
          /\ BatchStatedAdmission \/ NoBatchDeviceAdmission \/ DeviceAdmits(l, obs, asked)
          /\ sto' = [s \in Storages |->
                      IF s \in S THEN [sto[s] EXCEPT !.st = "allocated", !.size = B[s]] ELSE sto[s]]
       \/ /\ PartialBatchGrant
          /\ ~Admits(d, l, obs, asked)
          /\ \E G \in SUBSET S :
                /\ G # {} /\ G # S
                /\ Admits(d, l, SumOf(G, B), asked)
                /\ DeviceAdmits(l, SumOf(G, B), asked)
                /\ sto' = [s \in Storages |->
                            IF s \in G THEN [sto[s] EXCEPT !.st = "allocated", !.size = B[s]]
                            ELSE IF s \in S THEN NoStorage
                            ELSE sto[s]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* A pending batch allocation is freed atomically: its allocator failed,    *)
(* its holder left, or its combined observed size exceeded a quota or room. *)
UnallocateBatch(S) ==
    /\ S \subseteq Storages /\ S # {}
    /\ \A s \in S : sto[s].on /\ sto[s].st = "allocating" /\ sto[s].holder \in Procs
    /\ sto' = [s \in Storages |-> IF s \in S THEN NoStorage ELSE sto[s]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(***************************************************************************)
(* Worker requests on retained tensors.                                    *)
(***************************************************************************)
Visible(p, K) == {id \in K : Exists(id) /\ Sees(p, ten[id])}

(* `retain`: p's epoch retains the tensors of K it sees, for p's scope, and *)
(* releases every other tensor it retains for the scope.                    *)
Retain(p, K) ==
    LET r == Retainer(p)
        listed == Visible(p, K)
    IN
    /\ Connected(p) /\ Held(p)
    /\ Settle([id \in Ids |->
                IF ~Exists(id) THEN NoTensor
                ELSE IF id \in listed THEN [ten[id] EXCEPT !.ret = @ \cup {r}]
                ELSE IF ten[id].ret = {r} THEN NoTensor
                ELSE [ten[id] EXCEPT !.ret = @ \ {r}]])
    /\ UNCHANGED <<dep, hconn, proc, shot, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* A writer that may be shot down for p: it is of a previous claim, its     *)
(* connection closed, or it is an earlier generation of p's scope.          *)
Superseded(w, p) ==
    \/ ~Held(w)
    \/ ~Connected(w)
    \/ Scope(w) = Scope(p) /\ ProcOf[w].gen < ProcOf[p].gen

(* For a write of the tensors `found`, the writers that must be out first;  *)
(* `WriteBlocked` when a writer of the current claim is not superseded.     *)
WriteVictims(p, found) ==
    {w \in {ten[id].writer : id \in {i \in found : ten[i].acc = "x"}} :
        w # None /\ w # p /\ shot[w] # "done"}
WriteBlocked(p, found) == \E w \in WriteVictims(p, found) : ~Superseded(w, p)

(* A get of K to write that must wait: its writers are shot down. Only a    *)
(* write waits; one that waits on a writer whose fence failed is refused.   *)
GetWait(p, K) ==
    LET found == Visible(p, K) IN
    /\ Connected(p) /\ Held(p)
    /\ ~UnfencedWriter
    /\ ~WriteBlocked(p, found)
    /\ WriteVictims(p, found) # {}
    /\ \A q \in WriteVictims(p, found) : shot[q] # "failed"
    /\ shot' = [q \in Procs |-> IF q \in WriteVictims(p, found) /\ shot[q] = "none" THEN "killing" ELSE shot[q]]
    /\ UNCHANGED <<dep, hconn, proc, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* `get` in `mode`: the tensors of K that p sees, mapped and retained for   *)
(* p's scope in its epoch. An exclusive one is refused to a read, taken by  *)
(* a write once its writer is out, and mapped beside its writer by a        *)
(* standby.                                                                 *)
Get(p, K, mode) ==
    LET found == Visible(p, K)
        r == Retainer(p)
    IN
    /\ IF mode = "read" THEN TensorAdmitted(p) ELSE Connected(p) /\ Held(p)
    /\ mode = "read" => \A id \in found : ten[id].acc = "ro"
    /\ mode = "write" => (UnfencedWriter \/ WriteVictims(p, found) = {})
    /\ ten' = [id \in Ids |->
                IF id \notin found THEN ten[id]
                ELSE [ten[id] EXCEPT
                        !.ret = @ \cup {r},
                        !.writer = IF mode = "write" /\ ten[id].acc = "x" THEN p ELSE @,
                        !.wrote = IF mode = "write" /\ ten[id].acc = "x" THEN @ \cup {p} ELSE @,
                        !.standby = IF mode = "standby" /\ ten[id].acc = "x" /\ ten[id].writer # p
                                    THEN @ \cup {p}
                                    ELSE IF mode = "write" /\ ten[id].acc = "x" THEN @ \ {p} ELSE @]]
    /\ UNCHANGED <<dep, hconn, proc, shot, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* `put`: p retains the tensors `puts`, tuples of a key, a location, a      *)
(* storage, an offset and a length, each in an allocation p was granted at  *)
(* that location and has not put yet, within its observed size; the quota  *)
(* counted each allocation when it was made, so a put adds nothing to it.   *)
(* A read-only key already at the location adds p's retainer and keeps its *)
(* copy, unless p does not see the copy there: a copy a discarded epoch    *)
(* published then takes p's storage, and one an epoch held and not        *)
(* published still reads is refused, its retainers left on the storage its *)
(* processes map. An exclusive one, or one of another deployment, is        *)
(* refused. An exclusive tensor lies alone in its storage. The put names   *)
(* the storages N besides its tensors' storages, each an allocation p was  *)
(* granted and has not put yet; an allocation the put names and no tensor  *)
(* lies in afterwards is freed.                                             *)
Put(p, puts, N) ==
    LET d == Dep(p)
        r == Retainer(p)
        idOf(pt) == <<pt[1], pt[2]>>
        replacing(pt) == Exists(idOf(pt)) /\ ~Sees(p, ten[idOf(pt)])
        creating(pt) == ~Exists(idOf(pt))
        fits(pt) ==
            /\ sto[pt[3]].on /\ sto[pt[3]].st = "allocated" /\ sto[pt[3]].holder = p
            /\ sto[pt[3]].dep = d /\ sto[pt[3]].loc = pt[2]
            /\ pt[4] + pt[5] <= sto[pt[3]].size
        \* The code as built: a replacing put brings storage of its own, of the size it states.
        brought(pt) == UnadmittedReplace /\ replacing(pt) /\ ~sto[pt[3]].on
        tens1 == [id \in Ids |->
                    IF \E pt \in puts : idOf(pt) = id
                    THEN LET pt == CHOOSE q \in puts : idOf(q) = id IN
                         IF creating(pt)
                         THEN [on |-> TRUE, acc |-> KeyAccess[pt[1]], ret |-> {r}, pub |-> <<d, proc[p].e>>,
                               writer |-> IF KeyAccess[pt[1]] = "x" THEN p ELSE None, standby |-> {},
                               sto |-> pt[3], wrote |-> IF KeyAccess[pt[1]] = "x" THEN {p} ELSE {},
                               off |-> pt[4], len |-> pt[5]]
                         ELSE IF replacing(pt)
                         THEN [ten[id] EXCEPT !.ret = @ \cup {r}, !.pub = <<d, proc[p].e>>, !.sto = pt[3],
                                              !.off = pt[4], !.len = pt[5]]
                         ELSE [ten[id] EXCEPT !.ret = @ \cup {r}]
                    ELSE ten[id]]
        named(s) == s \in N \/ \E pt \in puts : pt[3] = s
        lies(s) == \E id \in Ids : tens1[id].on /\ tens1[id].sto = s
    IN
    /\ Connected(p) /\ Held(p)
    /\ \A s \in N : sto[s].on /\ sto[s].st = "allocated" /\ sto[s].holder = p /\ sto[s].dep = d
    /\ \A pt \in puts : fits(pt) \/ brought(pt)
    /\ \A pt, q \in puts : idOf(pt) = idOf(q) => pt = q
    /\ \A pt \in puts : Exists(idOf(pt)) => (ten[idOf(pt)].acc = "ro" /\ KeyAccess[pt[1]] = "ro")
    /\ \A pt \in puts : replacing(pt) => (Dropped(ten[idOf(pt)]) \/ HiddenReplace)
    \* A deployment's storage is its own: a key another deployment retains at the
    \* location is neither shared with p nor replaced by it.
    /\ \A pt \in puts : Exists(idOf(pt)) => (ten[idOf(pt)].pub[1] = d \/ ForeignRead)
    /\ \A pt, q \in puts : (pt # q /\ KeyAccess[pt[1]] = "x") => q[3] # pt[3]
    /\ ten' = tens1
    \* The storages the put names are retained from then on, and every retained storage no
    \* tensor lies in is released.
    /\ sto' = [s \in Storages |->
                IF named(s) /\ lies(s)
                THEN IF sto[s].on
                     THEN [sto[s] EXCEPT !.st = "retained", !.holder = None]
                     ELSE LET pt == CHOOSE q \in puts : q[3] = s IN
                          [on |-> TRUE, size |-> pt[4] + pt[5], loc |-> pt[2], dep |-> d,
                           st |-> "retained", holder |-> None, origin |-> None]
                ELSE IF ~named(s) /\ sto[s].on /\ (sto[s].st # "retained" \/ lies(s))
                THEN sto[s]
                ELSE NoStorage]
    /\ UNCHANGED <<dep, hconn, proc, shot, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* `promote`: a standby of the exclusive tensors I it still sees becomes    *)
(* their writer once their writers are out; a live writer of the current    *)
(* claim of another scope keeps one.                                        *)
Promotable(p, I) == \A id \in I : Exists(id) /\ p \in ten[id].standby /\ (Sees(p, ten[id]) \/ BlindPromote)
PromoteVictims(p, I) ==
    {w \in {ten[id].writer : id \in I} : w # None /\ w # p /\ shot[w] # "done"}
PromoteBlocked(p, I) ==
    \E w \in PromoteVictims(p, I) : Held(w) /\ Connected(w) /\ Scope(w) # Scope(p)

(* A promotion that must wait: its writers are shot down; one that waits on  *)
(* a writer whose fence failed is refused.                                  *)
PromoteWait(p, I) ==
    /\ Connected(p) /\ Held(p)
    /\ Promotable(p, I)
    /\ ~UnfencedWriter
    /\ ~PromoteBlocked(p, I)
    /\ PromoteVictims(p, I) # {}
    /\ \A q \in PromoteVictims(p, I) : shot[q] # "failed"
    /\ shot' = [q \in Procs |-> IF q \in PromoteVictims(p, I) /\ shot[q] = "none" THEN "killing" ELSE shot[q]]
    /\ UNCHANGED <<dep, hconn, proc, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

Promote(p, I) ==
    /\ Connected(p) /\ Held(p)
    /\ Promotable(p, I)
    /\ UnfencedWriter \/ PromoteVictims(p, I) = {}
    /\ ten' = [id \in Ids |-> IF id \in I
                              THEN [ten[id] EXCEPT !.writer = p, !.standby = @ \ {p}, !.wrote = @ \cup {p}]
                              ELSE ten[id]]
    /\ UNCHANGED <<dep, hconn, proc, shot, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* `release`: p gives up write access to the copies of the keys C.          *)
ReleaseWrite(p, C) ==
    /\ Connected(p)
    /\ ten' = [id \in Ids |-> IF id[1] \in C /\ Exists(id) /\ ten[id].writer = p
                              THEN [ten[id] EXCEPT !.writer = None, !.wrote = @ \ {p}] ELSE ten[id]]
    /\ UNCHANGED <<dep, hconn, proc, shot, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(***************************************************************************)
(* Weight moves: a head's offload or restore copies storages of read-only  *)
(* tensors its deployment owns into storages created for the move, and the *)
(* copies lie there once a copy ended.                                     *)
(***************************************************************************)
(* Whether storage s of d holds read-only tensors alone: what a move copies. *)
Movable(d, s) ==
    /\ sto[s].on /\ sto[s].st = "retained" /\ sto[s].dep = d
    /\ \A id \in Ids : (Exists(id) /\ ten[id].sto = s) => ten[id].acc = "ro"

(* `offload` and `restore` of head h: each target of `targets`, tuples of a *)
(* fresh storage, its source, its location and the GPU a host copy came     *)
(* from, is created the size of its source, counted on the quotas and the  *)
(* GPUs' rooms at once; a move past a quota or a room is refused.           *)
MoveBegin(h, targets) ==
    LET d == HeadOf[h]
        added(g) == SumOf({x \in targets : x[3] = g}, [x \in targets |-> sto[x[2]].size])
    IN
    /\ IsHead(h)
    /\ \A x \in targets : ~sto[x[1]].on /\ Movable(d, x[2]) /\ sto[x[2]].loc # x[3]
    /\ \A x, y \in targets : x[1] = y[1] => x = y
    /\ \A g \in Gpus : Admits(d, g, added(g), 0)
    /\ NoDeviceAdmission \/ \A g \in Gpus : DeviceAdmits(g, added(g), 0)
    /\ sto' = [s \in Storages |->
                IF \E x \in targets : x[1] = s
                THEN LET x == CHOOSE y \in targets : y[1] = s IN
                     [on |-> TRUE, size |-> sto[x[2]].size, loc |-> x[3], dep |-> d, st |-> "allocating",
                      holder |-> "move", origin |-> x[4]]
                ELSE sto[s]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(* A move's copy of `src` into `tgt`, `observed` bytes long, ended: each    *)
(* copy in `src` is keyed anew by `tgt`'s location and lies in `tgt`; a key *)
(* that has a copy there keeps that copy, which takes over this one's       *)
(* retainers when they read it (`SeenBy`): the copy of an epoch held and    *)
(* not published is that epoch's, and a move that would merge into it      *)
(* fails. `src` is freed, and `tgt` is retained at its observed size, or    *)
(* freed when no copy moved into it.                                        *)
Relocate(src, tgt, observed) ==
    LET d == sto[tgt].dep
        l == sto[tgt].loc
        from == sto[src].loc
        moved(id) == Exists(id) /\ ten[id].sto = src
        there(id) == <<id[1], l>>
        tens1 == [id \in Ids |->
                    IF moved(id) THEN NoTensor
                    ELSE IF id[2] = l /\ moved(<<id[1], from>>)
                         THEN IF Exists(id) THEN [ten[id] EXCEPT !.ret = @ \cup ten[<<id[1], from>>].ret]
                              ELSE [ten[<<id[1], from>>] EXCEPT !.sto = tgt]
                    ELSE ten[id]]
        kept == \E id \in Ids : tens1[id].on /\ tens1[id].sto = tgt
    IN
    /\ sto[tgt].on /\ sto[tgt].st = "allocating" /\ sto[tgt].holder = "move"
    /\ src # tgt
    /\ Movable(d, src)
    /\ from # l
    /\ sto[src].size <= observed
    /\ \A id \in Ids : (moved(id) /\ Exists(there(id))) =>
          ((ten[there(id)].pub[1] = d \/ ForeignMerge) /\ ten[there(id)].acc = "ro")
    /\ \A id \in Ids : (moved(id) /\ Exists(there(id))) => (SeenBy(ten[id], ten[there(id)]) \/ HiddenMerge)
    /\ Admits(d, l, IF kept THEN observed ELSE 0, sto[tgt].size)
    /\ NoDeviceAdmission \/ DeviceAdmits(l, IF kept THEN observed ELSE 0, sto[tgt].size)
    /\ ten' = tens1
    /\ sto' = [s \in Storages |->
                IF s = src THEN NoStorage
                ELSE IF s = tgt
                     THEN IF kept THEN [sto[tgt] EXCEPT !.size = observed, !.st = "retained", !.holder = None]
                          ELSE NoStorage
                ELSE sto[s]]
    /\ UNCHANGED <<dep, hconn, proc, shot, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(***************************************************************************)
(* Sessions: an engine's main process opens its session with its           *)
(* deployment's buffer pool under the claim; its opener closes it, or it   *)
(* closes once the opener's connection closed and the engine's processes   *)
(* are out.                                                                 *)
(***************************************************************************)
(* `open`: head h opens the session of its engine of epoch e and launch     *)
(* generation g, stating the claim token c.                                 *)
OpenSession(h, e, g, c) ==
    LET d == HeadOf[h]
        k == <<d, e, g>>
    IN
    /\ hconn[h]
    /\ UnclaimedSession \/ (c > 0 /\ c = dep[d].claim /\ e \in dep[d].epochs)
    /\ ~sess[k].on
    /\ sess' = [sess EXCEPT ![k] = [on |-> TRUE, opener |-> h, closing |-> FALSE, c |-> c]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>

(* `close` by the session's opener.                                         *)
CloseSession(h, k) ==
    /\ sess[k].on /\ sess[k].opener = h /\ ~sess[k].closing
    /\ sess' = [sess EXCEPT ![k].closing = TRUE]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>

(* A session closed, or its buffer pool refused to open it.                 *)
SessionEnd(k) ==
    /\ sess[k].on
    /\ sess' = [sess EXCEPT ![k] = NoSession]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>

(***************************************************************************)
(* Pruning: the server forgets processes and heads nothing refers to any   *)
(* more, so what it holds stays bounded by what serves. A forgotten         *)
(* process never starts again: its connection's number is not reused.      *)
(***************************************************************************)
ForgettableProc(p) ==
    /\ proc[p].st = "closed"
    /\ shot[p] # "killing"
    /\ \A id \in Ids : Exists(id) => ~Refers(ten[id], p)
    /\ \A t \in Tasks : task[t].owner # p

ForgettableHead(h) ==
    /\ ~hconn[h]
    /\ \A d \in Deployments : dep[d].head # h
    /\ \A k \in Sessions : ~(sess[k].on /\ sess[k].opener = h)
    /\ \A t \in Tasks : task[t].owner # h

(* The heads forgotten leave no state of the model: a head is its           *)
(* connection, closed already.                                              *)
Prune(P, Hs) ==
    /\ \A p \in P : ForgettableProc(p)
    /\ \A h \in Hs : ForgettableHead(h)
    /\ proc' = [q \in Procs |-> IF q \in P THEN [proc[q] EXCEPT !.st = "gone"] ELSE proc[q]]
    /\ UNCHANGED <<dep, hconn, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>

(***************************************************************************)
(* Reservations.                                                           *)
(***************************************************************************)
(* The reservations `old` of one process once it reserves on g the bytes R  *)
(* names of each item (pairs of an item and bytes, 0 for none).             *)
Reserved(old, g, R) ==
    [x \in Slots |-> IF x[1] = g /\ \E y \in R : y[1] = x[2] THEN (CHOOSE y \in R : y[1] = x[2])[2] ELSE old[x]]

(* `reserve` of a worker: p states its epoch's limit `lim` on g (0: none)  *)
(* and reserves on g the bytes R names, taking each item over from a lost  *)
(* process of its scope and epoch; refused whole when its quota would      *)
(* overrun, or g's room would not hold what the server counts on g.         *)
Reserve(p, g, lim, R) ==
    LET d == Dep(p)
        key == Retainer(p)
        limits1 == IF lim = 0 THEN limits ELSE [limits EXCEPT ![<<d, g, proc[p].e>>] = lim]
        res1 == [res EXCEPT ![p] = Reserved(@, g, R)]
        lost1 == [lost EXCEPT ![key] = [x \in Slots |-> IF x[1] = g /\ \E y \in R : y[1] = x[2] THEN 0 ELSE @[x]]]
        stated1 == Stated(d, g, limits1)
    IN
    /\ Admitted(p)
    /\ \A y \in R : y[1] \in WorkerItems
    /\ stated1 # {} => ~Overrun(Usage(d, g), UsageOf(d, g, res1, lost1, ts.res), Min(stated1))
    /\ NoDeviceAdmission \/ DeviceHolds(g, res1, lost1, ts.res)
    /\ NoOutsideLimitAdmission \/ OutsideHolds(d, g, res1, lost1)
    /\ limits' = limits1
    /\ res' = res1
    /\ lost' = lost1
    /\ wonly' = IF \E y \in R : y[2] > 0 THEN wonly \ {<<d, proc[p].e>>} ELSE wonly
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, outsideLimits, sess, ts, task, rs, room>>

(***************************************************************************)
(* The Transfer Server: its process, its reservations and its tasks.       *)
(***************************************************************************)
(* The server starts a Transfer Server, which connects.                     *)
TsStart ==
    /\ ts.st = "down" /\ ~ts.conn
    /\ ts.starts < MaxTsStarts
    /\ ts' = [st |-> "up", conn |-> TRUE, alive |-> TRUE, res |-> [x \in Slots |-> 0], starts |-> ts.starts + 1]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, task, rs, room>>

(* The Transfer Server reserves on g the bytes R names, in every quota of g *)
(* and once in g's room.                                                    *)
TsReserve(g, R) ==
    LET res1 == Reserved(ts.res, g, R) IN
    /\ ts.conn
    /\ \A y \in R : y[1] \in TransferItems
    /\ \A d \in Deployments : HasLimit(d, g) => ~Overrun(Usage(d, g), UsageOf(d, g, res, lost, res1), Limit(d, g))
    /\ NoDeviceAdmission \/ DeviceHolds(g, res, lost, res1)
    /\ ts' = [ts EXCEPT !.res = res1]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, task, rs, room>>

(* The Transfer Server's process ends: its copies stop.                    *)
TsDie ==
    /\ ts.alive
    /\ ts' = [ts EXCEPT !.alive = FALSE]
    /\ task' = [t \in Tasks |-> [task[t] EXCEPT !.inflight = FALSE]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, rs, room>>

(* The server sees the Transfer Server's connection close: its             *)
(* reservations end, the server ends its process, and every task it ran    *)
(* fails once that process exited (`lost`), at once under `EarlyEnd`; a     *)
(* process the server reaped already is gone (`reaped`).                    *)
TsClose ==
    /\ ts.conn
    /\ ts' = [ts EXCEPT !.conn = FALSE, !.res = [x \in Slots |-> 0]]
    /\ task' = [t \in Tasks |-> IF task[t].st = "run"
                                THEN [task[t] EXCEPT !.st = IF EarlyEnd THEN "done" ELSE "lost",
                                                     !.reaped = ts.st = "down"]
                                ELSE task[t]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, rs, room>>

(* The server reaps the Transfer Server's process, and its lost tasks end.  *)
TsReap ==
    /\ ts.st = "up" /\ ~ts.alive
    /\ ts' = [ts EXCEPT !.st = "down"]
    /\ task' = [t \in Tasks |-> IF task[t].st = "lost" THEN [task[t] EXCEPT !.st = "done"] ELSE task[t]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, rs, room>>

(* The tasks a connection's close found after its process was reaped end.  *)
TsSettle ==
    /\ \E t \in Tasks : task[t].st = "lost" /\ task[t].reaped
    /\ task' = [t \in Tasks |-> IF task[t].st = "lost" /\ task[t].reaped THEN [task[t] EXCEPT !.st = "done"] ELSE task[t]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, rs, room>>

(* The deployment of a client: a worker's, or the one a head serves.         *)
DepOf(c) == IF c \in Procs THEN Dep(c) ELSE HeadOf[c]

(* The tensors client c's task may name: those its deployment retains.      *)
Regions(c) == {id \in Ids : RetainedBy(id, DepOf(c))}

(* `submit`: client c's task t copies from the tensors `srcs` into the      *)
(* tensors `dsts`, all retained by c's deployment and none of `dsts`        *)
(* read-only, at priority `prio`; a deadline cancels it when due. A worker  *)
(* submits under its claim; a head submits for its deployment.              *)
Submit(c, t, srcs, dsts, prio, dl) ==
    /\ IF c \in Procs THEN Admitted(c) ELSE hconn[c]
    /\ ts.conn
    /\ task[t].st = "free"
    /\ srcs \cup dsts \subseteq Regions(c)
    /\ \A id \in dsts : ten[id].acc = "x"
    /\ task' = [task EXCEPT ![t] = [st |-> "run", owner |-> c, prio |-> prio, regions |-> srcs \cup dsts,
                                    cancel |-> FALSE, deadline |-> dl, left |-> Chunks, inflight |-> FALSE,
                                    reaped |-> FALSE, dkey |-> None, dsto |-> 0, dst |-> "none"]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, rs, room>>

(* `cancel` of t by a client of its owner's deployment, and a deadline that *)
(* falls due.                                                               *)
Cancel(c, t) ==
    /\ IF c \in Procs THEN Admitted(c) ELSE hconn[c]
    /\ task[t].st \in {"run", "lost"} /\ ~task[t].cancel
    /\ DepOf(task[t].owner) = DepOf(c)
    /\ task' = [task EXCEPT ![t].cancel = TRUE]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, rs, room>>

Expire(t) ==
    /\ task[t].st = "run" /\ task[t].deadline /\ ~task[t].cancel
    /\ task' = [task EXCEPT ![t].cancel = TRUE]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, rs, room>>

(* A task the running Transfer Server process holds: one it runs, or one    *)
(* whose connection closed while that process, not yet reaped, may copy.   *)
Copying(t) == task[t].st = "run" \/ (task[t].st = "lost" /\ ~task[t].reaped)

(* Pieces queued: a task the Transfer Server holds with chunks to copy.     *)
Queued(t) == Copying(t) /\ ~task[t].cancel /\ task[t].left > 0

(* The Transfer Server takes a chunk of t, of the highest priority queued.  *)
StartChunk(t) ==
    /\ ts.alive
    /\ Queued(t) /\ ~task[t].inflight
    /\ PriorityBlind \/ \A u \in Tasks : Queued(u) => task[u].prio <= task[t].prio
    /\ task' = [task EXCEPT ![t].inflight = TRUE]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, rs, room>>

(* The host sees the chunk complete.                                        *)
EndChunk(t) ==
    /\ ts.alive
    /\ task[t].inflight
    /\ task' = [task EXCEPT ![t].inflight = FALSE, ![t].left = @ - 1]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, rs, room>>

(* The Transfer Server reports t's end once no chunk of it is in flight:    *)
(* complete when every chunk was copied, else cancelled or failed; the      *)
(* server relays it to the task's owner.                                    *)
TsReport(t) ==
    /\ ts.conn /\ ts.alive
    /\ task[t].st = "run" /\ ~task[t].inflight
    /\ task' = [task EXCEPT ![t].st = "done"]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, rs, room>>

(***************************************************************************)
(* Derived storage: a worker has the server create a storage for a         *)
(* read-only key at a location and fill it by a Transfer Server task from  *)
(* tensors its epoch retains (a weight resharded from another epoch's      *)
(* copies). The key is put, read-only, with the worker's retainer, only    *)
(* when the task copied every chunk; a task that ended otherwise, a        *)
(* worker that left or lost its claim, or a source its epoch stopped       *)
(* retaining frees the storage and publishes nothing.                      *)
(***************************************************************************)
(* `derive`: p's task t fills storage s, `bytes` long at l, counted on the  *)
(* quota at once, from the read-only tensors `srcs` p's scope and epoch     *)
(* retains (a get before), for the read-only key k, which no copy at l      *)
(* holds yet; refused past the quota or past l's room. A task whose copies *)
(* read another host's storage alone names no source here (`srcs` empty):  *)
(* that host's server answers for its bytes, and the task's end decides    *)
(* the derivation.                                                         *)
(* The sources a derivation names: one tensor of this host, or none, when  *)
(* its copies read another host's storage alone.                           *)
SourceSets == {{src} : src \in Ids} \cup {{}}

Derive(p, t, k, l, s, bytes, srcs, prio) ==
    LET d == Dep(p)
        id == <<k, l>>
    IN
    /\ Connected(p) /\ Held(p)
    /\ ts.conn
    /\ task[t].st = "free"
    /\ KeyAccess[k] = "ro"
    /\ ~Exists(id)
    /\ ~sto[s].on
    /\ \A src \in srcs : Exists(src) /\ ten[src].acc = "ro" /\ Retainer(p) \in ten[src].ret
    /\ Admits(d, l, bytes, 0)
    /\ NoDeviceAdmission \/ DeviceAdmits(l, bytes, 0)
    /\ task' = [task EXCEPT ![t] = [st |-> "run", owner |-> p, prio |-> prio, regions |-> srcs,
                                    cancel |-> FALSE, deadline |-> FALSE, left |-> Chunks, inflight |-> FALSE,
                                    reaped |-> FALSE, dkey |-> k, dsto |-> s, dst |-> "copying"]]
    /\ IF EarlyPublish
       \* The hazard: the key is readable while the task copies.
       THEN /\ sto' = [sto EXCEPT ![s] = [on |-> TRUE, size |-> bytes, loc |-> l, dep |-> d, st |-> "retained",
                                          holder |-> None, origin |-> None]]
            /\ ten' = [ten EXCEPT ![id] = [on |-> TRUE, acc |-> "ro", ret |-> {Retainer(p)}, pub |-> <<d, proc[p].e>>,
                                           writer |-> None, standby |-> {}, sto |-> s, wrote |-> {},
                                           off |-> 0, len |-> bytes]]
       ELSE /\ sto' = [sto EXCEPT ![s] = [on |-> TRUE, size |-> bytes, loc |-> l, dep |-> d, st |-> "allocating",
                                          holder |-> "derive", origin |-> None]]
            /\ UNCHANGED ten
    /\ UNCHANGED <<dep, hconn, proc, shot, limits, outsideLimits, res, lost, wonly, sess, ts, rs, room>>

(* Whether derivation t publishes when it ends, its storage `observed`      *)
(* bytes long: its task copied every chunk and was not cancelled, its       *)
(* worker still reaches its deployment's tensors and its epoch still        *)
(* retains every source, the key has no copy at the location, and the quota *)
(* and the location's room admit the observed size.                         *)
DeriveOK(t, observed) ==
    LET p == task[t].owner
        s == task[t].dsto
    IN
    /\ task[t].st = "done" /\ task[t].left = 0 /\ ~task[t].cancel
    /\ Connected(p) /\ Held(p)
    /\ \A src \in task[t].regions : Exists(src) /\ Retainer(p) \in ten[src].ret
    /\ ~Exists(<<task[t].dkey, sto[s].loc>>)
    /\ Admits(sto[s].dep, sto[s].loc, observed, sto[s].size)
    /\ NoDeviceAdmission \/ DeviceAdmits(sto[s].loc, observed, sto[s].size)

(* Derivation t ends once its task ended (or a restart in place orphaned   *)
(* it): its key is put, read-only, in its storage at the observed size     *)
(* with its worker's retainer, or its storage is freed.                    *)
DeriveEnd(t, observed) ==
    LET p == task[t].owner
        s == task[t].dsto
        id == <<task[t].dkey, sto[s].loc>>
        ok == DeriveOK(t, observed)
    IN
    /\ task[t].dst = "copying"
    /\ task[t].st \in {"done", "orphan"}
    /\ sto[s].size <= observed
    /\ ten' = IF ok
              THEN [ten EXCEPT ![id] = [on |-> TRUE, acc |-> "ro", ret |-> {Retainer(p)},
                                       pub |-> <<Dep(p), proc[p].e>>, writer |-> None, standby |-> {},
                                       sto |-> s, wrote |-> {}, off |-> 0, len |-> sto[s].size]]
              ELSE ten
    /\ sto' = IF ok
              THEN [sto EXCEPT ![s] = [@ EXCEPT !.size = observed, !.st = "retained", !.holder = None]]
              ELSE [sto EXCEPT ![s] = NoStorage]
    /\ task' = [task EXCEPT ![t].dst = IF ok THEN "published" ELSE "failed", ![t].dsto = 0]
    /\ UNCHANGED <<dep, hconn, proc, shot, limits, outsideLimits, res, lost, wonly, sess, ts, rs, room>>

(***************************************************************************)
(* The rooms: the server finds what each GPU holds free at its start, once  *)
(* (`calibrate`), and counts every byte it grants there within it from     *)
(* then on; a restart in place hands the rooms over.                       *)
(***************************************************************************)
(* `calibrate`: g's room is `bytes`, refused for a GPU calibrated already  *)
(* and for a room that would not hold what the server counts on g.          *)
Calibrate(g, bytes) ==
    /\ ~room[g].on
    /\ DeviceUsage(g) <= bytes
    /\ room' = [room EXCEPT ![g] = [on |-> TRUE, bytes |-> bytes]]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs>>

(* `set_outside_limit`: set deployment d's outside-quota cap on GPU g to    *)
(* `bytes` (0 clears the cap), refused when the cap would not hold what d   *)
(* already reserves outside its quota on g.                                 *)
SetOutsideLimit(d, g, bytes) ==
    /\ bytes > 0 => OutsideUsage(d, g) <= bytes
    /\ outsideLimits' = [outsideLimits EXCEPT ![<<d, g>>] = bytes]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, sess, ts, task, rs, room>>

(***************************************************************************)
(* Restart in place.                                                       *)
(***************************************************************************)
BeginRestart ==
    /\ rs.st = "none" /\ rs.n < MaxRestarts
    /\ rs' = [rs EXCEPT !.st = "pending"]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, room>>

(* The successor speaks the versions in use.                                *)
Agree ==
    /\ rs.st = "pending"
    /\ rs' = [rs EXCEPT !.st = "agreed"]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, room>>

GiveUp ==
    /\ rs.st \in {"pending", "agreed"}
    /\ rs' = [rs EXCEPT !.st = "none", !.n = @ + 1]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, room>>

(* Nothing in flight: no shoot-down runs, the Transfer Server runs no task *)
(* and no derivation waits for its end (its key and sources are the        *)
(* server's alone, which no image carries).                                 *)
Quiet ==
    /\ \A p \in Procs : shot[p] # "killing"
    /\ BusyHandover \/ \A t \in Tasks : task[t].st \in {"free", "done"}
    /\ \A t \in Tasks : task[t].dst # "copying"

(* The handover: the server stops its Transfer Server and passes            *)
(* everything else to its successor (`DeviceStorage::image`, `restore`),    *)
(* which starts its own.                                                    *)
Handover ==
    /\ rs.st = "agreed"
    /\ Quiet
    /\ ts' = [ts EXCEPT !.st = "down", !.conn = FALSE, !.alive = FALSE,
                        !.res = IF KeptChildReservation THEN @ ELSE [x \in Slots |-> 0]]
    \* A task in flight would be carried by no one: its owner never learns its end.
    /\ task' = [t \in Tasks |-> [task[t] EXCEPT !.inflight = FALSE,
                                  !.st = IF @ \in {"run", "lost"} THEN "orphan" ELSE @]]
    /\ rs' = [st |-> "none", n |-> rs.n + 1, handed |-> rs.handed + 1]
    /\ UNCHANGED carried

(***************************************************************************)
(* The specification. The configurations take one storage per allocation, *)
(* the first free number, puts of the keys of a set into one allocation    *)
(* (each at its `KeyOffset`, one byte long), moves of one storage,         *)
(* derivations from one source, and one item per reservation; the trace   *)
(* checker (`StorageTrace`) takes each action with the arguments the       *)
(* server recorded.                                                         *)
(***************************************************************************)
FreeStorage == CHOOSE s \in Storages : ~sto[s].on

Next ==
    \/ \E h \in Heads :
        \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
        \/ \E t \in Heads : HeadMove(h, t)
        \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
              e \notin R /\ Claim(h, cl, S, e, R)
        \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
        \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
        \/ \E src \in Storages, l \in Locs :
              (\E s \in Storages : ~sto[s].on)
              /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
        \/ \E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c)
        \/ \E k \in Sessions : CloseSession(h, k)
    \/ \E p \in Procs :
        \/ \E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c)
        \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
        \/ "fail" \in Env /\ ShootFail(p)
        \/ "prune" \in Env /\ Prune({p}, {})
        \/ \E l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b)
        \/ "batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
              s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
        \/ \E K \in SUBSET Ids :
              \/ Retain(p, K) \/ GetWait(p, K)
              \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode)
        \/ \E I \in SUBSET Ids : I # {} /\ (PromoteWait(p, I) \/ Promote(p, I))
        \* A put names the storage its tensors lie in; with no tensor it frees that storage.
        \/ \E s \in Storages, C \in SUBSET Keys :
              sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
        \/ UnadmittedReplace /\ \E s \in Storages, k \in Keys, l \in Locs, b \in Sizes :
              ~sto[s].on /\ Put(p, {<<k, l, s, 0, b>>}, {})
        \/ \E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k})
        \/ \E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
              Reserve(p, g, lim, {<<i, b>>})
        \/ \E t \in Tasks :
              \/ Cancel(p, t)
              \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
              \/ "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                    (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
    \* An allocator makes an allocation at least the size asked.
    \/ \E s \in Storages :
          \/ "unallocate" \in Env /\ Unallocate(s)
          \/ \E b \in Sizes : b >= sto[s].size /\ Allocated(s, b)
    \/ "batch" \in Env /\ \E s1, s2 \in Storages :
          s1 < s2 /\
          ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
            \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
    \/ \E src, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)
    \/ \E k \in Sessions : SessionEnd(k)
    \/ TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
    \/ \E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>})
    \/ \E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t)
    \/ \E t \in Tasks, b \in Sizes : DeriveEnd(t, b)
    \/ \E g \in Gpus, b \in DeviceRooms : Calibrate(g, b)
    \/ OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b)
    \/ BeginRestart \/ Agree \/ GiveUp \/ Handover

Spec == Init /\ [][Next]_vars

(* Fairness of the server, its Transfer Server and the processes it ends:   *)
(* every task's chunks are copied and reported, a Transfer Server whose     *)
(* connection closed is ended and reaped, a process shot down dies and its  *)
(* shoot-down finishes.                                                     *)
Fairness ==
    /\ \A t \in Tasks : WF_vars(StartChunk(t)) /\ WF_vars(EndChunk(t)) /\ WF_vars(TsReport(t))
    /\ WF_vars(TsReap) /\ WF_vars(TsSettle) /\ WF_vars(TsClose /\ ~ts.alive) /\ WF_vars(TsDie /\ ~ts.conn)
    /\ \A p \in Procs : WF_vars(Kill(p)) /\ WF_vars(ShootDone(p))
FairSpec == Spec /\ Fairness
=============================================================================
