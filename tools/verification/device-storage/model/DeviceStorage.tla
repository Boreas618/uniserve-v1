---------------------------- MODULE DeviceStorage ----------------------------
(***************************************************************************)
(* The design model of the Storage Server's device storage and of its      *)
(* Transfer Server (`specs/storage.md`, `crates/storage-server`): claims    *)
(* of a deployment by its heads, the scopes and epochs that retain         *)
(* tensors, the epochs a head claims, publishes and retires, read-only and *)
(* exclusive tensors in their storages with their writer and standbys, the *)
(* shoot-down of the processes a claim or a writer supersedes, the GPUs'   *)
(* quotas with what the processes reserve and what a lost process leaves   *)
(* for its relaunch, the Transfer Server's tasks with their priorities,    *)
(* cancellations and deadlines, the Transfer Server's loss, and the        *)
(* restart in place that hands everything to a successor.                  *)
(*                                                                         *)
(* The server's state is what `Server` holds (`crates/storage-server/src/  *)
(* lib.rs`): `dep` its `deployments`, `ten` its `tensors`, `sto` its        *)
(* `storages`, `shot` its `shootdowns`, `limits`, `res`, `lost` and `wonly` *)
(* its `quotas`, `ts` its Transfer Server, `task` its `transfers.tasks`,    *)
(* `rs` its `restart`. The environment is the heads and the worker          *)
(* processes (`hconn`, `proc`), which connect, end, die and send requests  *)
(* in any order, and the Transfer Server's process, which copies chunks of *)
(* its tasks by priority and may die or lose its connection at any step.   *)
(* A worker process is one connection of a worker: the server knows a      *)
(* process by the pidfd of its connection.                                 *)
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
    Heads,        \* the heads (a daemon's connection) that may claim a deployment
    HeadOf,       \* [Heads -> Deployments]
    Procs,        \* worker processes, each connected once
    ProcOf,       \* [Procs -> [d: Deployments, s: Scopes, gen: Nat]]: a process's identity
    Scopes,       \* the scopes processes and claims name
    Epochs,       \* epoch numbers; a new head's epochs may take an earlier head's numbers
    Claimants,    \* who claims on an epoch's behalf: the engine's heads, the updater
    Keys,         \* tensor keys
    KeyAccess,    \* [Keys -> {"ro", "x"}]: read-only or exclusive
    Locs,         \* the locations a storage may lie at
    Gpus,         \* the locations that are GPUs, whose storage the quotas count
    Storages,     \* storage numbers
    Sizes,        \* the bytes a put's storage may have
    Items,        \* what a process reserves: a graph pool, process storage, staging, a context
    WorkerItems,  \* the items a worker reserves
    TransferItems, \* the items the Transfer Server reserves
    Limits,       \* the limits a worker may state for its epoch on a GPU
    Bytes,        \* the bytes a process may reserve of an item on a GPU
    Tasks,        \* the Transfer Server's task numbers
    Priorities,   \* task priorities as numbers, a larger one copied first
    Chunks,       \* the chunks each task copies
    MaxClaims,    \* the claims a deployment's heads may make anew (a bound)
    MaxRestarts,  \* the restarts in place (a bound)
    MaxTsStarts,  \* the Transfer Server processes the server starts (a bound)
    Hazards       \* the hazards switched on

None == "none"
Ids == Keys \X Locs
Slots == Gpus \X Items

(* The entry of a key at a location that holds no tensor, of a storage      *)
(* number that holds no storage, and of a task number not in use.           *)
NoTensor == [on |-> FALSE, acc |-> "ro", ret |-> {}, pub |-> <<None, 0>>, writer |-> None,
             standby |-> {}, sto |-> None, wrote |-> {}]
NoStorage == [on |-> FALSE, size |-> 0, loc |-> None]
NoTask == [st |-> "free", owner |-> None, prio |-> 0, regions |-> {}, cancel |-> FALSE,
           deadline |-> FALSE, left |-> 0, inflight |-> FALSE, reaped |-> FALSE]

(***************************************************************************)
(* Hazards. The first eight are the code as it was built; the model found  *)
(* each of them wrong (`log.md`, entries 1 and 2). The others take a guard *)
(* of the design away.                                                     *)
(***************************************************************************)
H(name) == name \in Hazards

\* A Transfer Server whose connection closed has its tasks ended at once, while
\* its process may still copy.
EarlyEnd == H("EarlyEnd")
\* A worker may state a limit below its quota's usage, which then exceeds it.
ShrinkingLimit == H("ShrinkingLimit")
\* A put that takes the place of a tensor its caller does not see is not admitted.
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
\* A new device storage is retained without admission against the quota.
NoAdmission == H("NoAdmission")
\* A write takes over an exclusive tensor without shooting its writer down.
UnfencedWriter == H("UnfencedWriter")
\* The Transfer Server copies a chunk of any task, whatever its priority.
PriorityBlind == H("PriorityBlind")
\* An epoch on trial's tensors are seen by every epoch.
TrialVisible == H("TrialVisible")
\* A restart in place hands over while a task runs, which no one then ends.
BusyHandover == H("BusyHandover")

VARIABLES
    dep,     \* [Deployments -> [claim, head, epochs, pub, disc, named]]
    hconn,   \* [Heads -> BOOLEAN]: the head's connection is open
    proc,    \* [Procs -> [st, e, c, alive]]: a worker process
    shot,    \* [Procs -> {"none", "killing", "done"}]: the server's shoot-down of it
    ten,     \* [Ids -> tensor record]: `NoTensor` where none lies
    sto,     \* [Storages -> storage record]: `NoStorage` where none is held
    limits,  \* [Deployments \X Gpus \X Epochs -> Nat]: a stated limit, 0 for none
    res,     \* [Procs -> [Slots -> Nat]]: what a connected process reserves
    lost,    \* [Deployments \X Scopes \X Epochs -> [Slots -> Nat]]: kept for a relaunch
    wonly,   \* SUBSET (Deployments \X Epochs): epochs kept as their weights alone
    ts,      \* the Transfer Server: [st, conn, alive, res, starts]
    task,    \* [Tasks -> task record]: `NoTask` for a number not in use
    rs,      \* the restart in place: [st, n]
    step     \* what the last step granted or retired, and its chunk (for the properties)

vars == <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, task, rs, step>>

(* What a restart in place hands over: the server's state, and the clients' *)
(* connections, which it passes on.                                         *)
carried == <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly>>

Dep(p) == ProcOf[p].d
Scope(p) == ProcOf[p].s
Retainer(p) == <<Dep(p), Scope(p), proc[p].e>>
NoStep == [kind |-> "other"]

(***************************************************************************)
(* Sums and maxima.                                                        *)
(***************************************************************************)
RECURSIVE SumOf(_, _)
SumOf(S, f) == IF S = {} THEN 0 ELSE LET x == CHOOSE x \in S : TRUE IN f[x] + SumOf(S \ {x}, f)
Max(S) == IF S = {} THEN 0 ELSE CHOOSE m \in S : \A n \in S : n <= m
Min(S) == CHOOSE m \in S : \A n \in S : m <= n

(***************************************************************************)
(* The server's view.                                                      *)
(***************************************************************************)
Connected(p) == proc[p].st = "connected"
Current(p) == proc[p].c = dep[Dep(p)].claim /\ proc[p].c > 0
(* A process of the current claim, of an epoch its deployment holds: only   *)
(* such a process reaches the deployment's tensors (`current` in the code). *)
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

Exists(id) == ten[id].on
RetainedBy(id, d) == Exists(id) /\ \E r \in ten[id].ret : r[1] = d

(* A quota: per deployment and GPU, each storage a tensor of the deployment *)
(* lies in once, each scope and epoch's largest reservation of each item    *)
(* (its processes' and what a lost one left), and the Transfer Server's     *)
(* reservations.                                                            *)
StoragesOf(d, g) ==
    {s \in Storages : sto[s].on /\ sto[s].loc = g /\
        \E id \in Ids : ten[id].on /\ ten[id].sto = s /\ \E r \in ten[id].ret : r[1] = d}
WorkerRes(d, s, e, x, res1, lost1) ==
    Max({res1[q][x] : q \in {y \in Procs : Connected(y) /\ Dep(y) = d /\ Scope(y) = s /\ proc[y].e = e}}
        \cup {lost1[<<d, s, e>>][x]})
UsageOf(d, g, res1, lost1, tsres) ==
    SumOf(StoragesOf(d, g), [s \in Storages |-> sto[s].size])
    + SumOf(Scopes \X Epochs \X Items,
            [y \in Scopes \X Epochs \X Items |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res1, lost1)])
    + SumOf(Items, [i \in Items |-> tsres[<<g, i>>]])
Usage(d, g) == UsageOf(d, g, res, lost, ts.res)
Stated(d, g, lims) == {lims[<<d, g, e>>] : e \in Epochs} \ {0}
HasLimit(d, g) == Stated(d, g, limits) # {}
Limit(d, g) == Min(Stated(d, g, limits))
Fits(d, g) == HasLimit(d, g) => Usage(d, g) <= Limit(d, g)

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
    /\ res = [p \in Procs |-> [x \in Slots |-> 0]]
    /\ lost = [x \in Deployments \X Scopes \X Epochs |-> [y \in Slots |-> 0]]
    /\ wonly = {}
    /\ ts = [st |-> "down", conn |-> FALSE, alive |-> FALSE, res |-> [x \in Slots |-> 0], starts |-> 0]
    /\ task = [t \in Tasks |-> NoTask]
    /\ rs = [st |-> "none", n |-> 0]
    /\ step = NoStep

(***************************************************************************)
(* Retention: the tensors left with no retainer are released, and with     *)
(* them the storages no tensor lies in.                                    *)
(***************************************************************************)
(* `ten` once every retainer `Gone(id, r)` names leaves its tensor.        *)
Drop(Gone(_, _)) ==
    [id \in Ids |->
        IF ~Exists(id) THEN NoTensor
        ELSE LET kept == {r \in ten[id].ret : ~Gone(id, r)}
             IN IF kept = {} THEN NoTensor ELSE [ten[id] EXCEPT !.ret = kept]]

(* The tensors become `tens`, and the storages none of them lies in are     *)
(* released.                                                                *)
Settle(tens) ==
    /\ ten' = tens
    /\ sto' = [s \in Storages |-> IF \E id \in Ids : tens[id].on /\ tens[id].sto = s THEN sto[s] ELSE NoStorage]

(***************************************************************************)
(* The heads: connect, claim, unclaim, publish, keep weights, disconnect.  *)
(***************************************************************************)
HeadConnect(h) ==
    /\ ~hconn[h]
    /\ hconn' = [hconn EXCEPT ![h] = TRUE]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, proc, shot, ten, sto, limits, res, lost, wonly, ts, task, rs>>

(* The head's connection closes: the deployment keeps its claim, with no   *)
(* head, until another head claims it; the head's tasks are cancelled.      *)
HeadDisconnect(h) ==
    /\ hconn[h]
    /\ hconn' = [hconn EXCEPT ![h] = FALSE]
    /\ dep' = [dep EXCEPT ![HeadOf[h]].head = IF @ = h THEN None ELSE @]
    /\ task' = [t \in Tasks |-> IF task[t].owner = h /\ task[t].st \in {"run", "lost"}
                                THEN [task[t] EXCEPT !.cancel = TRUE] ELSE task[t]]
    /\ step' = NoStep
    /\ UNCHANGED <<proc, shot, ten, sto, limits, res, lost, wonly, ts, rs>>

Holders(d) ==
    {p \in Procs : Dep(p) = d /\ \E id \in Ids : Exists(id) /\ (ten[id].writer = p \/ p \in ten[id].standby)}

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

(* A claim waits while victims are out of reach: each is shot down.        *)
ClaimWait(h) ==
    LET d == HeadOf[h] IN
    /\ Claimable(h)
    /\ dep[d].head # h
    /\ ClaimVictims(d) # {}
    /\ shot' = [p \in Procs |-> IF p \in ClaimVictims(d) /\ shot[p] = "none" THEN "killing" ELSE shot[p]]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, ten, sto, limits, res, lost, wonly, ts, task, rs>>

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
    /\ step' = [kind |-> "claim", d |-> d, retired |-> retired]
    /\ UNCHANGED <<hconn, proc, shot, res, ts, task, rs>>

IsHead(h) == hconn[h] /\ dep[HeadOf[h]].head = h

(* `unclaim`: every claimant of e stops naming the scopes S, and e's        *)
(* retention of them ends.                                                  *)
Unclaim(h, e, S) ==
    LET d == HeadOf[h] IN
    /\ IsHead(h)
    /\ dep' = [dep EXCEPT ![d].named[e] = IF e \in dep[d].epochs THEN [c \in Claimants |-> @[c] \ S] ELSE @]
    /\ Settle(Drop(LAMBDA id, r : r[1] = d /\ r[3] = e /\ r[2] \in S))
    /\ step' = NoStep
    /\ UNCHANGED <<hconn, proc, shot, limits, res, lost, wonly, ts, task, rs>>

(* `publish`: the committed epochs E become readable by every epoch.        *)
Publish(h, E) ==
    LET d == HeadOf[h] IN
    /\ IsHead(h)
    /\ E \subseteq dep[d].epochs
    /\ dep' = [dep EXCEPT ![d].pub = @ \cup E]
    /\ step' = NoStep
    /\ UNCHANGED <<hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, task, rs>>

(* `keep_weights`: the epochs E keep their read-only tensors and the        *)
(* exclusive ones of the keys C alone; what their stopped processes         *)
(* reserved ends with them.                                                 *)
KeepWeights(h, E, C) ==
    LET d == HeadOf[h] IN
    /\ IsHead(h)
    /\ Settle(Drop(LAMBDA id, r : r[1] = d /\ r[3] \in E /\ ten[id].acc = "x" /\ id[1] \notin C))
    /\ lost' = [x \in DOMAIN lost |-> IF x[1] = d /\ x[3] \in E THEN [y \in Slots |-> 0] ELSE lost[x]]
    /\ wonly' = wonly \cup ({d} \X E)
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, limits, res, ts, task, rs>>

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
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, shot, ten, sto, limits, res, lost, wonly, ts, task, rs>>

Connect(p) ==
    /\ proc[p].st = "launched" /\ proc[p].alive
    /\ proc' = [proc EXCEPT ![p].st = "connected"]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, shot, ten, sto, limits, res, lost, wonly, ts, task, rs>>

Die(p) ==
    /\ proc[p].alive
    /\ proc' = [proc EXCEPT ![p].alive = FALSE]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, shot, ten, sto, limits, res, lost, wonly, ts, task, rs>>

(* The server sees p's connection close (`disconnect`): what p reserved and *)
(* no other process of its scope and epoch reserves is kept for its        *)
(* relaunch while its epoch is claimed and not kept as its weights; the     *)
(* tasks it submitted are cancelled. A process that ends in order reserves  *)
(* nothing first.                                                           *)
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
                        IF \E q \in others : res[q][x] > 0 THEN @[x] ELSE Max({@[x], res[p][x]})]]
               ELSE lost
    /\ task' = [t \in Tasks |-> IF task[t].owner = p /\ task[t].st \in {"run", "lost"}
                                THEN [task[t] EXCEPT !.cancel = TRUE] ELSE task[t]]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, shot, ten, sto, limits, wonly, ts, rs>>

(* A shoot-down finishes once its process left every GPU.                   *)
ShootDone(p) ==
    /\ shot[p] = "killing"
    /\ ~proc[p].alive
    /\ shot' = [shot EXCEPT ![p] = "done"]
    /\ ten' = [id \in Ids |->
                IF ~Exists(id) THEN NoTensor
                ELSE [ten[id] EXCEPT !.writer = IF @ = p THEN None ELSE @, !.standby = @ \ {p}]]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, sto, limits, res, lost, wonly, ts, task, rs>>

(* SIGKILL: a process being shot down dies.                                 *)
Kill(p) ==
    /\ shot[p] = "killing" /\ proc[p].alive
    /\ Die(p)

(***************************************************************************)
(* Worker requests on retained tensors.                                    *)
(***************************************************************************)
(* What a request of p may reach: a reservation or a task under its         *)
(* deployment's current claim, a tensor for an epoch the deployment holds.  *)
Admitted(p) == Connected(p) /\ (Current(p) \/ StaleAccess)
TensorAdmitted(p) == Connected(p) /\ (Held(p) \/ StaleAccess)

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
    /\ step' = [kind |-> "grant", p |-> p, ids |-> listed]
    /\ UNCHANGED <<dep, hconn, proc, shot, limits, res, lost, wonly, ts, task, rs>>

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
(* write waits.                                                             *)
GetWait(p, K) ==
    LET found == Visible(p, K) IN
    /\ Connected(p) /\ Held(p)
    /\ ~UnfencedWriter
    /\ ~WriteBlocked(p, found)
    /\ WriteVictims(p, found) # {}
    /\ shot' = [q \in Procs |-> IF q \in WriteVictims(p, found) /\ shot[q] = "none" THEN "killing" ELSE shot[q]]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, ten, sto, limits, res, lost, wonly, ts, task, rs>>

(* `get` in `mode`: the tensors of K that p sees, mapped and retained for   *)
(* p's scope in its epoch. An exclusive one is refused to a read, taken by  *)
(* a write once its writer is out, mapped beside its writer by a standby,   *)
(* and mapped writable by a buffer pool region's every session (`region`),  *)
(* which records no writer.                                                 *)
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
                        !.standby = IF mode = "standby" /\ ten[id].acc = "x" THEN @ \cup {p} ELSE @]]
    /\ step' = [kind |-> "grant", p |-> p, ids |-> found]
    /\ UNCHANGED <<dep, hconn, proc, shot, sto, limits, res, lost, wonly, ts, task, rs>>

(* `put`: p retains the tensors `puts`, pairs of a key and a storage of     *)
(* `news`, each a triple of a storage number, a location and bytes. A       *)
(* read-only key already at the storage's location adds p's retainer and    *)
(* creates no storage, unless p does not see the copy there, which then     *)
(* takes p's storage; an exclusive one, or one of another deployment, is    *)
(* refused. The new storages a       *)
(* created or replacing tensor lies in are admitted against p's             *)
(* deployment's quota on each GPU; a new storage no tensor lies in is not   *)
(* kept.                                                                    *)
Put(p, puts, news) ==
    LET d == Dep(p)
        r == Retainer(p)
        new(s) == CHOOSE n \in news : n[1] = s
        idOf(pt) == <<pt[1], new(pt[2])[2]>>
        replacing(pt) == Exists(idOf(pt)) /\ ~Sees(p, ten[idOf(pt)])
        creating(pt) == ~Exists(idOf(pt))
        \* The storages `admit_storages` counts as new: those a created tensor
        \* lies in, and, in the design, those a replacing one lies in.
        counted == {pt[2] : pt \in {q \in puts : creating(q) \/ (replacing(q) /\ ~UnadmittedReplace)}}
        added(g) == SumOf({s \in counted : new(s)[2] = g}, [s \in Storages |-> IF s \in counted THEN new(s)[3] ELSE 0])
        admitted == NoAdmission \/ \A g \in Gpus :
                        (HasLimit(d, g) /\ added(g) > 0) => Usage(d, g) + added(g) <= Limit(d, g)
        tens1 == [id \in Ids |->
                    IF \E pt \in puts : idOf(pt) = id
                    THEN LET pt == CHOOSE q \in puts : idOf(q) = id IN
                         IF creating(pt)
                         THEN [on |-> TRUE, acc |-> KeyAccess[pt[1]], ret |-> {r}, pub |-> <<d, proc[p].e>>,
                               writer |-> IF KeyAccess[pt[1]] = "x" THEN p ELSE None, standby |-> {},
                               sto |-> pt[2], wrote |-> IF KeyAccess[pt[1]] = "x" THEN {p} ELSE {}]
                         ELSE IF replacing(pt)
                         THEN [ten[id] EXCEPT !.ret = @ \cup {r}, !.pub = <<d, proc[p].e>>, !.sto = pt[2]]
                         ELSE [ten[id] EXCEPT !.ret = @ \cup {r}]
                    ELSE ten[id]]
        sto1 == [s \in Storages |-> IF \E n \in news : n[1] = s
                                     THEN [on |-> TRUE, size |-> new(s)[3], loc |-> new(s)[2]] ELSE sto[s]]
    IN
    /\ Connected(p) /\ Held(p)
    /\ \A n \in news : ~sto[n[1]].on
    /\ \A pt \in puts : \E n \in news : n[1] = pt[2]
    /\ \A pt, q \in puts : idOf(pt) = idOf(q) => pt = q
    /\ \A pt \in puts : Exists(idOf(pt)) => (ten[idOf(pt)].acc = "ro" /\ KeyAccess[pt[1]] = "ro")
    \* A deployment's storage is its own: a key another deployment retains at the
    \* location is neither shared with p nor replaced by it.
    /\ \A pt \in puts : Exists(idOf(pt)) => (ten[idOf(pt)].pub[1] = d \/ ForeignRead)
    /\ admitted
    /\ ten' = tens1
    /\ sto' = [s \in Storages |-> IF \E id \in Ids : tens1[id].on /\ tens1[id].sto = s THEN sto1[s] ELSE NoStorage]
    /\ step' = [kind |-> "grant", p |-> p, ids |-> {idOf(pt) : pt \in puts}]
    /\ UNCHANGED <<dep, hconn, proc, shot, limits, res, lost, wonly, ts, task, rs>>

(* `promote`: a standby of an exclusive tensor it still sees becomes its    *)
(* writer once its writer is out; a live writer of the current claim of    *)
(* another scope keeps it.                                                  *)
PromoteVictims(p, id) ==
    LET w == ten[id].writer IN
    IF w = None \/ w = p \/ shot[w] = "done" THEN {} ELSE {w}
PromoteBlocked(p, id) ==
    LET w == ten[id].writer IN
    PromoteVictims(p, id) # {} /\ Held(w) /\ Connected(w) /\ Scope(w) # Scope(p)

PromoteWait(p, id) ==
    /\ Connected(p) /\ Held(p)
    /\ Exists(id) /\ p \in ten[id].standby /\ (Sees(p, ten[id]) \/ BlindPromote)
    /\ ~UnfencedWriter
    /\ ~PromoteBlocked(p, id)
    /\ PromoteVictims(p, id) # {}
    /\ shot' = [q \in Procs |-> IF q \in PromoteVictims(p, id) /\ shot[q] = "none" THEN "killing" ELSE shot[q]]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, ten, sto, limits, res, lost, wonly, ts, task, rs>>

Promote(p, id) ==
    /\ Connected(p) /\ Held(p)
    /\ Exists(id) /\ p \in ten[id].standby /\ (Sees(p, ten[id]) \/ BlindPromote)
    /\ UnfencedWriter \/ PromoteVictims(p, id) = {}
    /\ ten' = [ten EXCEPT ![id].writer = p, ![id].standby = @ \ {p}, ![id].wrote = @ \cup {p}]
    /\ step' = [kind |-> "grant", p |-> p, ids |-> {id}]
    /\ UNCHANGED <<dep, hconn, proc, shot, sto, limits, res, lost, wonly, ts, task, rs>>

(* `release`: p gives up write access to the copies of the keys C.          *)
ReleaseWrite(p, C) ==
    /\ Connected(p)
    /\ ten' = [id \in Ids |-> IF id[1] \in C /\ Exists(id) /\ ten[id].writer = p
                              THEN [ten[id] EXCEPT !.writer = None, !.wrote = @ \ {p}] ELSE ten[id]]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, sto, limits, res, lost, wonly, ts, task, rs>>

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
(* overrun.                                                                 *)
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
    /\ limits' = limits1
    /\ res' = res1
    /\ lost' = lost1
    /\ wonly' = IF \E y \in R : y[2] > 0 THEN wonly \ {<<d, proc[p].e>>} ELSE wonly
    /\ step' = [kind |-> "reserve", p |-> p]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, ts, task, rs>>

(***************************************************************************)
(* The Transfer Server: its process, its reservations and its tasks.       *)
(***************************************************************************)
(* The server starts a Transfer Server, which connects.                     *)
TsStart ==
    /\ ts.st = "down" /\ ~ts.conn
    /\ ts.starts < MaxTsStarts
    /\ ts' = [st |-> "up", conn |-> TRUE, alive |-> TRUE, res |-> [x \in Slots |-> 0], starts |-> ts.starts + 1]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, task, rs>>

(* The Transfer Server reserves on g the bytes R names, in every quota of g. *)
TsReserve(g, R) ==
    LET res1 == Reserved(ts.res, g, R) IN
    /\ ts.conn
    /\ \A y \in R : y[1] \in TransferItems
    /\ \A d \in Deployments : HasLimit(d, g) => ~Overrun(Usage(d, g), UsageOf(d, g, res, lost, res1), Limit(d, g))
    /\ ts' = [ts EXCEPT !.res = res1]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, task, rs>>

(* The Transfer Server's process ends: its copies stop.                    *)
TsDie ==
    /\ ts.alive
    /\ ts' = [ts EXCEPT !.alive = FALSE]
    /\ task' = [t \in Tasks |-> [task[t] EXCEPT !.inflight = FALSE]]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, rs>>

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
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, rs>>

(* The server reaps the Transfer Server's process, and its lost tasks end.  *)
TsReap ==
    /\ ts.st = "up" /\ ~ts.alive
    /\ ts' = [ts EXCEPT !.st = "down"]
    /\ task' = [t \in Tasks |-> IF task[t].st = "lost" THEN [task[t] EXCEPT !.st = "done"] ELSE task[t]]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, rs>>

(* The tasks a connection's close found after its process was reaped end.  *)
TsSettle ==
    /\ \E t \in Tasks : task[t].st = "lost" /\ task[t].reaped
    /\ task' = [t \in Tasks |-> IF task[t].st = "lost" /\ task[t].reaped THEN [task[t] EXCEPT !.st = "done"] ELSE task[t]]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, rs>>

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
                                    reaped |-> FALSE]]
    /\ step' = IF c \in Procs THEN [kind |-> "submit", p |-> c, ids |-> srcs \cup dsts] ELSE NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, rs>>

(* `cancel` of t by a client of its owner's deployment, and a deadline that *)
(* falls due.                                                               *)
Cancel(c, t) ==
    /\ IF c \in Procs THEN Admitted(c) ELSE hconn[c]
    /\ task[t].st \in {"run", "lost"} /\ ~task[t].cancel
    /\ DepOf(task[t].owner) = DepOf(c)
    /\ task' = [task EXCEPT ![t].cancel = TRUE]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, rs>>

Expire(t) ==
    /\ task[t].st = "run" /\ task[t].deadline /\ ~task[t].cancel
    /\ task' = [task EXCEPT ![t].cancel = TRUE]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, rs>>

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
    /\ step' = [kind |-> "chunk", t |-> t]
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, rs>>

(* The host sees the chunk complete.                                        *)
EndChunk(t) ==
    /\ ts.alive
    /\ task[t].inflight
    /\ task' = [task EXCEPT ![t].inflight = FALSE, ![t].left = @ - 1]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, rs>>

(* The Transfer Server reports t's end once no chunk of it is in flight:    *)
(* complete when every chunk was copied, else cancelled or failed; the      *)
(* server relays it to the task's owner.                                    *)
TsReport(t) ==
    /\ ts.conn /\ ts.alive
    /\ task[t].st = "run" /\ ~task[t].inflight
    /\ task' = [task EXCEPT ![t].st = "done"]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, rs>>

(***************************************************************************)
(* Restart in place.                                                       *)
(***************************************************************************)
BeginRestart ==
    /\ rs.st = "none" /\ rs.n < MaxRestarts
    /\ rs' = [rs EXCEPT !.st = "pending"]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, task>>

(* The successor speaks the versions in use.                                *)
Agree ==
    /\ rs.st = "pending"
    /\ rs' = [rs EXCEPT !.st = "agreed"]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, task>>

GiveUp ==
    /\ rs.st \in {"pending", "agreed"}
    /\ rs' = [rs EXCEPT !.st = "none", !.n = @ + 1]
    /\ step' = NoStep
    /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, task>>

(* Nothing in flight: no shoot-down runs and the Transfer Server runs no    *)
(* task.                                                                    *)
Quiet ==
    /\ \A p \in Procs : shot[p] # "killing"
    /\ BusyHandover \/ \A t \in Tasks : task[t].st \in {"free", "done"}

(* The handover: the server stops its Transfer Server and passes            *)
(* everything else to its successor, which starts its own.                  *)
Handover ==
    /\ rs.st = "agreed"
    /\ Quiet
    /\ ts' = [ts EXCEPT !.st = "down", !.conn = FALSE, !.alive = FALSE,
                        !.res = IF KeptChildReservation THEN @ ELSE [x \in Slots |-> 0]]
    \* A task in flight would be carried by no one: its owner never learns its end.
    /\ task' = [t \in Tasks |-> [task[t] EXCEPT !.inflight = FALSE,
                                  !.st = IF @ \in {"run", "lost"} THEN "orphan" ELSE @]]
    /\ rs' = [st |-> "none", n |-> rs.n + 1]
    /\ step' = [kind |-> "handover"]
    /\ UNCHANGED carried

(***************************************************************************)
(* The specification. The configurations take one tensor per put, in a    *)
(* storage of its own, the first free number, and one item per            *)
(* reservation; the trace checker (`StorageTrace`) takes each action with  *)
(* the arguments the server recorded.                                      *)
(***************************************************************************)
FreeStorage == CHOOSE s \in Storages : ~sto[s].on

Next ==
    \/ \E h \in Heads :
        \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
        \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
              e \notin R /\ Claim(h, cl, S, e, R)
        \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
        \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
    \/ \E p \in Procs :
        \/ \E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c)
        \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p)
        \/ \E K \in SUBSET Ids :
              \/ Retain(p, K) \/ GetWait(p, K)
              \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode)
        \/ \E k \in Keys, l \in Locs, size \in Sizes :
              (\E s \in Storages : ~sto[s].on) /\ Put(p, {<<k, FreeStorage>>}, {<<FreeStorage, l, size>>})
        \/ \E id \in Ids : PromoteWait(p, id) \/ Promote(p, id)
        \/ \E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k})
        \/ \E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
              Reserve(p, g, lim, {<<i, b>>})
        \/ \E t \in Tasks :
              \/ Cancel(p, t)
              \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
    \/ TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
    \/ \E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>})
    \/ \E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t)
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
