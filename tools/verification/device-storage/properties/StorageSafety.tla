---------------------------- MODULE StorageSafety ----------------------------
(***************************************************************************)
(* The properties of the Storage Server's device storage and of its        *)
(* Transfer Server (`properties.toml` lists them with their status), as    *)
(* formulas over `DeviceStorage`: invariants, and properties of the steps  *)
(* that grant, open, retire or copy (`Scoped`, `SessionScoped`, `Retired`, *)
(* `PriorityOrder`).                                                        *)
(***************************************************************************)
EXTENDS DeviceStorage

TypeOK ==
    /\ rs.st \in {"none", "pending", "agreed"}
    /\ ts.st \in {"down", "up"}
    /\ \A p \in Procs : proc[p].st \in {"idle", "launched", "connected", "closed", "gone"}
    /\ \A p \in Procs : shot[p] \in {"none", "killing", "done", "failed"}
    /\ \A s \in Storages : sto[s].st \in {"none", "allocating", "allocated", "retained"}
    /\ \A t \in Tasks : task[t].st \in {"free", "run", "lost", "done", "orphan"}
    /\ \A t \in Tasks : task[t].dst \in {"none", "copying", "published", "failed"}

(* S1 Quota: usage never exceeds a quota. A quota counts every storage its  *)
(* deployment owns on the GPU, a pending allocation at the size its         *)
(* allocator observed (or the size asked while it is created), the         *)
(* reservations of the items inside the quota and the Transfer Server's.   *)
QuotaBound == \A d \in Deployments, g \in Gpus : Fits(d, g)

(* S10 Device: what the server counts on a GPU never exceeds the room it    *)
(* found free there at its start: every storage of each deployment, the     *)
(* largest reservation of every item of each scope and epoch, inside its    *)
(* deployment's quota and outside it, and the Transfer Server's            *)
(* reservations, once.                                                      *)
DeviceBound == \A g \in Gpus : DeviceFits(g)

(* S11 OutsideBound: per deployment and GPU, worker reservations of items   *)
(* outside the deployment's quota never exceed its stated outside cap.      *)
OutsideBound == \A d \in Deployments, g \in Gpus : OutsideFits(d, g)

(* S12 NoLostOutside: a disconnected process's outside-quota reservations   *)
(* never enter `lost`; they end with the process.                           *)
NoLostOutside ==
    \A k \in Deployments \X Scopes \X Epochs, g \in Gpus, i \in OutsideItems :
        lost[k][<<g, i>>] = 0

(* S2 Claim: a claim's storage is reached only through its claim. Stated of *)
(* each step by what it grants: a retainer a tensor gains is borne by a     *)
(* process of the current claim and of an epoch its deployment holds, of    *)
(* the tensor's deployment, that reads the tensor (its own epoch published  *)
(* it, or an epoch no longer private), or is carried from another copy of   *)
(* its key that a relocation took away; so is a new writer or standby of an *)
(* exclusive tensor; a reservation grows and a task starts only for a       *)
(* process of the current claim.                                            *)
Reads(q, t) ==
    /\ t.pub[1] = Dep(q)
    /\ t.pub = <<Dep(q), proc[q].e>> \/ t.pub[2] \notin Private(Dep(q))
(* The design's `Held`, whatever hazard is switched on.                      *)
Holds(q) == Current(q) /\ proc[q].e \in dep[Dep(q)].epochs
GrantOK(q, t) == Holds(q) /\ Reads(q, t)
(* Retainer r of the copy `id` comes from another copy of its key, which the *)
(* step took away (`spec_carried_retainer`).                                 *)
Carried(id, r) ==
    \E from \in Ids : ten[from].on /\ from[1] = id[1] /\ from # id /\ ~ten'[from].on /\ r \in ten[from].ret
ScopedStep ==
    /\ \A id \in Ids : ten'[id].on =>
          LET t == ten'[id]
              before == IF ten[id].on THEN ten[id] ELSE NoTensor
          IN /\ \A r \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)) \/ Carried(id, r)
             /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
             /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
    /\ \A p \in Procs : (\E x \in Slots : res'[p][x] > res[p][x]) => Current(p)
    /\ \A t \in Tasks : (task[t].st = "free" /\ task'[t].st = "run" /\ task'[t].owner \in Procs) => Current(task'[t].owner)
Scoped == [][ScopedStep]_vars

(* S2, for the buffer pool's sessions: a session opens only for a connected *)
(* head of its deployment that states the deployment's current claim, of an *)
(* epoch the claim holds.                                                   *)
SessionStep ==
    \A k \in Sessions : (~sess[k].on /\ sess'[k].on) =>
        LET h == sess'[k].opener IN
        /\ hconn[h] /\ HeadOf[h] = k[1]
        /\ sess'[k].c > 0 /\ sess'[k].c = dep[k[1]].claim
        /\ k[2] \in dep[k[1]].epochs
SessionScoped == [][SessionStep]_vars

(* S2, its consequence for exclusive tensors: one live process writes one. *)
OneWriter == \A id \in Ids : Exists(id) => Cardinality({q \in ten[id].wrote : proc[q].alive}) <= 1

(* S2, published readability: every published epoch is readable by every    *)
(* epoch (never left private in `disc`).                                    *)
PublishedReadable == \A d \in Deployments : dep[d].pub \cap Private(d) = {}

(* S2, copies kept: a copy that stays keeps the storage its retainers map. *)
(* A put takes the place of a copy its caller does not see only when the   *)
(* epoch that published it was discarded; a relocation keys what it moves  *)
(* anew at the target's location and leaves a copy there in its storage.   *)
CopyKeptStep ==
    \A id \in Ids : (ten[id].on /\ ten'[id].on /\ ten'[id].sto # ten[id].sto) => Dropped(ten[id])
CopyKept == [][CopyKeptStep]_vars

(* S2, merges seen: a retainer a relocation carries onto a copy that       *)
(* stays is of an epoch that reads that copy (`SeenBy`): the copy of an    *)
(* epoch held and not published gains no other epoch's retainer.          *)
MergeSeenStep ==
    \A id \in Ids : (ten[id].on /\ ten'[id].on) =>
        \A r \in ten'[id].ret \ ten[id].ret :
            Carried(id, r) => SeenBy([ten[id] EXCEPT !.ret = {r}], ten[id])
MergeSeen == [][MergeSeenStep]_vars

(* S3 Handover: a restart in place hands over everything the server holds   *)
(* (`HandsOver`), and what it hands over holds no reservation of a process  *)
(* that ended: every reservation is a connected process's.                  *)
ReservedLive ==
    /\ \A x \in Slots : ts.res[x] > 0 => ts.conn
    /\ \A p \in Procs, x \in Slots : res[p][x] > 0 => Connected(p)
HandsOver == [][Handover => UNCHANGED carried]_vars

(* S4 Task end: a task's completion is produced only after it stopped       *)
(* touching its regions: no chunk of an ended task is in flight, and none   *)
(* starts after it (`StartChunk` takes only a task still held).             *)
TaskEnd == \A t \in Tasks : task[t].st = "done" => ~task[t].inflight

(* S5 Retirement: an epoch's retirement releases its storage: an epoch a  *)
(* step takes out of its deployment's epochs, other than a committed epoch  *)
(* a new head's claim leaves to it, retains no tensor after the step.       *)
RetiredStep ==
    \A d \in Deployments, e \in Epochs :
        (e \in dep[d].epochs /\ e \notin dep'[d].epochs /\ (dep'[d].claim = dep[d].claim \/ e \notin dep[d].pub)) =>
            \A id \in Ids : ten'[id].on => \A r \in ten'[id].ret : ~(r[1] = d /\ r[3] = e)
Retired == [][RetiredStep]_vars

(* S6 Priority: the Transfer Server takes a chunk of a task of the highest  *)
(* priority among those it holds with chunks to copy.                       *)
PriorityStep ==
    \A t \in Tasks : (~task[t].inflight /\ task'[t].inflight) =>
        \A u \in Tasks : Queued(u) => task[u].prio <= task[t].prio
PriorityOrder == [][PriorityStep]_vars

(* S8 Layout: what a storage holds. A tensor lies within its storage, which *)
(* is retained, at its location and owned by its deployment, as is every    *)
(* retainer of it; an exclusive tensor lies alone in its storage; a         *)
(* retained storage holds a tensor and a pending allocation none.           *)
WithinStorage ==
    \A id \in Ids : Exists(id) => ten[id].off + ten[id].len <= sto[ten[id].sto].size
OwnStorage ==
    \A id \in Ids : Exists(id) =>
        /\ ten[id].sto \in Storages /\ sto[ten[id].sto].on
        /\ sto[ten[id].sto].st = "retained" /\ sto[ten[id].sto].loc = id[2]
        /\ sto[ten[id].sto].dep = ten[id].pub[1]
        /\ \A r \in ten[id].ret : r[1] = ten[id].pub[1]
ExclusiveAlone ==
    \A id, other \in Ids : (Exists(id) /\ Exists(other) /\ id # other /\ ten[id].acc = "x") =>
        ten[other].sto # ten[id].sto
StorageHeld ==
    \A s \in Storages : sto[s].on =>
        (sto[s].st = "retained" <=> \E id \in Ids : Exists(id) /\ ten[id].sto = s)
Layout == WithinStorage /\ OwnStorage /\ ExclusiveAlone /\ StorageHeld

(* S9 Derivation: a derived tensor is readable only once every copy of its *)
(* task landed. While a derivation's task fills its storage no tensor lies *)
(* there (`DeriveHidden`), and a derivation publishes only from a task that *)
(* ended with every chunk copied and was not cancelled, while its worker's *)
(* epoch still retains every source (`DeriveComplete`).                    *)
DeriveHidden ==
    \A t \in Tasks, id \in Ids : (task[t].dst = "copying" /\ Exists(id)) => ten[id].sto # task[t].dsto
DeriveStep ==
    \A t \in Tasks : (task[t].dst = "copying" /\ task'[t].dst = "published") =>
        /\ task[t].st = "done" /\ task[t].left = 0 /\ ~task[t].cancel
        /\ \A src \in task[t].regions : ten[src].on /\ Retainer(task[t].owner) \in ten[src].ret
DeriveComplete == [][DeriveStep]_vars

(* S11 Batch atomicity: no step settles a worker's allocating storages      *)
(* partially — if one allocating storage of worker p becomes allocated in a *)
(* step, no other allocating storage of p is dropped in that same step.     *)
BatchAtomicityStep ==
    \A s1, s2 \in Storages :
        /\ sto[s1].on /\ sto[s1].st = "allocating" /\ sto[s1].holder \in Procs
        /\ sto[s2].on /\ sto[s2].st = "allocating" /\ sto[s2].holder = sto[s1].holder
        /\ sto'[s1].on /\ sto'[s1].st = "allocated"
        => sto'[s2].on
BatchAtomicity == [][BatchAtomicityStep]_vars

(* The invariants; `Scoped`, `SessionScoped`, `Retired`, `PriorityOrder`,   *)
(* `HandsOver` and `DeriveComplete` are stated of steps.                    *)
Safety == QuotaBound /\ DeviceBound /\ OutsideBound /\ NoLostOutside /\ OneWriter /\ PublishedReadable /\ ReservedLive /\ TaskEnd /\ Layout
          /\ DeriveHidden
=============================================================================
