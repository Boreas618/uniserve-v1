---------------------------- MODULE StorageSafety ----------------------------
(***************************************************************************)
(* The properties of the Storage Server's device storage and of its        *)
(* Transfer Server (`properties.toml` lists them with their status), as    *)
(* formulas over `DeviceStorage`: invariants, and properties of the steps  *)
(* that grant, retire or copy (`Scoped`, `Retired`, `PriorityOrder`).       *)
(***************************************************************************)
EXTENDS DeviceStorage

TypeOK ==
    /\ rs.st \in {"none", "pending", "agreed"}
    /\ ts.st \in {"down", "up"}
    /\ \A p \in Procs : proc[p].st \in {"idle", "launched", "connected", "closed"}
    /\ \A p \in Procs : shot[p] \in {"none", "killing", "done"}
    /\ \A t \in Tasks : task[t].st \in {"free", "run", "lost", "done", "orphan"}

(* S1 Quota: usage never exceeds a quota.                                   *)
QuotaBound == \A d \in Deployments, g \in Gpus : Fits(d, g)

(* S2 Claim: a claim's storage is reached only through its claim. Stated of *)
(* each step by what it grants: a retainer a tensor gains is borne by a     *)
(* process of the current claim and of an epoch its deployment holds, of    *)
(* the tensor's deployment, that reads the tensor (its own epoch published  *)
(* it, or an epoch no longer private); so is a new writer or standby of an  *)
(* exclusive tensor; a reservation grows and a task starts only for a       *)
(* process of the current claim.                                            *)
Reads(q, t) ==
    /\ t.pub[1] = Dep(q)
    /\ t.pub = <<Dep(q), proc[q].e>> \/ t.pub[2] \notin Private(Dep(q))
(* The design's `Held`, whatever hazard is switched on.                      *)
Holds(q) == Current(q) /\ proc[q].e \in dep[Dep(q)].epochs
GrantOK(q, t) == Holds(q) /\ Reads(q, t)
ScopedStep ==
    /\ \A id \in Ids : ten'[id].on =>
          LET t == ten'[id]
              before == IF ten[id].on THEN ten[id] ELSE NoTensor
          IN /\ \A r \in t.ret \ before.ret : \E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)
             /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
             /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
    /\ \A p \in Procs : (\E x \in Slots : res'[p][x] > res[p][x]) => Current(p)
    /\ \A t \in Tasks : (task[t].st = "free" /\ task'[t].st = "run" /\ task'[t].owner \in Procs) => Current(task'[t].owner)
Scoped == [][ScopedStep]_vars

(* S2, its consequence for exclusive tensors: one live process writes one. *)
OneWriter == \A id \in Ids : Exists(id) => Cardinality({q \in ten[id].wrote : proc[q].alive}) <= 1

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

(* The invariants; `Scoped`, `Retired`, `PriorityOrder` and `HandsOver` are *)
(* stated of steps.                                                         *)
Safety == QuotaBound /\ OneWriter /\ ReservedLive /\ TaskEnd
=============================================================================
