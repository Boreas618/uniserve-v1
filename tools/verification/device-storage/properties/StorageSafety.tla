---------------------------- MODULE StorageSafety ----------------------------
(***************************************************************************)
(* The properties of the Storage Server's device storage and of its        *)
(* Transfer Server (`properties.toml` lists them with their status), as    *)
(* formulas over `DeviceStorage`. A step's grants, retirements and chunks  *)
(* are read from `step`, which every step sets to what it did.             *)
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

(* S2 Claim: a claim's storage is reached only through its claim. Every     *)
(* tensor a request maps or retains, every task's region and every          *)
(* reservation is granted to a process of the deployment's current claim;   *)
(* a tensor is granted only to a process of its deployment, and one an      *)
(* epoch keeps private only to that epoch.                                  *)
Scoped ==
    step.kind \in {"grant", "submit", "reserve"} =>
        /\ Current(step.p)
        /\ step.kind = "grant" => Held(step.p)
        /\ step.kind \in {"grant", "submit"} =>
             \A id \in step.ids : Exists(id) =>
                /\ ten[id].pub[1] = Dep(step.p)
                /\ ten[id].pub = <<Dep(step.p), proc[step.p].e>> \/ ten[id].pub[2] \notin Private(Dep(step.p))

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

(* S5 Retirement: an epoch's retirement releases its storage.               *)
Retired ==
    step.kind = "claim" =>
        \A id \in Ids : Exists(id) => \A r \in ten[id].ret : ~(r[1] = step.d /\ r[3] \in step.retired)

(* S6 Priority: the Transfer Server copies a chunk of a task of the highest *)
(* priority among those it holds with chunks to copy.                       *)
PriorityOrder ==
    step.kind = "chunk" => \A u \in Tasks : Queued(u) => task[u].prio <= task[step.t].prio

Safety == QuotaBound /\ Scoped /\ OneWriter /\ ReservedLive /\ TaskEnd /\ Retired /\ PriorityOrder
=============================================================================
