-------------------------- MODULE StorageInductive --------------------------
(***************************************************************************)
(* The inductive invariant of the Storage Server's device storage design   *)
(* (no hazard): IndInv holds initially, is kept by every step of Next, and *)
(* implies TypeOK and Safety (QuotaBound, OneWriter, ReservedLive and      *)
(* TaskEnd of StorageSafety). The step properties Scoped, HandsOver,       *)
(* Retired and PriorityOrder hold of every step from IndInv.               *)
(***************************************************************************)
EXTENDS StorageSafety

(* The assumptions the proof rests on, of the configuration: the design's   *)
(* guards in force, the constants well formed and finite where quotas sum   *)
(* or maximise over them, and the sentinel None outside the domains.        *)
Design == Hazards = {}

WellFormed ==
    /\ HeadOf \in [Heads -> Deployments]
    /\ ProcOf \in [Procs -> [d : Deployments, s : Scopes, gen : Nat]]
    /\ KeyAccess \in [Keys -> {"ro", "x"}]
    /\ Gpus \subseteq Locs
    /\ Sizes \subseteq Nat
    /\ WorkerItems \subseteq Items /\ TransferItems \subseteq Items
    /\ Limits \subseteq Nat /\ Bytes \subseteq Nat /\ Priorities \subseteq Nat
    /\ Chunks \in Nat /\ MaxClaims \in Nat /\ MaxRestarts \in Nat /\ MaxTsStarts \in Nat
    /\ IsFiniteSet(Procs) /\ IsFiniteSet(Scopes) /\ IsFiniteSet(Epochs)
    /\ IsFiniteSet(Storages) /\ IsFiniteSet(Items)
    /\ None \notin Deployments \cup Heads \cup Procs \cup Locs \cup Storages
    /\ Procs \cap Heads = {}

-----------------------------------------------------------------------------
(* Record domains and per-variable type invariants. Splitting TypeInv by    *)
(* variable lets each proof step expand only the record types it touches.   *)
DepRec ==
    [claim : Nat, head : Heads \cup {None},
     epochs : SUBSET Epochs, pub : SUBSET Epochs, disc : SUBSET Epochs,
     named : [Epochs -> [Claimants -> SUBSET Scopes]]]

ProcRec ==
    [st : {"idle", "launched", "connected", "closed"},
     e : Epochs \cup {0}, c : Nat, alive : BOOLEAN]

TenRec ==
    [on : BOOLEAN, acc : {"ro", "x"},
     ret : SUBSET (Deployments \X Scopes \X Epochs),
     pub : (Deployments \cup {None}) \X (Epochs \cup {0}),
     writer : Procs \cup {None}, standby : SUBSET Procs,
     sto : Storages \cup {None}, wrote : SUBSET Procs]

StoRec ==
    [on : BOOLEAN, size : Nat, loc : Locs \cup {None}]

TsRec ==
    [st : {"down", "up"}, conn : BOOLEAN, alive : BOOLEAN,
     res : [Slots -> Nat], starts : Nat]

TaskRec ==
    [st : {"free", "run", "lost", "done", "orphan"},
     owner : Procs \cup Heads \cup {None}, prio : Nat,
     regions : SUBSET Ids, cancel : BOOLEAN, deadline : BOOLEAN,
     left : Nat, inflight : BOOLEAN, reaped : BOOLEAN]

RsRec ==
    [st : {"none", "pending", "agreed"}, n : Nat, handed : Nat]

DepType == dep \in [Deployments -> DepRec]
HconnType == hconn \in [Heads -> BOOLEAN]
ProcType == proc \in [Procs -> ProcRec]
ShotType == shot \in [Procs -> {"none", "killing", "done"}]
TenType == ten \in [Ids -> TenRec]
StoType == sto \in [Storages -> StoRec]
LimitsType == limits \in [Deployments \X Gpus \X Epochs -> Nat]
ResType == res \in [Procs -> [Slots -> Nat]]
LostType == lost \in [Deployments \X Scopes \X Epochs -> [Slots -> Nat]]
WonlyType == wonly \in SUBSET (Deployments \X Epochs)
TsType == ts \in TsRec
TaskType == task \in [Tasks -> TaskRec]
RsType == rs \in RsRec

TypeInv ==
    /\ DepType /\ HconnType /\ ProcType /\ ShotType /\ TenType /\ StoType
    /\ LimitsType /\ ResType /\ LostType /\ WonlyType /\ TsType /\ TaskType /\ RsType

(* A process that has not started is neither alive nor shot down; once it   *)
(* started its epoch is in Epochs; a completed shoot-down has ended it.     *)
ProcInv ==
    \A p \in Procs :
        /\ proc[p].st = "idle" => ~proc[p].alive /\ shot[p] = "none"
        /\ proc[p].st # "idle" => proc[p].e \in Epochs
        /\ shot[p] = "done" => proc[p].st # "idle" /\ ~proc[p].alive

(* Every live tensor has at least one retainer, every retainer belongs to   *)
(* its publisher's deployment, its backing storage is live, every writer,   *)
(* standby or past writer has left the idle state, and any live past writer *)
(* is the current writer (which gives OneWriter).                           *)
TensorInv ==
    \A id \in Ids : ten[id].on =>
        /\ ten[id].ret # {}
        /\ ten[id].pub[1] \in Deployments
        /\ \A r \in ten[id].ret : r[1] = ten[id].pub[1]
        /\ ten[id].sto \in Storages /\ sto[ten[id].sto].on
        /\ ten[id].writer # None => proc[ten[id].writer].st # "idle"
        /\ \A q \in ten[id].standby : proc[q].st # "idle"
        /\ \A q \in ten[id].wrote : proc[q].st # "idle" /\ (proc[q].alive => ten[id].writer = q)

(* A down Transfer Server is dead; a dead Transfer Server has no chunk in   *)
(* flight; a free, ended, orphaned or already-reaped task has no chunk in   *)
(* flight; an in-flight chunk has a positive remaining chunk count.         *)
TaskInv ==
    /\ ts.st = "down" => ~ts.alive
    /\ ~ts.alive => \A t \in Tasks : ~task[t].inflight
    /\ \A t \in Tasks :
          /\ task[t].st = "run" => ~task[t].reaped
          /\ (task[t].st \in {"free", "done", "orphan"} \/ task[t].reaped) => ~task[t].inflight
          /\ task[t].inflight => task[t].left > 0

IndInv ==
    /\ TypeInv
    /\ ProcInv
    /\ TensorInv
    /\ TaskInv
    /\ ReservedLive
    /\ QuotaBound
=============================================================================
