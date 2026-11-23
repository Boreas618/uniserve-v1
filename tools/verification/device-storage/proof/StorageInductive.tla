-------------------------- MODULE StorageInductive --------------------------
(***************************************************************************)
(* The inductive invariant of the Storage Server's device storage design   *)
(* (no hazard): IndInv holds initially, is kept by every step of Next, and *)
(* implies TypeOK and Safety (QuotaBound, OneWriter, ReservedLive,         *)
(* TaskEnd and Layout of StorageSafety). The step properties Scoped,       *)
(* SessionScoped, HandsOver, Retired and PriorityOrder hold of every step  *)
(* from IndInv, Scoped also from StorageAction's SharedInv.                 *)
(***************************************************************************)
EXTENDS StorageSafety

(* The assumptions the proof rests on, of the configuration: the design's   *)
(* guards in force, the constants well formed and finite where quotas sum   *)
(* or maximise over them, and the sentinels None, "move" and 0 outside the  *)
(* domains they stand beside.                                               *)
Design == Hazards = {}

WellFormed ==
    /\ HeadOf \in [Heads -> Deployments]
    /\ ProcOf \in [Procs -> [d : Deployments, s : Scopes, gen : Nat]]
    /\ KeyAccess \in [Keys -> {"ro", "x"}]
    /\ KeyOffset \in [Keys -> Nat]
    /\ Gpus \subseteq Locs
    /\ Sizes \subseteq Nat
    /\ Storages \subseteq Nat \ {0}
    /\ WorkerItems \subseteq Items /\ TransferItems \subseteq Items
    /\ Limits \subseteq Nat /\ Bytes \subseteq Nat /\ Priorities \subseteq Nat
    /\ Chunks \in Nat /\ MaxClaims \in Nat /\ MaxRestarts \in Nat /\ MaxTsStarts \in Nat
    /\ IsFiniteSet(Procs) /\ IsFiniteSet(Scopes) /\ IsFiniteSet(Epochs)
    /\ IsFiniteSet(Storages) /\ IsFiniteSet(Items)
    /\ None \notin Deployments \cup Heads \cup Procs \cup Locs
    /\ "move" \notin Procs
    /\ Procs \cap Heads = {}

-----------------------------------------------------------------------------
(* Record domains and per-variable type invariants. Splitting TypeInv by    *)
(* variable lets each proof step expand only the record types it touches.   *)
DepRec ==
    [claim : Nat, head : Heads \cup {None},
     epochs : SUBSET Epochs, pub : SUBSET Epochs, disc : SUBSET Epochs,
     named : [Epochs -> [Claimants -> SUBSET Scopes]]]

ProcRec ==
    [st : {"idle", "launched", "connected", "closed", "gone"},
     e : Epochs \cup {0}, c : Nat, alive : BOOLEAN]

TenRec ==
    [on : BOOLEAN, acc : {"ro", "x"},
     ret : SUBSET (Deployments \X Scopes \X Epochs),
     pub : (Deployments \cup {None}) \X (Epochs \cup {0}),
     writer : Procs \cup {None}, standby : SUBSET Procs,
     sto : Storages \cup {0}, wrote : SUBSET Procs,
     off : Nat, len : Nat]

StoRec ==
    [on : BOOLEAN, size : Nat, loc : Locs \cup {None},
     dep : Deployments \cup {None},
     st : {"none", "allocating", "allocated", "retained"},
     holder : Procs \cup {"move", None},
     origin : Locs \cup {None}]

SessRec ==
    [on : BOOLEAN, opener : Heads \cup {None}, closing : BOOLEAN, c : Nat]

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
ShotType == shot \in [Procs -> {"none", "killing", "done", "failed"}]
TenType == ten \in [Ids -> TenRec]
StoType == sto \in [Storages -> StoRec]
LimitsType == limits \in [Deployments \X Gpus \X Epochs -> Nat]
ResType == res \in [Procs -> [Slots -> Nat]]
LostType == lost \in [Deployments \X Scopes \X Epochs -> [Slots -> Nat]]
WonlyType == wonly \in SUBSET (Deployments \X Epochs)
SessType == sess \in [Sessions -> SessRec]
TsType == ts \in TsRec
TaskType == task \in [Tasks -> TaskRec]
RsType == rs \in RsRec

TypeInv ==
    /\ DepType /\ HconnType /\ ProcType /\ ShotType /\ TenType /\ StoType
    /\ LimitsType /\ ResType /\ LostType /\ WonlyType /\ SessType /\ TsType /\ TaskType /\ RsType

(* A process that has not started is neither alive nor shot down; once it   *)
(* started its epoch is in Epochs; a completed shoot-down has ended it.     *)
ProcInv ==
    \A p \in Procs :
        /\ proc[p].st = "idle" => ~proc[p].alive /\ shot[p] = "none"
        /\ proc[p].st # "idle" => proc[p].e \in Epochs
        /\ shot[p] = "done" => proc[p].st # "idle" /\ ~proc[p].alive

(* Every live tensor has at least one retainer, every retainer belongs to   *)
(* its publisher's deployment, its storage is a live retained storage of    *)
(* that deployment at its location which it lies within, an exclusive one  *)
(* lies alone in its storage, every writer, standby or past writer has left *)
(* the idle state, and any live past writer is the current writer (which    *)
(* gives OneWriter). A live storage is of a deployment at a location, and a *)
(* retained one holds a tensor.                                             *)
TensorInv ==
    /\ \A id \in Ids : ten[id].on =>
        /\ ten[id].ret # {}
        /\ ten[id].pub[1] \in Deployments
        /\ \A r \in ten[id].ret : r[1] = ten[id].pub[1]
        /\ ten[id].sto \in Storages /\ sto[ten[id].sto].on
        /\ sto[ten[id].sto].st = "retained" /\ sto[ten[id].sto].loc = id[2]
        /\ sto[ten[id].sto].dep = ten[id].pub[1]
        /\ ten[id].off + ten[id].len <= sto[ten[id].sto].size
        /\ ten[id].acc = "x" => \A other \in Ids : (ten[other].on /\ other # id) => ten[other].sto # ten[id].sto
        /\ ten[id].writer # None => proc[ten[id].writer].st # "idle"
        /\ \A q \in ten[id].standby : proc[q].st # "idle"
        /\ \A q \in ten[id].wrote : proc[q].st # "idle" /\ (proc[q].alive => ten[id].writer = q)
    /\ \A s \in Storages : sto[s].on =>
        /\ sto[s].dep \in Deployments /\ sto[s].loc \in Locs /\ sto[s].st # "none"
        /\ sto[s].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = s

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
