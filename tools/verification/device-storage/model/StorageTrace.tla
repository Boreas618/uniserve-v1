---------------------------- MODULE StorageTrace -----------------------------
(***************************************************************************)
(* A run of the Storage Server checked as one behaviour of `DeviceStorage`  *)
(* from its first state. The server's trace (`storage_config.server_trace`, *)
(* `backends/storage-server/src/server/trace.rs`) records every input its   *)
(* ledger takes, with the ledger's image before it, and every other event  *)
(* (hellos, requests with their status, disconnects, the Transfer Server's *)
(* tasks, an exec) with the server's state after it. `trace.py` writes the *)
(* run as the model's steps (`Run`) with the recorded arguments:           *)
(*                                                                         *)
(*  - an input is the model's action of the same name (the step            *)
(*    `spec_take` of `core/src/device_storage/actions.rs` names), checked   *)
(*    against the ledger's image after it (`LedgerView`); an input the     *)
(*    ledger refused, which changes nothing, is a refusal of the model's   *)
(*    too: no step of the action changes the state (`Refuses`);            *)
(*  - every other event is the model's Transfer Server, task and restart   *)
(*    steps it names, checked against the server's whole recorded state    *)
(*    (`View`).                                                            *)
(*                                                                         *)
(* The run is a behaviour of the model when TLC reaches the end of the run, *)
(* which TLC checks once it searched (`Accepted`, TLC's postcondition).    *)
(*                                                                         *)
(* What the server does not see is chosen by the steps an event names: the *)
(* Transfer Server's reaping is its process's death and the reaping, a     *)
(* fence's report its process's death and the fence's end. The server's   *)
(* own tasks (a weight move's copy, which `MoveBegin` and `Relocate` state, *)
(* and a buffer pool's task, which the buffer pool's model states) are not *)
(* the model's tasks, and a restart's state (`rs`) is not compared.        *)
(***************************************************************************)
EXTENDS DeviceStorage, TLC

CONSTANTS
    RunAt(_),   \* the run's i-th step: a record [act, check, view, ...arguments]
    RunLength,  \* the number of the run's steps
    Start       \* the server's first state, as `View` states it

VARIABLE k  \* the next step of `Run`

(* A process the ledger does not hold: not started, or forgotten.          *)
AbsentProc == [st |-> "absent", e |-> 0, c |-> 0, alive |-> FALSE, shot |-> "none"]
(* A session the ledger does not hold.                                     *)
ClosedSession == [on |-> FALSE, opener |-> None, closing |-> FALSE]

(* The ledger's image as the model states it: every variable the ledger    *)
(* holds, a process the ledger forgot (`gone`) as one it never held, and a  *)
(* session without the claim it was opened under, which the ledger does    *)
(* not keep.                                                                *)
LedgerView ==
    [dep |-> dep,
     hconn |-> hconn,
     proc |-> [p \in Procs |-> IF proc[p].st \in {"idle", "gone"} THEN AbsentProc
                               ELSE [st |-> proc[p].st, e |-> proc[p].e, c |-> proc[p].c,
                                     alive |-> proc[p].alive, shot |-> shot[p]]],
     ten |-> ten,
     sto |-> sto,
     limits |-> limits,
     outsideLimits |-> outsideLimits,
     res |-> res,
     lost |-> lost,
     wonly |-> wonly,
     sess |-> [x \in Sessions |-> IF sess[x].on
                                  THEN [on |-> TRUE, opener |-> sess[x].opener, closing |-> sess[x].closing]
                                  ELSE ClosedSession],
     tsres |-> ts.res,
     room |-> room]

(* The server's state: the ledger's image, its Transfer Server's process    *)
(* (up from its hello until reaped) and connection, and each task a client  *)
(* submitted: its state (an ended one ended, whether reported or orphaned), *)
(* owner, priority and cancellation.                                       *)
View ==
    [ledger |-> LedgerView,
     ts |-> [st |-> ts.st, conn |-> ts.conn],
     task |-> [t \in Tasks |-> [st |-> IF task[t].st \in {"done", "orphan"} THEN "ended" ELSE task[t].st,
                                owner |-> task[t].owner, prio |-> task[t].prio, cancel |-> task[t].cancel]]]

TraceInit == Init /\ k = 1 /\ View = Start

Same == UNCHANGED vars

(* The model refuses what the ledger refused: no step of `A` changes the   *)
(* state.                                                                  *)
Refuses(A) == ~ENABLED (A /\ vars' # vars)

(* The copies of a key set a promotion names: those that exist.            *)
Copies(keys) == {id \in Ids : id[1] \in keys /\ Exists(id)}

(* The model's step of the ledger input `m`, as `spec_take` names it.       *)
Take(m) ==
    CASE m.in = "HeadConnect" -> HeadConnect(m.h)
      [] m.in = "HeadDisconnect" -> HeadDisconnect(m.h)
      [] m.in = "HeadMove" -> HeadMove(m.f, m.t)
      [] m.in = "Claim" -> Claim(m.h, m.cl, m.scopes, m.e, m.retire) \/ ClaimWait(m.h)
      [] m.in = "Unclaim" -> Unclaim(m.h, m.e, m.scopes)
      [] m.in = "Publish" -> Publish(m.h, m.epochs)
      [] m.in = "KeepWeights" -> KeepWeights(m.h, m.epochs, m.keys)
      [] m.in = "Launch" -> Launch(m.p, m.e, m.c)
      [] m.in = "Connect" -> Connect(m.p)
      [] m.in = "Disconnect" -> Disconnect(m.p)
      [] m.in = "Die" -> Die(m.p)
      (* A fence's exit report: its process died, unless the server saw it die before. *)
      [] m.in = "Fenced" -> IF proc[m.p].alive THEN Fenced(m.p) ELSE ShootDone(m.p)
      [] m.in = "ShootFail" -> ShootFail(m.p)
      [] m.in = "Allocate" -> \E s \in Storages : Allocate(m.p, s, m.l, m.b)
      (* The allocator makes an allocation at least the size asked (`Next`); the quota *)
      (* refuses an observed size past it, and the allocation is freed.            *)
      [] m.in = "Allocated" ->
            \/ m.b >= sto[m.s].size /\ Allocated(m.s, m.b)
            \/ ~ENABLED Allocated(m.s, m.b) /\ Unallocate(m.s)
      [] m.in = "Unallocate" -> Unallocate(m.s)
      [] m.in = "AllocateBatch" -> AllocateBatch(m.p, m.l, m.B)
      [] m.in = "AllocatedBatch" ->
            \/ AllocatedBatch(m.B)
            \/ ~ENABLED AllocatedBatch(m.B) /\ UnallocateBatch(DOMAIN m.B)
      [] m.in = "UnallocateBatch" -> UnallocateBatch(m.S)
      (* Each put lies at its storage's location; it names the storages `m.named`. *)
      [] m.in = "Put" -> Put(m.p, {<<x[1], sto[x[2]].loc, x[2], x[3], x[4]>> : x \in m.puts}, m.named)
      [] m.in = "Get" -> Get(m.p, m.ids, m.mode) \/ (m.mode = "write" /\ GetWait(m.p, m.ids))
      [] m.in = "Retain" -> Retain(m.p, m.ids)
      [] m.in = "Promote" -> \E I \in SUBSET Copies(m.keys) : Promote(m.p, I) \/ PromoteWait(m.p, I)
      [] m.in = "ReleaseWrite" -> ReleaseWrite(m.p, m.keys)
      [] m.in = "Reserve" -> Reserve(m.p, m.g, m.lim, m.items)
      [] m.in = "TsReserve" -> TsReserve(m.g, m.items)
      (* The targets a move creates, each from a source the model chooses.           *)
      [] m.in = "MoveBegin" ->
            \E src \in [m.targets -> Storages] :
                MoveBegin(m.h, {<<t, src[t], m.at[t], m.origin[t]>> : t \in m.targets})
      [] m.in = "Moved" ->
            \/ Relocate(m.src, m.tgt, m.b)
            \/ ~ENABLED Relocate(m.src, m.tgt, m.b) /\ Unallocate(m.tgt)
      (* A room is a GPU's; the ledger refuses one of a host location. *)
      [] m.in = "Calibrate" -> m.g \in Gpus /\ Calibrate(m.g, m.b)
      [] m.in = "SetOutsideLimit" -> m.g \in Gpus /\ SetOutsideLimit(m.d, m.g, m.b)
      [] m.in = "OpenSession" -> OpenSession(m.h, m.e, m.g, m.c)
      [] m.in = "CloseSession" -> CloseSession(m.h, m.k)
      [] m.in = "SessionEnd" -> SessionEnd(m.k)
      [] m.in = "Prune" -> Prune(m.procs, m.heads)
      (* The Transfer Server's connection closed: its reservations end with it. *)
      [] m.in = "TsClose" -> TsClose

(* What an event's process did that the server does not see, before it.     *)
TsOut == IF ts.alive THEN TsDie ELSE Same

Act(m) ==
    CASE m.act = "Input" -> Take(m)
      [] m.act = "Refused" -> Refuses(Take(m)) /\ Same
      [] m.act = "TsStart" -> TsStart
      [] m.act = "TsOut" -> TsOut
      [] m.act = "TsReap" -> TsReap
      [] m.act = "TsSettle" -> TsSettle
      [] m.act = "TsReport" -> TsReport(m.t)
      [] m.act = "Submit" -> Submit(m.c, m.t, m.srcs, m.dsts, m.prio, FALSE)
      [] m.act = "SubmitRefused" ->
            Refuses(\E t \in Tasks : Submit(m.c, t, m.srcs, m.dsts, m.prio, FALSE)) /\ Same
      [] m.act = "Cancel" -> Cancel(m.c, m.t)
      [] m.act = "CancelRefused" -> Refuses(\E t \in Tasks : Cancel(m.c, t)) /\ Same
      [] m.act = "BeginRestart" -> BeginRestart
      [] m.act = "Agree" -> Agree
      [] m.act = "Handover" -> Handover
      [] m.act = "Same" -> Same

TraceNext ==
    /\ k <= RunLength
    /\ Act(RunAt(k))
    /\ RunAt(k).check = "ledger" => LedgerView' = RunAt(k).view
    /\ RunAt(k).check = "all" => View' = RunAt(k).view
    /\ k' = k + 1

TraceSpec == TraceInit /\ [][TraceNext]_<<vars, k>>

(* The whole run was taken as steps of the model: TLC's longest behaviour   *)
(* has a state after every step of the run.                                 *)
Accepted == TLCGet("stats").diameter = RunLength + 1
=============================================================================
