---------------------------- MODULE StorageTrace -----------------------------
(***************************************************************************)
(* A run of the Storage Server checked as one behaviour of `DeviceStorage`  *)
(* from its first state. The server's trace (`storage_config.server_trace`, *)
(* `crates/storage-server/src/trace.rs`) records every event that changes   *)
(* what the model states, with the server's state after it; `trace.py`     *)
(* writes each event as the model's actions with the arguments the server  *)
(* recorded (`Run`), the last of an event's actions carrying the recorded  *)
(* state (`view`). A request the server refused is the model's refusal: no *)
(* action of the request is enabled. The run is a behaviour of the model   *)
(* when TLC reaches the end of the run, which TLC checks once it searched, *)
(* `Accepted`, TLC's postcondition.                                       *)
(*                                                                         *)
(* What the server does not see is chosen by the actions an event names:   *)
(* a worker's hello is its process's start (with the epoch and the token   *)
(* it states) and its connection; a shoot-down's end is its process's      *)
(* death and the end; the Transfer Server's reaping is its process's death *)
(* and the reaping. The Transfer Server reports a task's end only when no  *)
(* chunk of it is in flight, which a run reaches without copying any.      *)
(***************************************************************************)
EXTENDS DeviceStorage, Sequences, TLC

CONSTANTS
    RunAt(_),   \* the run's i-th action: a record [act, check, view, ...arguments]
    RunLength,  \* the number of the run's actions
    Start       \* the server's first state, as `View` states it

VARIABLE k  \* the next action of `Run`

(* The server's state as it records it: what the server holds of each       *)
(* process (its connection, epoch and token once it said hello), the        *)
(* processes a shoot-down runs for, the tensors without the history of who  *)
(* wrote them, the Transfer Server's process (up once it connected, until   *)
(* reaped), connection and reservations, and each task's state, owner,      *)
(* priority and cancellation.                                               *)
View ==
    [dep |-> dep,
     hconn |-> hconn,
     proc |-> [p \in Procs |-> IF proc[p].st \in {"idle", "launched"} THEN [st |-> "absent"]
                               ELSE [st |-> proc[p].st, e |-> proc[p].e, c |-> proc[p].c]],
     shot |-> {p \in Procs : shot[p] = "killing"},
     ten |-> [id \in Ids |-> [ten[id] EXCEPT !.wrote = {}]],
     sto |-> sto,
     limits |-> limits,
     res |-> res,
     lost |-> lost,
     wonly |-> wonly,
     ts |-> [st |-> ts.st, conn |-> ts.conn, res |-> ts.res],
     task |-> [t \in Tasks |-> [st |-> task[t].st, owner |-> task[t].owner, prio |-> task[t].prio,
                                cancel |-> task[t].cancel]],
     rs |-> rs.st]

TraceInit == Init /\ k = 1 /\ View = Start

(* A step that changes nothing: a request the model leaves out, or one the  *)
(* server refused.                                                          *)
Same == UNCHANGED vars

(* What an event's process did that the server does not see, before it.     *)
Out(p) == IF proc[p].alive THEN Die(p) ELSE Same
TsOut == IF ts.alive THEN TsDie ELSE Same

Act(m) ==
    CASE m.act = "HeadConnect" -> HeadConnect(m.c)
      [] m.act = "HeadDisconnect" -> HeadDisconnect(m.c)
      [] m.act = "Launch" -> Launch(m.c, m.e, m.token)
      [] m.act = "Connect" -> Connect(m.c)
      [] m.act = "Disconnect" -> Disconnect(m.c)
      [] m.act = "Out" -> Out(m.c)
      [] m.act = "ShootDone" -> ShootDone(m.c)
      [] m.act = "Claim" -> Claim(m.c, m.claimant, m.scopes, m.e, m.retire)
      [] m.act = "ClaimWait" -> ClaimWait(m.c)
      [] m.act = "ClaimRefused" ->
            ~ENABLED Claim(m.c, m.claimant, m.scopes, m.e, m.retire) /\ ~ENABLED ClaimWait(m.c) /\ Same
      [] m.act = "Unclaim" -> Unclaim(m.c, m.e, m.scopes)
      [] m.act = "UnclaimRefused" -> ~ENABLED Unclaim(m.c, m.e, m.scopes) /\ Same
      [] m.act = "Publish" -> Publish(m.c, m.epochs)
      [] m.act = "PublishRefused" -> ~ENABLED Publish(m.c, m.epochs) /\ Same
      [] m.act = "KeepWeights" -> KeepWeights(m.c, m.epochs, m.keys)
      [] m.act = "KeepWeightsRefused" -> ~ENABLED KeepWeights(m.c, m.epochs, m.keys) /\ Same
      [] m.act = "Retain" -> Retain(m.c, m.ids)
      [] m.act = "RetainRefused" -> ~ENABLED Retain(m.c, m.ids) /\ Same
      [] m.act = "Get" -> Get(m.c, m.ids, m.mode)
      [] m.act = "GetWait" -> GetWait(m.c, m.ids)
      [] m.act = "GetRefused" ->
            ~ENABLED Get(m.c, m.ids, m.mode) /\ (m.mode = "write" => ~ENABLED GetWait(m.c, m.ids)) /\ Same
      [] m.act = "Put" -> Put(m.c, m.puts, m.news)
      [] m.act = "PutRefused" -> ~ENABLED Put(m.c, m.puts, m.news) /\ Same
      [] m.act = "Promote" -> Promote(m.c, m.id)
      [] m.act = "PromoteWait" -> PromoteWait(m.c, m.id)
      [] m.act = "PromoteRefused" ->
            (\E id \in m.ids : ~ENABLED Promote(m.c, id) /\ ~ENABLED PromoteWait(m.c, id)) /\ Same
      [] m.act = "Release" -> ReleaseWrite(m.c, m.keys)
      [] m.act = "Reserve" -> Reserve(m.c, m.g, m.limit, m.items)
      [] m.act = "ReserveRefused" -> ~ENABLED Reserve(m.c, m.g, m.limit, m.items) /\ Same
      [] m.act = "TsReserve" -> TsReserve(m.g, m.items)
      [] m.act = "TsReserveRefused" -> ~ENABLED TsReserve(m.g, m.items) /\ Same
      [] m.act = "TsStart" -> TsStart
      [] m.act = "TsClose" -> TsClose
      [] m.act = "TsOut" -> TsOut
      [] m.act = "TsReap" -> TsReap
      [] m.act = "TsSettle" -> TsSettle
      [] m.act = "TsReport" -> TsReport(m.t)
      [] m.act = "Submit" -> Submit(m.c, m.t, m.srcs, m.dsts, m.prio, FALSE)
      [] m.act = "SubmitRefused" ->
            (\A t \in Tasks : ~ENABLED Submit(m.c, t, m.srcs, m.dsts, m.prio, FALSE)) /\ Same
      [] m.act = "Cancel" -> Cancel(m.c, m.t)
      [] m.act = "CancelRefused" -> (\A t \in Tasks : ~ENABLED Cancel(m.c, t)) /\ Same
      [] m.act = "BeginRestart" -> BeginRestart
      [] m.act = "BeginRestartRefused" -> ~ENABLED BeginRestart /\ Same
      [] m.act = "Agree" -> Agree
      [] m.act = "GiveUp" -> GiveUp
      [] m.act = "Handover" -> Handover
      [] m.act = "Same" -> Same

TraceNext ==
    /\ k <= RunLength
    /\ Act(RunAt(k))
    /\ RunAt(k).check => View' = RunAt(k).view
    /\ k' = k + 1

TraceSpec == TraceInit /\ [][TraceNext]_<<vars, k>>

(* The whole run was taken as steps of the model: TLC's longest behaviour   *)
(* has a state after every action of the run.                               *)
Accepted == TLCGet("stats").diameter = RunLength + 1
=============================================================================
