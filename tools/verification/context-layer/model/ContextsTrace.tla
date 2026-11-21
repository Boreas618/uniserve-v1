---------------------------- MODULE ContextsTrace ----------------------------
(***************************************************************************)
(* A run of `uniserve-core`'s `Contexts` machine checked as one behaviour  *)
(* of `Contexts` (`model/Contexts.tla`) from its initial state.            *)
(*                                                                         *)
(* Every accepted `Contexts::take` invokes the unmodified `Contexts.tla`   *)
(* action (`Admit`, `Pick`, `Forward`, `Commit`, `Discard`, `Preempt`,     *)
(* `Reclaim`, `Fault`, `Replace`, `Move`) and constrains `View'` to the    *)
(* full recorded Rust state (request phases, records, positions, groups,   *)
(* block tables, live blocks, in-flight step queues `steps`, block         *)
(* states/keys/groups, version, counters, and committed prefix history     *)
(* `ever`). TLC simultaneously tracks the ghost numerical slot values      *)
(* `bval` and checks `Safety` (C1-C6, C9 Reserved, C10 Published,          *)
(* C12 Released), `HandoffKeeps` (C7), `FaultKeeps` (C8), `Recorded`       *)
(* (C11), and postcondition `TraceAccepted`.                               *)
(***************************************************************************)
EXTENDS Contexts, ContextSafety, Sequences, TLC

CONSTANTS
    RunAt(_),    \* the run's i-th action record: [act, check, view, ...args]
    RunLength,   \* number of actions in the trace
    TraceStart   \* initial machine state as `View` states it

VARIABLE k       \* index of the next action in `Run` (1 .. RunLength + 1)

View ==
    [phase |-> phase,
     rec |-> rec,
     n |-> n,
     grp |-> grp,
     tab |-> tab,
     live |-> live,
     steps |-> steps,
     bstate |-> bstate,
     bkey |-> bkey,
     bgrp |-> bgrp,
     ver |-> ver,
     faults |-> faults,
     moves |-> moves,
     preempts |-> preempts,
     ever |-> ever]

TraceInit == Init /\ k = 1 /\ View = TraceStart

Same == UNCHANGED vars

Act(m) ==
    CASE m.act = "Admit" -> Admit(m.r)
      [] m.act = "AdmitRefused" ->
            (IF m.r \notin Requests THEN TRUE ELSE ~ENABLED Admit(m.r)) /\ Same
      [] m.act = "Pick" -> Pick(m.r)
      [] m.act = "PickRefused" ->
            (IF m.r \notin Requests
                \/ m.bound < 1
                \/ m.bound > MaxBound
                \/ phase[m.r] # "running"
                \/ Len(steps[m.r]) >= MaxInFlight
                \/ Upper(m.r) + m.bound > MaxLen
             THEN TRUE
             ELSE LET from == Upper(m.r)
                      top == from + m.bound
                      need == {x \in Appended \X StepIndices(from, top) :
                                  tab[m.r][x[1]][x[2]] = None}
                  IN ~Room(grp[m.r], Cardinality(need))) /\ Same
      [] m.act = "Forward" -> Forward(m.r)
      [] m.act = "ForwardRefused" ->
            (IF m.r \notin Requests THEN TRUE ELSE ~ENABLED Forward(m.r)) /\ Same
      [] m.act = "Commit" -> Commit(m.r)
      [] m.act = "CommitRefused" ->
            (IF m.r \notin Requests THEN TRUE ELSE ~ENABLED Commit(m.r)) /\ Same
      [] m.act = "Discard" -> Discard(m.r)
      [] m.act = "DiscardRefused" ->
            (IF m.r \notin Requests THEN TRUE ELSE ~ENABLED Discard(m.r)) /\ Same
      [] m.act = "Preempt" -> Preempt(m.r)
      [] m.act = "PreemptRefused" ->
            (IF m.r \notin Requests THEN TRUE ELSE ~ENABLED Preempt(m.r)) /\ Same
      [] m.act = "Reclaim" -> Reclaim(m.b)
      [] m.act = "ReclaimRefused" ->
            (IF m.b \notin Blocks THEN TRUE ELSE ~ENABLED Reclaim(m.b)) /\ Same
      [] m.act = "Fault" -> Fault
      [] m.act = "FaultRefused" -> ~ENABLED Fault /\ Same
      [] m.act = "Replace" -> Replace
      [] m.act = "ReplaceRefused" -> ~ENABLED Replace /\ Same
      [] m.act = "Move" -> Move(m.r, m.g)
      [] m.act = "MoveRefused" ->
            (IF m.r \notin Requests \/ m.g \notin Groups \/ m.g = grp[m.r] THEN TRUE
             ELSE ~ENABLED Move(m.r, m.g)) /\ Same
      [] m.act = "Same" -> Same

TraceNext ==
    /\ k <= RunLength
    /\ Act(RunAt(k))
    /\ RunAt(k).check => View' = RunAt(k).view
    /\ k' = k + 1

TraceSpec == TraceInit /\ [][TraceNext]_<<vars, k>>

TraceAccepted == TLCGet("stats").diameter = RunLength + 1
=============================================================================
