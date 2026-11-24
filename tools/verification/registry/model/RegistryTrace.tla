---------------------------- MODULE RegistryTrace ----------------------------
(***************************************************************************)
(* A run of `evoserve-core`'s Registry, Binding, and Handles machines      *)
(* checked as one behaviour of `Registry` (`model/Registry.tla`) from its  *)
(* initial state.                                                          *)
(*                                                                         *)
(* Each record in a JSONL trace names a model action (or refused call) and *)
(* carries the machine state observed after executing the real Rust API.   *)
(* `trace.py` generates `TraceRun.tla` and runs TLC under `Hazards = {}`;  *)
(* TLC checks that every step is enabled and taken by `Registry`, that     *)
(* `View'` equals the recorded Rust state, that `Safety` (R1-R4) and       *)
(* `R5_UnregisterFallback` hold across the run, and that TLC reaches the   *)
(* end of the trace (`Accepted`).                                          *)
(***************************************************************************)
EXTENDS Registry, RegistrySafety, Sequences, TLC

CONSTANTS
    RunAt(_),   \* the run's i-th action record: [act, check, view, ...args]
    RunLength,  \* number of actions in the trace
    Start       \* initial machine state as `View` states it

VARIABLE k      \* index of the next action in `Run` (1 .. RunLength + 1)

\* What a handle names, as `Handles::info` and `Handles::check` report it (the ghost `origin` is
\* not observable).
HandleView(e) ==
    IF e.present
    THEN [present |-> TRUE, obj |-> e.obj, iface |-> e.iface, ext |-> e.ext,
          access |-> e.access, term |-> e.term]
    ELSE [present |-> FALSE, obj |-> NONE, iface |-> NONE, ext |-> <<0, 0>>,
          access |-> "Read", term |-> "Call"]

View ==
    [regTable |-> regTable,
     usedRegs |-> usedRegs,
     retiredRegs |-> retiredRegs,
     removedEntries |-> removedEntries,
     servingReg |-> servingReg,
     prevReg |-> prevReg,
     trialReg |-> trialReg,
     updatePhase |-> updatePhase,
     stepActive |-> stepActive,
     stepReg |-> stepReg,
     stepCallRegs |-> stepCallRegs,
     stepDispatches |-> stepDispatches,
     inCall |-> inCall,
     callTarget |-> callTarget,
     htable |-> [i \in Instances |-> [h \in Handles |-> HandleView(htable[i][h])]]]

TraceInit == Init /\ k = 1 /\ View = Start

Same == UNCHANGED vars

Act(m) ==
    CASE m.act = "BeginStep" -> BeginStep
      [] m.act = "EndStep" -> EndStep
      [] m.act = "Invoke" -> Invoke(m.i, m.k)
      [] m.act = "InvokeRefused" -> ~ENABLED Invoke(m.i, m.k) /\ Same
      [] m.act = "EndCall" -> EndCall(m.i)
      [] m.act = "Lend" -> Lend(m.i, m.h, m.o, m.ext, m.acc, m.t)
      [] m.act = "Derive" -> Derive(m.i, m.src, m.hNew, m.ext, m.acc)
      [] m.act = "DeriveRefused" ->
            (IF m.src \notin Handles THEN TRUE
             ELSE \A hNew \in Handles : ~ENABLED Derive(m.i, m.src, hNew, m.ext, m.acc)) /\ Same
      [] m.act = "Downgrade" -> Downgrade(m.i, m.h)
      [] m.act = "DowngradeRefused" ->
            (IF m.h \notin Handles THEN TRUE ELSE ~ENABLED Downgrade(m.i, m.h)) /\ Same
      [] m.act = "Release" -> Release(m.i, m.h)
      [] m.act = "ReleaseRefused" ->
            (IF m.h \notin Handles THEN TRUE ELSE ~ENABLED Release(m.i, m.h)) /\ Same
      [] m.act = "BaseCall1" -> BaseCall1(m.i, m.iface, m.h1, m.a1)
      [] m.act = "BaseCall1Refused" ->
            (IF m.h1 \notin Handles THEN TRUE
             ELSE ~ENABLED BaseCall1(m.i, m.iface, m.h1, m.a1)) /\ Same
      [] m.act = "BaseCall2" -> BaseCall2(m.i, m.iface, m.h1, m.a1, m.h2, m.a2)
      [] m.act = "BaseCall2Refused" ->
            (IF m.h1 \notin Handles \/ m.h2 \notin Handles THEN TRUE
             ELSE ~ENABLED BaseCall2(m.i, m.iface, m.h1, m.a1, m.h2, m.a2)) /\ Same
      [] m.act = "Prepare" -> Prepare(m.r)
      [] m.act = "Register" -> Register(m.p, m.m)
      [] m.act = "RegisterRefused" -> ~ENABLED Register(m.p, m.m) /\ Same
      [] m.act = "AbortPrepare" -> AbortPrepare
      [] m.act = "Switch" -> Switch
      [] m.act = "SwitchRefused" -> ~ENABLED Switch /\ Same
      [] m.act = "Commit" -> Commit
      [] m.act = "Rollback" -> Rollback
      [] m.act = "Unregister" -> Unregister(m.k)
      [] m.act = "UnregisterRefused" -> ~ENABLED Unregister(m.k) /\ Same
      [] m.act = "Same" -> Same

TraceNext ==
    /\ k <= RunLength
    /\ Act(RunAt(k))
    /\ RunAt(k).check => View' = RunAt(k).view
    /\ k' = k + 1

TraceSpec == TraceInit /\ [][TraceNext]_<<vars, k>>

Accepted == TLCGet("stats").diameter = RunLength + 1
=============================================================================
