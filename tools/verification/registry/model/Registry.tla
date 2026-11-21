------------------------------ MODULE Registry ------------------------------
(***************************************************************************)
(* The design model of EvoServe's Registry machine (specs/core.md §3.1,    *)
(* §4.3, §6.2; specs/design.md §4.1, §8.2).                                *)
(*                                                                         *)
(* Models three coupled responsibilities under an arbitrary environment:   *)
(* 1. Per-instance handle tables (`lend`, `adopt`, `derive`, `downgrade`,  *)
(*    `check`/`borrow` via `BaseCall`, `release`, `end_call`).             *)
(* 2. Hierarchical path registration (`register` while preparing, longest- *)
(*    prefix `resolve`, stack-popping `unregister` falling back to covered *)
(*    registrations).                                                      *)
(* 3. Step-boundary registry lifecycle (`BeginStep`/`EndStep`, `Prepare`,  *)
(*    `AbortPrepare`, `Switch`, `Commit`, `Rollback`).                     *)
(*                                                                         *)
(* Hazards switched on by name in `Hazards` disable individual guards to   *)
(* verify that every guard is needed for R1-R5.                            *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Instances,   \* package instances
    Objects,     \* base objects
    SharedObjs,  \* subset of Objects that are read-only (weights, shared blocks)
    Interfaces,  \* interface names
    ObjIface,    \* [Objects -> Interfaces]: each object's interface
    Handles,     \* non-zero handle names
    Paths,       \* hierarchical path keys
    Depth,       \* [Paths -> Nat]: path depth (strictly increasing along Covers)
    Covers,      \* [Paths -> SUBSET Paths]: k \in Covers[p] iff p is a prefix of k
    RegIds,      \* registry generation identifiers
    InitReg,     \* initial serving registry id \in RegIds
    InitTable,   \* [Paths -> Seq(Impls)]: initial built-in registrations in InitReg
    BaseTable,   \* [Paths -> Seq(Impls)]: built-in registrations every Prepare starts from
    Impls,       \* implementation identifiers
    MaxStack,    \* bound on registrations per path (for finite TLC search; Nat in TLAPS)
    Hazards      \* set of active hazard names (empty for the design)

NONE == "none"

AccessSet == {"Read", "Write"}
HoldSet == {"Lent", "Owned"}
UpdatePhases == {"idle", "preparing", "trial"}

\* A registration entry in a sealed registry is uniquely identified by (regId, path, stackIdx).
RegEntry(r, p, idx) == <<r, p, idx>>
NoTarget == <<NONE, NONE, 0>>

\* A handle-table entry records the object, interface, access right, hold kind,
\* and ghost `origin` (whether the handle ultimately came from `lend` or `adopt`).
MakeEntry(o, iface, acc, hld, orig) ==
    [present |-> TRUE, obj |-> o, iface |-> iface, access |-> acc, hold |-> hld, origin |-> orig]

NoEntry ==
    [present |-> FALSE, obj |-> NONE, iface |-> NONE, access |-> "Read", hold |-> "Lent", origin |-> "Lent"]

LiveEntries ==
    [present : {TRUE}, obj : Objects, iface : Interfaces,
     access : AccessSet, hold : HoldSet, origin : HoldSet]

SlotValues == LiveEntries \cup {NoEntry}

NoReach ==
    [present |-> FALSE, inst |-> NONE, iface |-> NONE, twoArg |-> FALSE,
     h1 |-> NONE, a1 |-> "Read", e1 |-> NoEntry,
     h2 |-> NONE, a2 |-> "Read", e2 |-> NoEntry,
     active |-> FALSE]

AccessAllows(held, req) == (req = "Read") \/ (held = "Write")

(***************************************************************************)
(* Path resolution (isomorphic to specs/core/src/registry.rs).             *)
(***************************************************************************)

Resolves(T, k) == \E p \in Paths : k \in Covers[p] /\ Len(T[p]) > 0

IsMostSpecific(T, k, p) ==
    /\ p \in Paths
    /\ k \in Covers[p]
    /\ Len(T[p]) > 0
    /\ \A q \in Paths : (k \in Covers[q] /\ Len(T[q]) > 0) => Depth[q] <= Depth[p]

BestPath(T, k) == CHOOSE p \in Paths : IsMostSpecific(T, k, p)

HasCovered(T, p) ==
    \/ Len(T[p]) > 1
    \/ \E q \in Paths : p \in Covers[q] /\ q # p /\ Len(T[q]) > 0

PopTop(s) == SubSeq(s, 1, Len(s) - 1)

(***************************************************************************)
(* State variables.                                                        *)
(***************************************************************************)

VARIABLES
    \* Registry tables and update lifecycle.
    regTable,       \* [RegIds -> [Paths -> Seq(Impls)]]
    usedRegs,       \* SUBSET RegIds: registries allocated so far
    retiredRegs,    \* SUBSET RegIds: registries rolled back, committed-over, or aborted
    removedEntries, \* SUBSET (RegIds \X Paths \X Nat): unregistered (reg, path, idx)
    servingReg,     \* RegIds: currently active registry
    prevReg,        \* RegIds \cup {NONE}: suspended registry kept during trial
    trialReg,       \* RegIds \cup {NONE}: registry currently being prepared
    updatePhase,    \* UpdatePhases

    \* Step boundary and active calls.
    stepActive,     \* BOOLEAN: whether a step is currently in progress
    stepReg,        \* RegIds \cup {NONE}: registry pinned for the active step
    stepCallRegs,   \* SUBSET RegIds: registries resolved in during the active step
    stepDispatches, \* SUBSET (RegIds \X Paths \X Nat): entries dispatched in active step
    inCall,         \* [Instances -> BOOLEAN]: whether instance has an active call
    callTarget,     \* [Instances -> (RegIds \X Paths \X Nat) \cup {NoTarget}]

    \* Per-instance handle tables and last base call observation.
    htable,         \* [Instances -> [Handles -> SlotValues]]
    lastReach,      \* raw snapshot of the most recent BaseCall in the active step, or NoReach
    lastEvent       \* tag of the most recent notable event (for non-vacuity witnesses)

regVars == <<regTable, usedRegs, retiredRegs, removedEntries,
             servingReg, prevReg, trialReg, updatePhase>>
stepVars == <<stepActive, stepReg, stepCallRegs, stepDispatches, inCall, callTarget>>
handleVars == <<htable, lastReach>>
vars == <<regTable, usedRegs, retiredRegs, removedEntries,
          servingReg, prevReg, trialReg, updatePhase,
          stepActive, stepReg, stepCallRegs, stepDispatches, inCall, callTarget,
          htable, lastReach, lastEvent>>

IsRemoved(c) == (c[1] \in retiredRegs) \/ (c \in removedEntries)

OtherHoldsWrite(inst, o) ==
    \E j \in Instances : j # inst /\
        \E h \in Handles :
            htable[j][h].present /\ htable[j][h].obj = o /\ htable[j][h].access = "Write"

EmptyHandles == [h \in Handles |-> NoEntry]
EmptyTable == [p \in Paths |-> <<>>]

Init ==
    /\ regTable = [r \in RegIds |-> IF r = InitReg THEN InitTable ELSE EmptyTable]
    /\ usedRegs = {InitReg}
    /\ retiredRegs = {}
    /\ removedEntries = {}
    /\ servingReg = InitReg
    /\ prevReg = NONE
    /\ trialReg = NONE
    /\ updatePhase = "idle"
    /\ stepActive = FALSE
    /\ stepReg = NONE
    /\ stepCallRegs = {}
    /\ stepDispatches = {}
    /\ inCall = [i \in Instances |-> FALSE]
    /\ callTarget = [i \in Instances |-> NoTarget]
    /\ htable = [i \in Instances |-> EmptyHandles]
    /\ lastReach = NoReach
    /\ lastEvent = NONE

(***************************************************************************)
(* Step boundary and interface invocation actions.                         *)
(***************************************************************************)

BeginStep ==
    /\ ~stepActive
    /\ stepActive' = TRUE
    /\ stepReg' = servingReg
    /\ stepCallRegs' = {}
    /\ stepDispatches' = {}
    /\ lastEvent' = NONE
    /\ UNCHANGED <<regVars, inCall, callTarget, handleVars>>

EndStep ==
    /\ stepActive
    /\ \A i \in Instances : ~inCall[i]
    /\ stepActive' = FALSE
    /\ stepReg' = NONE
    /\ stepCallRegs' = {}
    /\ stepDispatches' = {}
    /\ lastReach' = NoReach
    /\ lastEvent' = NONE
    /\ UNCHANGED <<regVars, inCall, callTarget, htable>>

Invoke(i, k) ==
    /\ stepActive
    /\ ~inCall[i]
    /\ Resolves(regTable[servingReg], k)
    /\ LET p == BestPath(regTable[servingReg], k)
           idx == Len(regTable[servingReg][p])
           target == RegEntry(servingReg, p, idx)
       IN
       /\ inCall' = [inCall EXCEPT ![i] = TRUE]
       /\ callTarget' = [callTarget EXCEPT ![i] = target]
       /\ stepCallRegs' = stepCallRegs \cup {servingReg}
       /\ stepDispatches' = stepDispatches \cup {target}
       /\ lastEvent' = NONE
       /\ UNCHANGED <<regVars, stepActive, stepReg, handleVars>>

InvokeStale(i) ==
    /\ "CallRemoved" \in Hazards
    /\ stepActive
    /\ ~inCall[i]
    /\ \E target \in (removedEntries \cup (retiredRegs \X Paths \X {1})) :
        /\ inCall' = [inCall EXCEPT ![i] = TRUE]
        /\ callTarget' = [callTarget EXCEPT ![i] = target]
        /\ stepDispatches' = stepDispatches \cup {target}
        /\ lastEvent' = NONE
        /\ UNCHANGED <<regVars, stepActive, stepReg, stepCallRegs, handleVars>>

EndCall(i) ==
    /\ inCall[i]
    /\ inCall' = [inCall EXCEPT ![i] = FALSE]
    /\ callTarget' = [callTarget EXCEPT ![i] = NoTarget]
    /\ IF "NoEndCallClean" \in Hazards
       THEN UNCHANGED htable
       ELSE htable' = [htable EXCEPT ![i] =
                [h \in Handles |->
                    IF htable[i][h].present /\ htable[i][h].hold = "Lent"
                    THEN NoEntry
                    ELSE htable[i][h]]]
    /\ lastReach' = NoReach
    /\ lastEvent' = IF \E h \in Handles : htable[i][h].present /\ htable[i][h].hold = "Lent"
                    THEN "EndCallCleaned"
                    ELSE NONE
    /\ UNCHANGED <<regVars, stepActive, stepReg, stepCallRegs, stepDispatches>>

(***************************************************************************)
(* Handle table actions (isomorphic to Handles<T>).                        *)
(***************************************************************************)

Lend(i, h, o, acc) ==
    /\ inCall[i]
    /\ ~htable[i][h].present
    /\ acc = "Write" => o \notin SharedObjs
    /\ acc = "Write" => (~OtherHoldsWrite(i, o) \/ "DoubleWriteLend" \in Hazards)
    /\ htable' = [htable EXCEPT ![i][h] = MakeEntry(o, ObjIface[o], acc, "Lent", "Lent")]
    /\ lastEvent' = NONE
    /\ UNCHANGED <<regVars, stepVars, lastReach>>

Adopt(i, h, o, acc) ==
    /\ inCall[i]
    /\ ~htable[i][h].present
    /\ acc = "Write" => o \notin SharedObjs
    /\ acc = "Write" => (~OtherHoldsWrite(i, o) \/ "DoubleWriteLend" \in Hazards)
    /\ htable' = [htable EXCEPT ![i][h] = MakeEntry(o, ObjIface[o], acc, "Owned", "Owned")]
    /\ lastEvent' = NONE
    /\ UNCHANGED <<regVars, stepVars, lastReach>>

Derive(i, src, hNew) ==
    /\ inCall[i]
    /\ htable[i][src].present
    /\ ~htable[i][hNew].present
    /\ LET e == htable[i][src]
           newAcc == IF "DeriveEscalate" \in Hazards THEN "Write" ELSE e.access
           newHold == IF "DeriveOwned" \in Hazards THEN "Owned" ELSE e.hold
       IN
       /\ htable' = [htable EXCEPT ![i][hNew] =
                MakeEntry(e.obj, e.iface, newAcc, newHold, e.origin)]
       /\ lastEvent' = IF e.hold = "Lent" THEN "DeriveLent" ELSE NONE
       /\ UNCHANGED <<regVars, stepVars, lastReach>>

Downgrade(i, h) ==
    /\ inCall[i]
    /\ htable[i][h].present
    /\ LET e == htable[i][h] IN
       /\ htable' = [htable EXCEPT ![i][h] =
                MakeEntry(e.obj, e.iface, "Read", e.hold, e.origin)]
       /\ lastEvent' = IF e.access = "Write" THEN "Downgrade" ELSE NONE
       /\ UNCHANGED <<regVars, stepVars, lastReach>>

Release(i, h) ==
    /\ inCall[i]
    /\ htable[i][h].present
    /\ htable[i][h].hold = "Owned"
    /\ htable' = [htable EXCEPT ![i][h] = NoEntry]
    /\ lastEvent' = "Release"
    /\ UNCHANGED <<regVars, stepVars, lastReach>>

HandleCheckOk(i, h, iface, reqAcc) ==
    /\ (htable[i][h].present \/ "SkipHandleCheck" \in Hazards)
    /\ (htable[i][h].present => htable[i][h].iface = iface)
    /\ (htable[i][h].present =>
            (AccessAllows(htable[i][h].access, reqAcc) \/ "SkipAccessCheck" \in Hazards))

BaseCall1(i, iface, h1, a1) ==
    /\ inCall[i]
    /\ HandleCheckOk(i, h1, iface, a1)
    /\ lastReach' = [present |-> TRUE, inst |-> i, iface |-> iface, twoArg |-> FALSE,
                     h1 |-> h1, a1 |-> a1, e1 |-> htable[i][h1],
                     h2 |-> h1, a2 |-> "Read", e2 |-> htable[i][h1],
                     active |-> inCall[i]]
    /\ lastEvent' = IF a1 = "Write" THEN "BaseWrite" ELSE "BaseRead"
    /\ UNCHANGED <<regVars, stepVars, htable>>

BaseCall2(i, iface, h1, a1, h2, a2) ==
    /\ inCall[i]
    /\ HandleCheckOk(i, h1, iface, a1)
    /\ HandleCheckOk(i, h2, iface, a2)
    /\ ((h1 = h2 => (a1 = "Read" /\ a2 = "Read")) \/ "SkipAliasCheck" \in Hazards)
    /\ lastReach' = [present |-> TRUE, inst |-> i, iface |-> iface, twoArg |-> TRUE,
                     h1 |-> h1, a1 |-> a1, e1 |-> htable[i][h1],
                     h2 |-> h2, a2 |-> a2, e2 |-> htable[i][h2],
                     active |-> inCall[i]]
    /\ lastEvent' = IF h1 = h2 /\ a1 = "Read" /\ a2 = "Read" THEN "TwoArgReadSame" ELSE NONE
    /\ UNCHANGED <<regVars, stepVars, htable>>

(***************************************************************************)
(* Registry update, registration, and unregister actions.                  *)
(***************************************************************************)

Prepare(r) ==
    /\ updatePhase = "idle"
    /\ r \in RegIds \ usedRegs
    /\ regTable' = [regTable EXCEPT ![r] = BaseTable]
    /\ usedRegs' = usedRegs \cup {r}
    /\ trialReg' = r
    /\ updatePhase' = "preparing"
    /\ lastEvent' = NONE
    /\ UNCHANGED <<retiredRegs, removedEntries, servingReg, prevReg, stepVars, handleVars>>

Register(p, m) ==
    /\ updatePhase = "preparing"
    /\ trialReg \in RegIds
    /\ Len(regTable[trialReg][p]) < MaxStack
    /\ regTable' = [regTable EXCEPT ![trialReg][p] = Append(@, m)]
    /\ lastEvent' = NONE
    /\ UNCHANGED <<usedRegs, retiredRegs, removedEntries, servingReg, prevReg, trialReg,
                   updatePhase, stepVars, handleVars>>

\* AbortPrepare drops the preparing registry and releases its table.
AbortPrepare ==
    /\ updatePhase = "preparing"
    /\ regTable' = [regTable EXCEPT ![trialReg] = EmptyTable]
    /\ retiredRegs' = retiredRegs \cup {trialReg}
    /\ trialReg' = NONE
    /\ updatePhase' = "idle"
    /\ lastEvent' = NONE
    /\ UNCHANGED <<usedRegs, removedEntries, servingReg, prevReg, stepVars, handleVars>>

Switch ==
    /\ updatePhase = "preparing"
    /\ (~stepActive \/ "MidStepSwitch" \in Hazards)
    /\ prevReg' = servingReg
    /\ servingReg' = trialReg
    /\ trialReg' = NONE
    /\ updatePhase' = "trial"
    /\ lastEvent' = NONE
    /\ UNCHANGED <<regTable, usedRegs, retiredRegs, removedEntries, stepVars, handleVars>>

\* Commit retires and releases the suspended previous registry.
Commit ==
    /\ updatePhase = "trial"
    /\ ~stepActive
    /\ regTable' = [regTable EXCEPT ![prevReg] = EmptyTable]
    /\ retiredRegs' = retiredRegs \cup {prevReg}
    /\ prevReg' = NONE
    /\ updatePhase' = "idle"
    /\ lastEvent' = "Commit"
    /\ UNCHANGED <<usedRegs, removedEntries, servingReg, trialReg, stepVars, handleVars>>

\* Rollback reverts to the suspended registry and releases the trial registry.
Rollback ==
    /\ updatePhase = "trial"
    /\ (~stepActive \/ "MidStepSwitch" \in Hazards)
    /\ regTable' = [regTable EXCEPT ![servingReg] = EmptyTable]
    /\ retiredRegs' = retiredRegs \cup {servingReg}
    /\ servingReg' = prevReg
    /\ prevReg' = NONE
    /\ updatePhase' = "idle"
    /\ lastEvent' = "Rollback"
    /\ UNCHANGED <<usedRegs, removedEntries, trialReg, stepVars, handleVars>>

Unregister(k) ==
    /\ updatePhase = "idle"
    /\ ~stepActive
    /\ Resolves(regTable[servingReg], k)
    /\ LET T == regTable[servingReg]
           p == BestPath(T, k)
           idx == Len(T[p])
           newSeq == IF "UnregisterWipeAll" \in Hazards THEN <<>> ELSE PopTop(T[p])
           tag == IF Len(T[p]) > 1 THEN "UnregFallbackSame"
                  ELSE IF \E q \in Paths : p \in Covers[q] /\ q # p /\ Len(T[q]) > 0
                       THEN "UnregFallbackParent"
                       ELSE "UnregEmpty"
       IN
       /\ regTable' = [regTable EXCEPT ![servingReg][p] = newSeq]
       /\ removedEntries' = removedEntries \cup {RegEntry(servingReg, p, idx)}
       /\ lastEvent' = tag
       /\ UNCHANGED <<usedRegs, retiredRegs, servingReg, prevReg, trialReg, updatePhase,
                      stepVars, handleVars>>

StepActions ==
    \/ BeginStep
    \/ EndStep
    \/ \E i \in Instances, k \in Paths : Invoke(i, k)
    \/ \E i \in Instances : InvokeStale(i)
    \/ \E i \in Instances : EndCall(i)

HandleActions ==
    \/ \E i \in Instances, h \in Handles, o \in Objects, acc \in AccessSet :
            Lend(i, h, o, acc) \/ Adopt(i, h, o, acc)
    \/ \E i \in Instances, src \in Handles, hNew \in Handles : Derive(i, src, hNew)
    \/ \E i \in Instances, h \in Handles : Downgrade(i, h) \/ Release(i, h)
    \/ \E i \in Instances, iface \in Interfaces, h1 \in Handles, a1 \in AccessSet :
            BaseCall1(i, iface, h1, a1)
    \/ \E i \in Instances, iface \in Interfaces,
          h1 \in Handles, a1 \in AccessSet, h2 \in Handles, a2 \in AccessSet :
            BaseCall2(i, iface, h1, a1, h2, a2)

RegistryActions ==
    \/ \E r \in RegIds : Prepare(r)
    \/ \E p \in Paths, m \in Impls : Register(p, m)
    \/ AbortPrepare
    \/ Switch
    \/ Commit
    \/ Rollback
    \/ \E k \in Paths : Unregister(k)

Next == StepActions \/ HandleActions \/ RegistryActions

Spec == Init /\ [][Next]_vars
=============================================================================
