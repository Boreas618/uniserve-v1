--------------------------- MODULE RegistrySafety ---------------------------
(***************************************************************************)
(* Safety properties R1 to R5 of Registry.                                 *)
(***************************************************************************)
EXTENDS Registry

TypeOK ==
    /\ regTable \in [RegIds -> [Paths -> Seq(Impls)]]
    /\ usedRegs \subseteq RegIds
    /\ retiredRegs \subseteq RegIds
    /\ servingReg \in RegIds
    /\ prevReg \in RegIds \cup {NONE}
    /\ trialReg \in RegIds \cup {NONE}
    /\ updatePhase \in UpdatePhases
    /\ stepActive \in BOOLEAN
    /\ stepReg \in RegIds \cup {NONE}
    /\ stepCallRegs \subseteq RegIds
    /\ inCall \in [Instances -> BOOLEAN]
    /\ htable \in [Instances -> [Handles -> SlotValues]]
    /\ sameRoot \in [Instances -> SUBSET (Handles \X Handles)]

\* R1: Handles lent for a call (and any view derived from one) exist only while the call is
\* active, every handle names only bytes its object has, and every handle that reached the
\* backend was live, matched the interface, and was within its term.
R1_LentBound ==
    \A i \in Instances, h \in Handles :
        htable[i][h].present =>
            /\ (htable[i][h].term = "Call" => inCall[i])
            /\ (htable[i][h].origin = "Call" => inCall[i])

R1_ExtentWithin ==
    \A i \in Instances, h \in Handles :
        htable[i][h].present => Within(htable[i][h].ext, ObjExtent[htable[i][h].obj])

R1_ReachValid ==
    lastReach.present =>
        /\ lastReach.e1.present
        /\ lastReach.e1.iface = lastReach.iface
        /\ (lastReach.e1.term = "Mount" \/ lastReach.active)
        /\ (lastReach.twoArg =>
                /\ lastReach.e2.present
                /\ lastReach.e2.iface = lastReach.iface
                /\ (lastReach.e2.term = "Mount" \/ lastReach.active))

R1 == R1_LentBound /\ R1_ExtentWithin /\ R1_ReachValid

\* R2: Write access only through Access::Write (never on SharedObjs), exclusive across
\* instances/calls, and non-aliased within a single call.
R2_WriteAccess ==
    lastReach.present =>
        /\ (lastReach.a1 = "Write" =>
                lastReach.e1.present /\ lastReach.e1.access = "Write" /\ lastReach.e1.obj \notin SharedObjs)
        /\ (lastReach.twoArg /\ lastReach.a2 = "Write" =>
                lastReach.e2.present /\ lastReach.e2.access = "Write" /\ lastReach.e2.obj \notin SharedObjs)

R2_NoAlias ==
    lastReach.present /\ lastReach.twoArg /\ lastReach.aliased =>
        lastReach.a1 = "Read" /\ lastReach.a2 = "Read"

R2_ExclusiveWriter ==
    \A i1, i2 \in Instances, h1, h2 \in Handles :
        /\ htable[i1][h1].present /\ htable[i1][h1].access = "Write"
        /\ htable[i2][h2].present /\ htable[i2][h2].access = "Write"
        /\ htable[i1][h1].obj = htable[i2][h2].obj
        => i1 = i2

R2_SharedReadOnly ==
    \A i \in Instances, h \in Handles :
        htable[i][h].present /\ htable[i][h].obj \in SharedObjs =>
            htable[i][h].access = "Read"

R2 == R2_WriteAccess /\ R2_NoAlias /\ R2_ExclusiveWriter /\ R2_SharedReadOnly

\* R3: Every call within a step resolves in the same registry.
R3_StepSingleRegistry ==
    stepActive =>
        /\ servingReg = stepReg
        /\ \A r \in stepCallRegs : r = stepReg

R3 == R3_StepSingleRegistry

\* R4: No active call or call dispatched in the current step reaches a rolled-back or
\* unregistered implementation.
R4_NoRemovedCall ==
    /\ \A i \in Instances : inCall[i] => ~IsRemoved(callTarget[i])
    /\ \A c \in stepDispatches : ~IsRemoved(c)

R4 == R4_NoRemovedCall

Safety == R1 /\ R2 /\ R3 /\ R4

\* R5 (action property): Whenever Unregister removes an entry, every key that resolved
\* before still resolves afterward unless the removed registration at p covered nothing.
UnregisterAction ==
    (removedEntries' # removedEntries) =>
        \E p \in Paths :
            \A x \in Paths :
                Resolves(regTable[servingReg], x) =>
                    \/ Resolves(regTable'[servingReg'], x)
                    \/ (BestPath(regTable[servingReg], x) = p /\ ~HasCovered(regTable[servingReg], p))

R5_UnregisterFallback == [][UnregisterAction]_vars
=============================================================================
