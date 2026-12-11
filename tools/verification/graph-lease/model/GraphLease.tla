----------------------------- MODULE GraphLease -----------------------------
(***************************************************************************)
(* Formal model of HLSE's `core/src/graph_lease/` state machines:          *)
(*                                                                         *)
(* 1. Graph region leases & retarget inheritance (`GraphLifecycle`):       *)
(*    An owner maps a range of device addresses and may give it back.      *)
(*    A capture records the ranges its nodes address (at their current     *)
(*    mapping epoch) and holds a lease of each; an in-place retarget       *)
(*    inherits the full lease set of the source graph. A dropped graph     *)
(*    records a point behind its last replay and returns its leases only   *)
(*    once that point is observed. A retiring range is unmapped only when  *)
(*    no lease of it is held.                                              *)
(*                                                                         *)
(* 2. Dual-generation hot-first / lazy-cold lifecycle (`GraphLifecycle`):  *)
(*    `Steady / Preparing / Trial`, hot-subset early switch, on-demand     *)
(*    cold captures during preparation (`unexamined`), isolation during    *)
(*    `Trial`, eviction on `Commit`, and preservation on `Rollback`.       *)
(*                                                                         *)
(* 3. Capture-thread coordination & lease drain (`CaptureCoordinator`):    *)
(*    Background `Work`, default `Instances`, `Stash`, cancellation,       *)
(*    `DrainGeneration` lease safety, and high-priority `Renew`            *)
(*    preemption over cold captures.                                       *)
(*                                                                         *)
(* 4. Production two-tier bipartite gates, GroupHold & five-rank lock      *)
(*    ordering (`BipartiteGate`, `ThreadLockState`, `GateSystem`):         *)
(*    Tier 1 (`Capture` vs `Plan` / `GroupHold(Eager)`), Tier 2            *)
(*    (`GroupHold` / solo `GraphLaunch` vs `DriverOp` with strict-priority *)
(*    deferral), per-device window (`DeviceWindow`), `GRAPH_DRIVER_LOCK`,  *)
(*    explicit waiting states, cross-thread `GroupHold` acquire/join/      *)
(*    leave/release, and strict five-rank wait-graph acyclicity            *)
(*    (`LaunchBarrier < DeviceWindow < CapturePlan < GraphDriver <         *)
(*     DriverGate`).                                                       *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    \* Sub-machine enable selectors (all TRUE in unbounded TLAPS proof).
    EnableLease,
    EnableLifecycle,
    EnableCapture,
    EnableGate,
    \* Lease & retarget sub-model constants.
    Ranges,
    Graphs,
    MaxReplays,
    MaxMaps,
    \* Dual-generation lifecycle sub-model constants.
    Buckets,
    MaxGen,
    \* Capture coordinator sub-model constants.
    Runners,
    WorkerBuckets,
    CaptureGens,
    \* Two-tier gate sub-model constants.
    Threads,
    MaxDepth,
    \* Active hazard names ({} for the design).
    Hazards

VARIABLES
    \* 1. Lease & retarget state (`leaseVars`)
    mapped,
    epoch,
    owned,
    gstate,
    names,
    leases,
    launched,
    observed,
    queue,
    replays,
    retargeted,
    \* 2. Dual-generation lifecycle state (`lcVars`)
    serving,
    phase,
    nextGen,
    keptGen,
    role,
    active,
    evictedUnexamined,
    \* 3. Capture coordinator state (`capVars`)
    activeWork,
    activeCold,
    queuedWork,
    defaultInst,
    stash,
    coldState,
    bgCancelled,
    retired,
    pendingDrains,
    drained,
    renewPending,
    coldCommittedGen,
    staleInstallViolation,
    renewBlockedViolation,
    \* 4. Production gate, GroupHold & five-rank wait state (`gateVars`)
    cpActiveA,
    cpActiveB,
    cpWaitA,
    cpWaitB,
    cpDeferB,
    cpPreferA,
    drActiveA,
    drActiveB,
    drWaitA,
    drWaitB,
    drDeferB,
    drPreferA,
    devWinHolder,
    graphDrvHolder,
    grpGraphHeld,
    grpGraphMembers,
    grpEagerHeld,
    grpEagerMembers,
    tEagerAcq,
    tDevWin,
    tCapDepth,
    tPlanDepth,
    tGraphDrv,
    tGraphLaunch,
    tGroupGraph,
    tGroupEager,
    tDrvDepth,
    tWait

leaseVars == <<mapped, epoch, owned, gstate, names, leases, launched, observed, queue, replays, retargeted>>
lcVars == <<serving, phase, nextGen, keptGen, role, active, evictedUnexamined>>
capVars == <<activeWork, activeCold, queuedWork, defaultInst, stash, coldState, bgCancelled, retired,
             pendingDrains, drained, renewPending, coldCommittedGen, staleInstallViolation,
             renewBlockedViolation>>
gateVars == <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
              drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
              devWinHolder, graphDrvHolder,
              grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
              tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
              tGroupGraph, tGroupEager, tDrvDepth, tWait>>
vars == <<leaseVars, lcVars, capVars, gateVars>>

BucketRoles == {"none", "pending", "held", "switched", "unexamined"}
ColdStates == {"none", "in_flight", "stashed", "failed"}
Items == [kind : {"replay", "point"}, g : Graphs]
WorkerKeys == Runners \X WorkerBuckets
MaxGateActive == Cardinality(Threads)
WaitStates == {"none", "devWin", "tier1A", "tier1B", "eagerTier1B",
               "graphDrv", "tier2A", "grpGraphTier2A", "eagerTier2A",
               "tier2DeferB", "tier2B"}

\* ---------------------------------------------------------------------------
\* Helper operators
\* ---------------------------------------------------------------------------

\* Whether any graph holds a lease of range `r`.
Leased(r) == \E g \in Graphs : r \in leases[g]

\* Whether a capture-thread generation `g` still holds any lease.
CapGenLeaseHeld(g) ==
    \/ activeWork = g
    \/ activeCold = g
    \/ g \in queuedWork
    \/ \E x \in stash : x[1] = g
    \/ \E x \in CaptureGens \X WorkerKeys : x[1] = g /\ coldState[x] = "stashed"
    \/ \E r \in Runners : defaultInst[r] = g

\* Whether asynchronous cold capture for generation `g` is permanently blocked (superseded below
\* `coldCommittedGen` or retired). `Prepare` cancels in-flight cold captures without pausing live
\* serving generations.
CapIsColdBlocked(g) ==
    \/ g < coldCommittedGen
    \/ g \in retired

\* Dual-generation lifecycle `computes_at(b, stamp)`.
LcComputesAt(b, stamp) ==
    LET base ==
            IF phase = "preparing" /\ role[b] = "switched" THEN nextGen
            ELSE IF phase = "trial" /\ role[b] \in {"pending", "held"} THEN keptGen
            ELSE serving
    IN IF stamp < base THEN stamp ELSE base

\* Newest active generation <= top holding a graph for `b` (0 if none).
LcServedGen(b, top) ==
    LET gens == {g \in 1..MaxGen : g <= top /\ <<b, g>> \in active}
    IN IF gens = {} THEN 0 ELSE CHOOSE g \in gens : \A g2 \in gens : g2 <= g

\* Dual-generation lifecycle `chosen(b, stamp)` with hazard `UnexaminedUsedAsTrial`.
LcChosen(b, stamp) ==
    LET top == LcComputesAt(b, stamp)
    IN IF /\ phase = "trial"
          /\ top = serving
          /\ role[b] = "unexamined"
          /\ "UnexaminedUsedAsTrial" \notin Hazards
       THEN IF <<b, top>> \in active THEN top ELSE 0
       ELSE LcServedGen(b, top)

\* Bipartite gate entry & strict-priority deferral predicates.
CpCanEnterA ==
    /\ (cpActiveB = 0 \/ "GateMutualExclusionBroken" \in Hazards)
    /\ ~(cpWaitB > 0 /\ ~cpPreferA)

CpCanEnterB ==
    /\ (cpActiveA = 0 \/ "GateMutualExclusionBroken" \in Hazards)
    /\ ~(cpWaitA > 0 /\ cpPreferA)

DrCanEnterA ==
    /\ (drActiveB = 0 \/ "GateMutualExclusionBroken" \in Hazards)
    /\ ~(drWaitB > 0 /\ ~drPreferA)

DrCanEnterB ==
    /\ (drActiveA = 0 \/ "GateMutualExclusionBroken" \in Hazards)
    /\ ~(drWaitA > 0 /\ drPreferA)

DrShouldDeferB == drActiveA > 0 \/ drWaitA > 0

\* Lock-rank mapping matching `core/src/graph_lease/gate.rs::LockRank`:
\*   LaunchBarrier (0) < DeviceWindow (1) < CapturePlan (2) < GraphDriver (3) < DriverGate (4).
WaitRank(w) ==
    IF w = "devWin" THEN 1
    ELSE IF w \in {"tier1A", "tier1B", "eagerTier1B"} THEN 2
    ELSE IF w = "graphDrv" THEN 3
    ELSE IF w \in {"tier2A", "grpGraphTier2A", "eagerTier2A", "tier2DeferB", "tier2B"} THEN 4
    ELSE 0

\* Whether thread `t`'s `ThreadLockState` records any lock at rank >= `r`.
THoldsAtOrAbove(t, r) ==
    LET h4 == tDrvDepth[t] > 0 \/ tGraphLaunch[t] \/ tGroupGraph[t] \/ tGroupEager[t]
        h3 == tGraphDrv[t] \/ h4
        h2 == tCapDepth[t] > 0 \/ tPlanDepth[t] > 0 \/ tEagerAcq[t] \/ h3
        h1 == tDevWin[t] \/ h2
    IN IF r = 4 THEN h4
       ELSE IF r = 3 THEN h3
       ELSE IF r = 2 THEN h2
       ELSE h1

TNeedsGraphLaunchLock(t) ==
    /\ tDrvDepth[t] = 0
    /\ tCapDepth[t] = 0
    /\ ~tGroupGraph[t]
    /\ ~tGroupEager[t]
    /\ ~tGraphLaunch[t]
    /\ ~tEagerAcq[t]

CanTryCapture(t) ==
    /\ tPlanDepth[t] = 0 /\ ~tGroupEager[t] /\ ~tEagerAcq[t]
    /\ (~THoldsAtOrAbove(t, 3) \/ "ReverseTierOrder" \in Hazards)

CanTryPlan(t) ==
    /\ tCapDepth[t] = 0 /\ ~tEagerAcq[t]
    /\ (~THoldsAtOrAbove(t, 3) \/ "ReverseTierOrder" \in Hazards)

CanTryDriverOp(t) ==
    /\ ~tGraphLaunch[t] /\ ~tGroupGraph[t] /\ ~tGroupEager[t] /\ ~tEagerAcq[t]

CanAcquireGroupGraph(t) ==
    /\ ~THoldsAtOrAbove(t, 4) /\ ~tEagerAcq[t]

CanAcquireGroupEager(t) ==
    /\ ~THoldsAtOrAbove(t, 2)

CanJoinGroupGraph(t) ==
    /\ tDrvDepth[t] = 0 /\ ~tGroupEager[t] /\ ~tGraphLaunch[t] /\ ~tEagerAcq[t]

CanJoinGroupEager(t) ==
    /\ tCapDepth[t] = 0 /\ tPlanDepth[t] = 0 /\ ~tGraphDrv[t]
    /\ ~tGraphLaunch[t] /\ ~tGroupGraph[t] /\ tDrvDepth[t] = 0 /\ ~tEagerAcq[t]

\* True physical wait-for graph (using real physical group membership `grpGraphMembers` /
\* `grpEagerMembers`, not only thread-local `ThreadLockState`, so omitting group-hold
\* participation recording produces a genuine wait-for cycle!).
WaitsOn(waiter, holder) ==
    /\ tWait[waiter] # "none"
    /\ IF tWait[waiter] = "devWin" THEN
           devWinHolder = holder
       ELSE IF tWait[waiter] \in {"tier1A", "tier1B", "eagerTier1B"} THEN
           tCapDepth[holder] > 0 \/ tPlanDepth[holder] > 0
           \/ tEagerAcq[holder] \/ holder \in grpEagerMembers
       ELSE IF tWait[waiter] = "graphDrv" THEN
           graphDrvHolder = holder
       ELSE IF tWait[waiter] \in {"tier2A", "grpGraphTier2A", "eagerTier2A", "tier2DeferB", "tier2B"} THEN
           tDrvDepth[holder] > 0 \/ tGraphLaunch[holder]
           \/ holder \in grpGraphMembers \/ holder \in grpEagerMembers
       ELSE FALSE

\* ---------------------------------------------------------------------------
\* Type Invariant
\* ---------------------------------------------------------------------------

TypeOK ==
    \* 1. Lease & retarget
    /\ mapped \in [Ranges -> BOOLEAN]
    /\ epoch \in [Ranges -> 0..MaxMaps]
    /\ owned \in [Ranges -> BOOLEAN]
    /\ gstate \in [Graphs -> {"none", "live", "dropped", "gone"}]
    /\ names \in [Graphs -> SUBSET (Ranges \X (0..MaxMaps))]
    /\ leases \in [Graphs -> SUBSET Ranges]
    /\ launched \in [Graphs -> BOOLEAN]
    /\ observed \in [Graphs -> BOOLEAN]
    /\ queue \in Seq(Items)
    /\ replays \in 0..MaxReplays
    /\ retargeted \in SUBSET Graphs
    \* 2. Dual-generation lifecycle
    /\ serving \in 1..MaxGen
    /\ phase \in {"steady", "preparing", "trial"}
    /\ nextGen \in 0..MaxGen
    /\ keptGen \in 0..MaxGen
    /\ role \in [Buckets -> BucketRoles]
    /\ active \in SUBSET (Buckets \X (1..MaxGen))
    /\ evictedUnexamined \in SUBSET (Buckets \X (1..MaxGen))
    \* 3. Capture coordinator
    /\ activeWork \in CaptureGens \cup {0}
    /\ activeCold \in CaptureGens \cup {0}
    /\ queuedWork \in SUBSET CaptureGens
    /\ defaultInst \in [Runners -> CaptureGens]
    /\ stash \in SUBSET (CaptureGens \X WorkerKeys)
    /\ coldState \in [(CaptureGens \X WorkerKeys) -> ColdStates]
    /\ bgCancelled \in SUBSET CaptureGens
    /\ retired \in SUBSET CaptureGens
    /\ pendingDrains \in SUBSET CaptureGens
    /\ drained \in SUBSET CaptureGens
    /\ renewPending \in SUBSET (Runners \X CaptureGens)
    /\ coldCommittedGen \in CaptureGens \cup {0}
    /\ staleInstallViolation \in BOOLEAN
    /\ renewBlockedViolation \in BOOLEAN
    \* 4. Production gate, GroupHold & five-rank wait state
    /\ cpActiveA \in Nat /\ cpActiveB \in Nat /\ cpWaitA \in Nat /\ cpWaitB \in Nat /\ cpDeferB \in Nat
    /\ cpPreferA \in BOOLEAN
    /\ drActiveA \in Nat /\ drActiveB \in Nat /\ drWaitA \in Nat /\ drWaitB \in Nat /\ drDeferB \in Nat
    /\ drPreferA \in BOOLEAN
    /\ devWinHolder \in Threads \cup {0}
    /\ graphDrvHolder \in Threads \cup {0}
    /\ grpGraphHeld \in BOOLEAN
    /\ grpGraphMembers \in SUBSET Threads
    /\ grpEagerHeld \in BOOLEAN
    /\ grpEagerMembers \in SUBSET Threads
    /\ tEagerAcq \in [Threads -> BOOLEAN]
    /\ tDevWin \in [Threads -> BOOLEAN]
    /\ tCapDepth \in [Threads -> 0..MaxDepth]
    /\ tPlanDepth \in [Threads -> 0..MaxDepth]
    /\ tGraphDrv \in [Threads -> BOOLEAN]
    /\ tGraphLaunch \in [Threads -> BOOLEAN]
    /\ tGroupGraph \in [Threads -> BOOLEAN]
    /\ tGroupEager \in [Threads -> BOOLEAN]
    /\ tDrvDepth \in [Threads -> 0..MaxDepth]
    /\ tWait \in [Threads -> WaitStates]

\* ---------------------------------------------------------------------------
\* Initial State
\* ---------------------------------------------------------------------------

Init ==
    \* 1. Lease & retarget
    /\ mapped = [r \in Ranges |-> TRUE]
    /\ epoch = [r \in Ranges |-> 0]
    /\ owned = [r \in Ranges |-> TRUE]
    /\ gstate = [g \in Graphs |-> "none"]
    /\ names = [g \in Graphs |-> {}]
    /\ leases = [g \in Graphs |-> {}]
    /\ launched = [g \in Graphs |-> FALSE]
    /\ observed = [g \in Graphs |-> FALSE]
    /\ queue = << >>
    /\ replays = 0
    /\ retargeted = {}
    \* 2. Dual-generation lifecycle
    /\ serving = 1
    /\ phase = "steady"
    /\ nextGen = 0
    /\ keptGen = 0
    /\ role = [b \in Buckets |-> "none"]
    /\ active = {}
    /\ evictedUnexamined = {}
    \* 3. Capture coordinator
    /\ activeWork = 0
    /\ activeCold = 0
    /\ queuedWork = {}
    /\ defaultInst = [r \in Runners |-> IF CaptureGens = {} THEN 1 ELSE CHOOSE g \in CaptureGens : \A g2 \in CaptureGens : g <= g2]
    /\ stash = {}
    /\ coldState = [x \in CaptureGens \X WorkerKeys |-> "none"]
    /\ bgCancelled = {}
    /\ retired = {}
    /\ pendingDrains = {}
    /\ drained = {}
    /\ renewPending = {}
    /\ coldCommittedGen = 0
    /\ staleInstallViolation = FALSE
    /\ renewBlockedViolation = FALSE
    \* 4. Production gate, GroupHold & five-rank wait state
    /\ cpActiveA = 0 /\ cpActiveB = 0 /\ cpWaitA = 0 /\ cpWaitB = 0 /\ cpDeferB = 0 /\ cpPreferA = TRUE
    /\ drActiveA = 0 /\ drActiveB = 0 /\ drWaitA = 0 /\ drWaitB = 0 /\ drDeferB = 0 /\ drPreferA = TRUE
    /\ devWinHolder = 0
    /\ graphDrvHolder = 0
    /\ grpGraphHeld = FALSE /\ grpGraphMembers = {}
    /\ grpEagerHeld = FALSE /\ grpEagerMembers = {}
    /\ tEagerAcq = [t \in Threads |-> FALSE]
    /\ tDevWin = [t \in Threads |-> FALSE]
    /\ tCapDepth = [t \in Threads |-> 0]
    /\ tPlanDepth = [t \in Threads |-> 0]
    /\ tGraphDrv = [t \in Threads |-> FALSE]
    /\ tGraphLaunch = [t \in Threads |-> FALSE]
    /\ tGroupGraph = [t \in Threads |-> FALSE]
    /\ tGroupEager = [t \in Threads |-> FALSE]
    /\ tDrvDepth = [t \in Threads |-> 0]
    /\ tWait = [t \in Threads |-> "none"]

\* ===========================================================================
\* PART 1: Graph Region Leases & Retarget Inheritance
\* ===========================================================================

Capture(g, S) ==
    /\ EnableLease
    /\ gstate[g] = "none"
    /\ S # {}
    /\ \A r \in S : mapped[r] /\ owned[r]
    /\ gstate' = [gstate EXCEPT ![g] = "live"]
    /\ names' = [names EXCEPT ![g] = {<<r, epoch[r]>> : r \in S}]
    /\ leases' = [leases EXCEPT ![g] =
                    IF "MissingLease" \in Hazards THEN S \ {CHOOSE r \in S : TRUE} ELSE S]
    /\ UNCHANGED <<mapped, epoch, owned, launched, observed, queue, replays, retargeted>>
    /\ UNCHANGED <<lcVars, capVars, gateVars>>

\* In-place retargeting of live graph `src` into fresh graph `dst`: inherits all addressed
\* ranges and all live leases of `src`. Hazard `RetargetDropsLease`: drops the leases.
Retarget(src, dst) ==
    /\ EnableLease
    /\ src # dst
    /\ gstate[src] = "live"
    /\ gstate[dst] = "none"
    /\ gstate' = [gstate EXCEPT ![dst] = "live"]
    /\ names' = [names EXCEPT ![dst] = names[src]]
    /\ leases' = [leases EXCEPT ![dst] =
                    IF "RetargetDropsLease" \in Hazards THEN {} ELSE leases[src]]
    /\ retargeted' = retargeted \cup {dst}
    /\ UNCHANGED <<mapped, epoch, owned, launched, observed, queue, replays>>
    /\ UNCHANGED <<lcVars, capVars, gateVars>>

Launch(g) ==
    /\ EnableLease
    /\ gstate[g] = "live"
    /\ replays < MaxReplays
    /\ queue' = Append(queue, [kind |-> "replay", g |-> g])
    /\ launched' = [launched EXCEPT ![g] = TRUE]
    /\ replays' = replays + 1
    /\ UNCHANGED <<mapped, epoch, owned, gstate, names, leases, observed, retargeted>>
    /\ UNCHANGED <<lcVars, capVars, gateVars>>

Drop(g) ==
    /\ EnableLease
    /\ gstate[g] = "live"
    /\ gstate' = [gstate EXCEPT ![g] = "dropped"]
    /\ IF launched[g]
          THEN /\ queue' = Append(queue, [kind |-> "point", g |-> g])
               /\ UNCHANGED observed
          ELSE /\ observed' = [observed EXCEPT ![g] = TRUE]
               /\ UNCHANGED queue
    /\ UNCHANGED <<mapped, epoch, owned, names, leases, launched, replays, retargeted>>
    /\ UNCHANGED <<lcVars, capVars, gateVars>>

Pass ==
    /\ EnableLease
    /\ queue # << >>
    /\ LET item == Head(queue) IN
          observed' = IF item.kind = "point"
                         THEN [observed EXCEPT ![item.g] = TRUE]
                         ELSE observed
    /\ queue' = Tail(queue)
    /\ UNCHANGED <<mapped, epoch, owned, gstate, names, leases, launched, replays, retargeted>>
    /\ UNCHANGED <<lcVars, capVars, gateVars>>

Return(g) ==
    /\ EnableLease
    /\ gstate[g] = "dropped"
    /\ observed[g] \/ "EarlyDrop" \in Hazards
    /\ gstate' = [gstate EXCEPT ![g] = "gone"]
    /\ names' = [names EXCEPT ![g] = {}]
    /\ leases' = [leases EXCEPT ![g] = {}]
    /\ UNCHANGED <<mapped, epoch, owned, launched, observed, queue, replays, retargeted>>
    /\ UNCHANGED <<lcVars, capVars, gateVars>>

GiveBack(r) ==
    /\ EnableLease
    /\ mapped[r] /\ owned[r]
    /\ owned' = [owned EXCEPT ![r] = FALSE]
    /\ UNCHANGED <<mapped, epoch, gstate, names, leases, launched, observed, queue, replays, retargeted>>
    /\ UNCHANGED <<lcVars, capVars, gateVars>>

Release(r) ==
    /\ EnableLease
    /\ mapped[r] /\ ~owned[r]
    /\ ~Leased(r) \/ "IgnoreLeases" \in Hazards
    /\ mapped' = [mapped EXCEPT ![r] = FALSE]
    /\ UNCHANGED <<epoch, owned, gstate, names, leases, launched, observed, queue, replays, retargeted>>
    /\ UNCHANGED <<lcVars, capVars, gateVars>>

Remap(r) ==
    /\ EnableLease
    /\ ~mapped[r]
    /\ epoch[r] < MaxMaps
    /\ mapped' = [mapped EXCEPT ![r] = TRUE]
    /\ epoch' = [epoch EXCEPT ![r] = @ + 1]
    /\ owned' = [owned EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<gstate, names, leases, launched, observed, queue, replays, retargeted>>
    /\ UNCHANGED <<lcVars, capVars, gateVars>>

\* ===========================================================================
\* PART 2: Dual-Generation Hot-First / Lazy-Cold Bucket Lifecycle
\* ===========================================================================

\* Install a bucket under steady serving (initial warm-up or background cold capture).
LcInstallSteady(b) ==
    /\ EnableLifecycle
    /\ phase = "steady"
    /\ <<b, serving>> \notin active
    /\ active' = active \cup {<<b, serving>>}
    /\ UNCHANGED <<serving, phase, nextGen, keptGen, role, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* Begin preparing generation `n > serving` over examined subset `E \subseteq Buckets`.
LcPrepare(n, E) ==
    /\ EnableLifecycle
    /\ phase = "steady"
    /\ n \in 1..MaxGen /\ n > serving
    /\ phase' = "preparing"
    /\ nextGen' = n
    /\ keptGen' = 0
    /\ role' = [b \in Buckets |-> IF b \in E THEN "pending" ELSE "none"]
    /\ UNCHANGED <<serving, active, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* Background capture installs examined bucket `b` for the preparing or trial generation.
LcInstallBg(b, g) ==
    /\ EnableLifecycle
    /\ role[b] = "pending"
    /\ \/ (phase = "preparing" /\ g = nextGen)
       \/ (phase = "trial" /\ g = serving)
    /\ role' = [role EXCEPT ![b] = "held"]
    /\ active' = active \cup {<<b, g>>}
    /\ UNCHANGED <<serving, phase, nextGen, keptGen, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* On-demand cold capture during `Preparing` or `Trial` (for serving, next, or kept).
LcInstallOnDemand(b, g) ==
    /\ EnableLifecycle
    /\ <<b, g>> \notin active
    /\ \/ /\ phase = "preparing" /\ g = serving
          /\ role' = IF role[b] = "none" THEN [role EXCEPT ![b] = "unexamined"] ELSE role
       \/ /\ phase = "preparing" /\ g = nextGen
          /\ role' = IF role[b] = "pending" THEN [role EXCEPT ![b] = "held"] ELSE role
       \/ /\ phase = "trial" /\ g = serving
          /\ role' = [role EXCEPT ![b] = "none"]
       \/ /\ phase = "trial" /\ g = keptGen
          /\ UNCHANGED role
    /\ active' = active \cup {<<b, g>>}
    /\ UNCHANGED <<serving, phase, nextGen, keptGen, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* Switch an installed examined bucket ahead (hot subset) or release a held bucket during trial.
LcSwitchBucket(b) ==
    /\ EnableLifecycle
    /\ role[b] = "held"
    /\ \/ /\ phase = "preparing"
          /\ role' = [role EXCEPT ![b] = "switched"]
       \/ /\ phase = "trial"
          /\ role' = [role EXCEPT ![b] = "none"]
    /\ UNCHANGED <<serving, phase, nextGen, keptGen, active, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* Switch whole into `Trial` once the hot subset is switched; switched buckets leave `role` while
\* pending, held, and unexamined buckets retain their role.
LcSwitch ==
    /\ EnableLifecycle
    /\ phase = "preparing"
    /\ keptGen' = serving
    /\ serving' = nextGen
    /\ phase' = "trial"
    /\ nextGen' = 0
    /\ role' = [b \in Buckets |-> IF role[b] = "switched" THEN "none" ELSE role[b]]
    /\ UNCHANGED <<active, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* Commit `Trial`: requires no bucket with role `"pending"`. Evicts superseded graphs AND
\* unexamined older-gen cold buckets. Hazard `UnexaminedLeakedAtCommit`: omits evicting unexamined
\* older-gen buckets.
LcCommit ==
    /\ EnableLifecycle
    /\ phase = "trial"
    /\ \A b \in Buckets : role[b] # "pending"
    /\ LET superseded == {x \in active : \E y \in active : y[1] = x[1] /\ y[2] > x[2]}
           staleUnex  == {x \in active : role[x[1]] = "unexamined" /\ x[2] # serving}
           evicted    == IF "UnexaminedLeakedAtCommit" \in Hazards
                         THEN superseded
                         ELSE superseded \cup staleUnex
       IN /\ active' = active \ evicted
          /\ evictedUnexamined' = evictedUnexamined \cup staleUnex
    /\ phase' = "steady"
    /\ nextGen' = 0
    /\ keptGen' = 0
    /\ role' = [b \in Buckets |-> "none"]
    /\ UNCHANGED <<serving>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* Rollback `Preparing` or `Trial`: drops only the rolled-back generation's graphs, preserving
\* all kept-generation graphs including `unexamined` cold buckets.
LcRollback ==
    /\ EnableLifecycle
    /\ phase \in {"preparing", "trial"}
    /\ LET target == IF phase = "preparing" THEN nextGen ELSE serving
           restored == IF phase = "preparing" THEN serving ELSE keptGen
       IN /\ serving' = restored
          /\ active' = {x \in active : x[2] # target}
    /\ phase' = "steady"
    /\ nextGen' = 0
    /\ keptGen' = 0
    /\ role' = [b \in Buckets |-> "none"]
    /\ UNCHANGED evictedUnexamined
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* ===========================================================================
\* PART 3: Capture-Thread Coordinator & Lease Drain
\* ===========================================================================

CapSubmitWork(g) ==
    /\ EnableCapture
    /\ g \in CaptureGens
    /\ g \notin bgCancelled /\ g \notin retired /\ g \notin drained
    /\ g \notin queuedWork /\ activeWork # g
    /\ queuedWork' = queuedWork \cup {g}
    /\ UNCHANGED <<activeWork, activeCold, defaultInst, stash, coldState, bgCancelled, retired,
                   pendingDrains, drained, renewPending, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

CapCancelBgOlder(next) ==
    /\ EnableCapture
    /\ next \in CaptureGens
    /\ LET older == {g \in CaptureGens : g < next}
       IN /\ bgCancelled' = bgCancelled \cup older
          /\ queuedWork' = queuedWork \ older
          /\ stash' = {x \in stash : x[1] \notin older}
    /\ UNCHANGED <<activeWork, activeCold, defaultInst, coldState, retired, pendingDrains, drained,
                   renewPending, coldCommittedGen, staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

CapCancelAndDrain(g) ==
    /\ EnableCapture
    /\ g \in CaptureGens
    /\ g \notin drained
    /\ bgCancelled' = bgCancelled \cup {g}
    /\ retired' = retired \cup {g}
    /\ queuedWork' = queuedWork \ {g}
    /\ stash' = {x \in stash : x[1] # g}
    /\ coldState' = [x \in CaptureGens \X WorkerKeys |->
                        IF x[1] = g THEN "none" ELSE coldState[x]]
    /\ renewPending' = {p \in renewPending : p[2] # g}
    /\ pendingDrains' = pendingDrains \cup {g}
    /\ UNCHANGED <<activeWork, activeCold, defaultInst, drained, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

CapEnqueueRenew(r, g) ==
    /\ EnableCapture
    /\ r \in Runners /\ g \in CaptureGens
    /\ g \notin retired /\ g \notin drained
    /\ <<r, g>> \notin renewPending
    /\ renewPending' = renewPending \cup {<<r, g>>}
    /\ UNCHANGED <<activeWork, activeCold, queuedWork, defaultInst, stash, coldState, bgCancelled,
                   retired, pendingDrains, drained, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* High-priority `Renew` executes immediately, preempting cold background captures.
CapRunRenew(r, g) ==
    /\ EnableCapture
    /\ <<r, g>> \in renewPending
    /\ renewPending' = renewPending \ {<<r, g>>}
    /\ defaultInst' = [defaultInst EXCEPT ![r] = g]
    /\ UNCHANGED <<activeWork, activeCold, queuedWork, stash, coldState, bgCancelled, retired,
                   pendingDrains, drained, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Complete a pending `DrainGeneration(g)` once all capture-thread leases of `g` are zero.
\* Hazard `DrainBeforeWorkDropped`: completes drain even while `activeWork = g` or `activeCold = g`.
CapCompleteDrain(g) ==
    /\ EnableCapture
    /\ g \in pendingDrains /\ g \in retired
    /\ ~CapGenLeaseHeld(g) \/ "DrainBeforeWorkDropped" \in Hazards
    /\ pendingDrains' = pendingDrains \ {g}
    /\ drained' = drained \cup {g}
    /\ UNCHANGED <<activeWork, activeCold, queuedWork, defaultInst, stash, coldState, bgCancelled,
                   retired, renewPending, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Start queued background work. Guard: never runs when `renewPending # {}`.
\* Hazard `ColdCaptureBlocksRenew`: skips checking `renewPending = {}`.
CapStartBgWork(g) ==
    /\ EnableCapture
    /\ activeWork = 0
    /\ g \in queuedWork
    /\ renewPending = {} \/ "ColdCaptureBlocksRenew" \in Hazards
    /\ activeWork' = g
    /\ queuedWork' = queuedWork \ {g}
    /\ renewBlockedViolation' = (renewBlockedViolation \/ renewPending # {})
    /\ UNCHANGED <<activeCold, defaultInst, stash, coldState, bgCancelled, retired, pendingDrains,
                   drained, renewPending, coldCommittedGen, staleInstallViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Advance one background bucket of `activeWork`, stashing it unless cancelled.
\* Hazard `StaleBackgroundInstall`: stashes/installs even when `activeWork \in bgCancelled`.
\* Hazard `ColdCaptureBlocksRenew`: advances background bucket even while `renewPending # {}`.
CapFinishBgBucket(k) ==
    /\ EnableCapture
    /\ activeWork # 0
    /\ k \in WorkerKeys
    /\ renewPending = {} \/ "ColdCaptureBlocksRenew" \in Hazards
    /\ renewBlockedViolation' = (renewBlockedViolation \/ renewPending # {})
    /\ IF activeWork \in bgCancelled
       THEN IF "StaleBackgroundInstall" \in Hazards
            THEN /\ stash' = stash \cup {<<activeWork, k>>}
                 /\ staleInstallViolation' = TRUE
            ELSE /\ UNCHANGED <<stash, staleInstallViolation>>
       ELSE /\ stash' = stash \cup {<<activeWork, k>>}
            /\ UNCHANGED staleInstallViolation
    /\ UNCHANGED <<activeWork, activeCold, queuedWork, defaultInst, coldState, bgCancelled,
                   retired, pendingDrains, drained, renewPending, coldCommittedGen>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

CapFinishActiveWork ==
    /\ EnableCapture
    /\ activeWork # 0
    /\ activeWork' = 0
    /\ UNCHANGED <<activeCold, queuedWork, defaultInst, stash, coldState, bgCancelled, retired,
                   pendingDrains, drained, renewPending, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

CapTakeForInstall(g, k) ==
    /\ EnableCapture
    /\ <<g, k>> \in stash
    /\ stash' = stash \ {<<g, k>>}
    /\ staleInstallViolation' = (staleInstallViolation \/ (g \in bgCancelled))
    /\ UNCHANGED <<activeWork, activeCold, queuedWork, defaultInst, coldState, bgCancelled,
                   retired, pendingDrains, drained, renewPending, coldCommittedGen,
                   renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Cancel only currently in-flight and stashed cold captures strictly older than `below` (on
\* `Prepare(below)`) without pausing new cold captures on the live serving epoch. Deterministic
\* `"failed"` tombstones on `< below` are preserved.
CapCancelInFlightCold(below) ==
    /\ EnableCapture
    /\ below \in CaptureGens
    /\ \E x \in CaptureGens \X WorkerKeys : x[1] < below /\ coldState[x] \in {"in_flight", "stashed"}
    /\ coldState' = [x \in CaptureGens \X WorkerKeys |->
                        IF x[1] < below /\ coldState[x] \in {"in_flight", "stashed"}
                        THEN "none"
                        ELSE coldState[x]]
    /\ UNCHANGED <<activeWork, activeCold, queuedWork, defaultInst, stash, bgCancelled, retired,
                   pendingDrains, drained, renewPending, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Permanently advance `coldCommittedGen` on `Commit(g)`, purging all cold state `< g`.
\* Hazard `StaleColdStash`: omits purging older stashed cold graphs on commit.
CapCommitCold(g) ==
    /\ EnableCapture
    /\ g \in CaptureGens
    /\ g > coldCommittedGen
    /\ coldCommittedGen' = g
    /\ coldState' = IF "StaleColdStash" \in Hazards
                    THEN coldState
                    ELSE [x \in CaptureGens \X WorkerKeys |->
                             IF x[1] < g THEN "none" ELSE coldState[x]]
    /\ UNCHANGED <<activeWork, activeCold, queuedWork, defaultInst, stash, bgCancelled, retired,
                   pendingDrains, drained, renewPending,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Admit a new asynchronous cold capture for `(g, k)`.
CapTryStartCold(g, k) ==
    /\ EnableCapture
    /\ g \in CaptureGens /\ k \in WorkerKeys
    /\ ~CapIsColdBlocked(g)
    /\ coldState[<<g, k>>] = "none"
    /\ <<g, k>> \notin stash
    /\ coldState' = [coldState EXCEPT ![<<g, k>>] = "in_flight"]
    /\ UNCHANGED <<activeWork, activeCold, queuedWork, defaultInst, stash, bgCancelled, retired,
                   pendingDrains, drained, renewPending, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Mark `g` actively executing a cold capture on the capture thread (blocks drain until drop).
CapBeginActiveCold(g) ==
    /\ EnableCapture
    /\ activeCold = 0
    /\ g \in CaptureGens
    /\ ~CapIsColdBlocked(g) /\ g \notin drained
    /\ \E k \in WorkerKeys : coldState[<<g, k>>] = "in_flight"
    /\ activeCold' = g
    /\ UNCHANGED <<activeWork, queuedWork, defaultInst, stash, coldState, bgCancelled, retired,
                   pendingDrains, drained, renewPending, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Mark active cold capture finished and dropped on the capture thread.
CapFinishActiveCold ==
    /\ EnableCapture
    /\ activeCold # 0
    /\ activeCold' = 0
    /\ UNCHANGED <<activeWork, queuedWork, defaultInst, stash, coldState, bgCancelled, retired,
                   pendingDrains, drained, renewPending, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Settle an in-flight cold capture (`stashed`, `retryable` OOM without tombstone, deterministic
\* `failed` tombstone, or `cancelled`).
CapFinishCold(g, k, outcome) ==
    /\ EnableCapture
    /\ g \in CaptureGens /\ k \in WorkerKeys
    /\ coldState[<<g, k>>] = "in_flight"
    /\ outcome \in {"stashed", "retryable", "failed", "cancelled"}
    /\ coldState' = [coldState EXCEPT ![<<g, k>>] =
                        IF outcome = "stashed" /\ ~CapIsColdBlocked(g) THEN "stashed"
                        ELSE IF outcome = "failed" /\ ~CapIsColdBlocked(g) THEN "failed"
                        ELSE "none"]
    /\ UNCHANGED <<activeWork, activeCold, queuedWork, defaultInst, stash, bgCancelled, retired,
                   pendingDrains, drained, renewPending, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Worker pops a stashed cold graph for Phase-1 staging or direct installation.
CapTakeColdForInstall(g, k) ==
    /\ EnableCapture
    /\ g \in CaptureGens /\ k \in WorkerKeys
    /\ coldState[<<g, k>>] = "stashed"
    /\ coldState' = [coldState EXCEPT ![<<g, k>>] = "none"]
    /\ UNCHANGED <<activeWork, activeCold, queuedWork, defaultInst, stash, bgCancelled, retired,
                   pendingDrains, drained, renewPending, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Discard an in-flight or stashed cold capture (tombstoning `"failed"` only when `permanent = TRUE`).
CapDiscardCold(g, k, permanent) ==
    /\ EnableCapture
    /\ g \in CaptureGens /\ k \in WorkerKeys
    /\ permanent \in BOOLEAN
    /\ coldState[<<g, k>>] \in {"in_flight", "stashed"}
    /\ coldState' = [coldState EXCEPT ![<<g, k>>] = IF permanent THEN "failed" ELSE "none"]
    /\ UNCHANGED <<activeWork, activeCold, queuedWork, defaultInst, stash, bgCancelled, retired,
                   pendingDrains, drained, renewPending, coldCommittedGen,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* ===========================================================================
\* PART 4: Production Gates, GroupHold, Explicit Waiting & Five-Rank Order
\* ===========================================================================

\* --- Rank 1: Per-device window lock (`private::lock_device_window`) ---

GateBeginWaitDevWin(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ ~THoldsAtOrAbove(t, 1)
    /\ devWinHolder # 0
    /\ tWait' = [tWait EXCEPT ![t] = "devWin"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateEnterDevWin(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ devWinHolder = 0
    /\ \/ tWait[t] = "devWin"
       \/ (tWait[t] = "none" /\ ~THoldsAtOrAbove(t, 1))
    /\ devWinHolder' = t
    /\ tDevWin' = [tDevWin EXCEPT ![t] = TRUE]
    /\ tWait' = [tWait EXCEPT ![t] = "none"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateExitDevWin(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ devWinHolder = t /\ tDevWin[t]
    /\ devWinHolder' = 0
    /\ tDevWin' = [tDevWin EXCEPT ![t] = FALSE]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

\* --- Rank 2 Side A: Tier 1 Stream Capture (`CAPTURE_PLAN_GATE` Side A) ---

GateBeginWaitCapture(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ tCapDepth[t] = 0
    /\ CanTryCapture(t)
    /\ ~CpCanEnterA
    /\ cpWaitA' = cpWaitA + 1
    /\ cpPreferA' = IF cpActiveB > 0 THEN TRUE ELSE cpPreferA
    /\ tWait' = [tWait EXCEPT ![t] = "tier1A"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitB, cpDeferB,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateEnterCapture(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tCapDepth[t] < MaxDepth
    /\ \/ /\ tWait[t] = "tier1A"
          /\ tCapDepth[t] = 0
          /\ CpCanEnterA
          /\ cpWaitA > 0
          /\ cpWaitA' = cpWaitA - 1
          /\ cpActiveA' = cpActiveA + 1
          /\ cpPreferA' = IF cpWaitA = 1 /\ cpWaitB > 0 THEN FALSE ELSE cpPreferA
          /\ tCapDepth' = [tCapDepth EXCEPT ![t] = 1]
          /\ tWait' = [tWait EXCEPT ![t] = "none"]
       \/ /\ tWait[t] = "none"
          /\ CanTryCapture(t)
          /\ (tCapDepth[t] > 0 \/ CpCanEnterA)
          /\ cpWaitA' = cpWaitA
          /\ cpActiveA' = IF tCapDepth[t] = 0 THEN cpActiveA + 1 ELSE cpActiveA
          /\ cpPreferA' = IF tCapDepth[t] = 0 /\ cpWaitA = 0 /\ cpWaitB > 0 THEN FALSE ELSE cpPreferA
          /\ tCapDepth' = [tCapDepth EXCEPT ![t] = @ + 1]
          /\ tWait' = tWait
    /\ UNCHANGED <<cpActiveB, cpWaitB, cpDeferB,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateExitCapture(t) ==
    /\ EnableGate
    /\ t \in Threads /\ tWait[t] = "none" /\ tCapDepth[t] > 0
    /\ LET release == tCapDepth[t] = 1
       IN /\ tCapDepth' = [tCapDepth EXCEPT ![t] = @ - 1]
          /\ cpActiveA' = IF release /\ cpActiveA > 0 THEN cpActiveA - 1 ELSE cpActiveA
          /\ cpPreferA' = IF release /\ cpActiveA = 1
                          THEN IF cpWaitB > 0 THEN FALSE
                               ELSE IF cpWaitA > 0 THEN TRUE
                               ELSE cpPreferA
                          ELSE cpPreferA
    /\ UNCHANGED <<cpActiveB, cpWaitA, cpWaitB, cpDeferB,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

\* --- Rank 2 Side B: Tier 1 Plan / Library Load (`CAPTURE_PLAN_GATE` Side B) ---

GateBeginWaitPlan(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ tPlanDepth[t] = 0
    /\ CanTryPlan(t)
    /\ ~CpCanEnterB
    /\ cpWaitB' = cpWaitB + 1
    /\ cpPreferA' = IF cpActiveA > 0 THEN FALSE ELSE cpPreferA
    /\ tWait' = [tWait EXCEPT ![t] = "tier1B"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpDeferB,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateEnterPlan(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tPlanDepth[t] < MaxDepth
    /\ \/ /\ tWait[t] = "tier1B"
          /\ tPlanDepth[t] = 0
          /\ CpCanEnterB
          /\ cpWaitB > 0
          /\ cpWaitB' = cpWaitB - 1
          /\ cpActiveB' = cpActiveB + 1
          /\ cpPreferA' = IF cpWaitB = 1 /\ cpWaitA > 0 THEN TRUE ELSE cpPreferA
          /\ tPlanDepth' = [tPlanDepth EXCEPT ![t] = 1]
          /\ tWait' = [tWait EXCEPT ![t] = "none"]
       \/ /\ tWait[t] = "none"
          /\ CanTryPlan(t)
          /\ (tPlanDepth[t] > 0 \/ CpCanEnterB)
          /\ cpWaitB' = cpWaitB
          /\ cpActiveB' = IF tPlanDepth[t] = 0 THEN cpActiveB + 1 ELSE cpActiveB
          /\ cpPreferA' = IF tPlanDepth[t] = 0 /\ cpWaitB = 0 /\ cpWaitA > 0 THEN TRUE ELSE cpPreferA
          /\ tPlanDepth' = [tPlanDepth EXCEPT ![t] = @ + 1]
          /\ tWait' = tWait
    /\ UNCHANGED <<cpActiveA, cpWaitA, cpDeferB,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateExitPlan(t) ==
    /\ EnableGate
    /\ t \in Threads /\ tWait[t] = "none" /\ tPlanDepth[t] > 0
    /\ LET release == tPlanDepth[t] = 1
       IN /\ tPlanDepth' = [tPlanDepth EXCEPT ![t] = @ - 1]
          /\ cpActiveB' = IF release /\ cpActiveB > 0 THEN cpActiveB - 1 ELSE cpActiveB
          /\ cpPreferA' = IF release /\ cpActiveB = 1 /\ cpWaitA > 0 THEN TRUE ELSE cpPreferA
    /\ UNCHANGED <<cpActiveA, cpWaitA, cpWaitB, cpDeferB,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

\* --- Rank 3: Process-wide `GRAPH_DRIVER_LOCK` ---

GateBeginWaitGraphDrv(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ ~THoldsAtOrAbove(t, 3)
    /\ ~tEagerAcq[t]
    /\ graphDrvHolder # 0
    /\ tWait' = [tWait EXCEPT ![t] = "graphDrv"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateEnterGraphDrv(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ graphDrvHolder = 0
    /\ \/ tWait[t] = "graphDrv"
       \/ (tWait[t] = "none" /\ ~THoldsAtOrAbove(t, 3) /\ ~tEagerAcq[t])
    /\ graphDrvHolder' = t
    /\ tGraphDrv' = [tGraphDrv EXCEPT ![t] = TRUE]
    /\ tWait' = [tWait EXCEPT ![t] = "none"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateExitGraphDrv(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ graphDrvHolder = t /\ tGraphDrv[t]
    /\ graphDrvHolder' = 0
    /\ tGraphDrv' = [tGraphDrv EXCEPT ![t] = FALSE]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

\* --- Rank 4 Side A (solo): `enter_graph_launch` ---

GateBeginWaitGraphLaunch(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ TNeedsGraphLaunchLock(t)
    /\ ~DrCanEnterA
    /\ drWaitA' = drWaitA + 1
    /\ drPreferA' = IF drActiveB > 0 THEN TRUE ELSE drPreferA
    /\ tWait' = [tWait EXCEPT ![t] = "tier2A"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitB, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateEnterGraphLaunch(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ ~tGraphLaunch[t]
    /\ \/ /\ tWait[t] = "tier2A"
          /\ DrCanEnterA
          /\ drWaitA > 0
          /\ drWaitA' = drWaitA - 1
          /\ drActiveA' = drActiveA + 1
          /\ drPreferA' = IF drWaitA = 1 /\ drWaitB > 0 THEN FALSE ELSE drPreferA
          /\ tGraphLaunch' = [tGraphLaunch EXCEPT ![t] = TRUE]
          /\ tWait' = [tWait EXCEPT ![t] = "none"]
       \/ /\ tWait[t] = "none"
          /\ TNeedsGraphLaunchLock(t)
          /\ DrCanEnterA
          /\ drWaitA' = drWaitA
          /\ drActiveA' = drActiveA + 1
          /\ drPreferA' = IF drWaitA = 0 /\ drWaitB > 0 THEN FALSE ELSE drPreferA
          /\ tGraphLaunch' = [tGraphLaunch EXCEPT ![t] = TRUE]
          /\ tWait' = tWait
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveB, drWaitB, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateExitGraphLaunch(t) ==
    /\ EnableGate
    /\ t \in Threads /\ tWait[t] = "none" /\ tGraphLaunch[t] /\ drActiveA > 0
    /\ tGraphLaunch' = [tGraphLaunch EXCEPT ![t] = FALSE]
    /\ drActiveA' = drActiveA - 1
    /\ drPreferA' = IF drActiveA = 1
                    THEN IF drWaitB > 0 THEN FALSE
                         ELSE IF drWaitA > 0 THEN TRUE
                         ELSE drPreferA
                    ELSE drPreferA
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveB, drWaitA, drWaitB, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv,
                   tGroupGraph, tGroupEager, tDrvDepth, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

\* --- Rank 4 Side B: `DriverOp` with strict-priority deferral (`should_defer_b`) ---

GateBeginDeferDriverOp(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ tDrvDepth[t] = 0
    /\ CanTryDriverOp(t)
    /\ DrShouldDeferB
    /\ drDeferB' = drDeferB + 1
    /\ tWait' = [tWait EXCEPT ![t] = "tier2DeferB"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateEndDeferDriverOp(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "tier2DeferB"
    /\ ~DrShouldDeferB
    /\ drDeferB > 0
    /\ drDeferB' = drDeferB - 1
    /\ tWait' = [tWait EXCEPT ![t] = "none"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateBeginWaitDriverOp(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ tDrvDepth[t] = 0
    /\ CanTryDriverOp(t)
    /\ ~DrShouldDeferB
    /\ ~DrCanEnterB
    /\ drWaitB' = drWaitB + 1
    /\ drPreferA' = IF drActiveA > 0 THEN FALSE ELSE drPreferA
    /\ tWait' = [tWait EXCEPT ![t] = "tier2B"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateEnterDriverOp(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tDrvDepth[t] < MaxDepth
    /\ \/ /\ tWait[t] = "tier2B"
          /\ tDrvDepth[t] = 0
          /\ DrCanEnterB
          /\ drWaitB > 0
          /\ drWaitB' = drWaitB - 1
          /\ drActiveB' = drActiveB + 1
          /\ drPreferA' = IF drWaitB = 1 /\ drWaitA > 0 THEN TRUE ELSE drPreferA
          /\ tDrvDepth' = [tDrvDepth EXCEPT ![t] = 1]
          /\ tWait' = [tWait EXCEPT ![t] = "none"]
       \/ /\ tWait[t] = "none"
          /\ CanTryDriverOp(t)
          /\ (tDrvDepth[t] > 0 \/ (~DrShouldDeferB /\ DrCanEnterB))
          /\ drWaitB' = drWaitB
          /\ drActiveB' = IF tDrvDepth[t] = 0 THEN drActiveB + 1 ELSE drActiveB
          /\ drPreferA' = IF tDrvDepth[t] = 0 /\ drWaitB = 0 /\ drWaitA > 0 THEN TRUE ELSE drPreferA
          /\ tDrvDepth' = [tDrvDepth EXCEPT ![t] = @ + 1]
          /\ tWait' = tWait
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drWaitA, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateExitDriverOp(t) ==
    /\ EnableGate
    /\ t \in Threads /\ tWait[t] = "none" /\ tDrvDepth[t] > 0
    /\ LET release == tDrvDepth[t] = 1
       IN /\ tDrvDepth' = [tDrvDepth EXCEPT ![t] = @ - 1]
          /\ drActiveB' = IF release /\ drActiveB > 0 THEN drActiveB - 1 ELSE drActiveB
          /\ drPreferA' = IF release /\ drActiveB = 1 /\ drWaitA > 0 THEN TRUE ELSE drPreferA
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drWaitA, drWaitB, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

\* --- Cross-thread `GroupHold(GraphSubmit)`: Tier 2 Side A ---

GateBeginWaitGroupGraph(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ ~grpGraphHeld
    /\ CanAcquireGroupGraph(t)
    /\ ~DrCanEnterA
    /\ drWaitA' = drWaitA + 1
    /\ drPreferA' = IF drActiveB > 0 THEN TRUE ELSE drPreferA
    /\ tWait' = [tWait EXCEPT ![t] = "grpGraphTier2A"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitB, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateAcquireGroupGraph(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ ~grpGraphHeld
    /\ \/ /\ tWait[t] = "grpGraphTier2A"
          /\ DrCanEnterA
          /\ drWaitA > 0
          /\ drWaitA' = drWaitA - 1
          /\ drActiveA' = drActiveA + 1
          /\ drPreferA' = IF drWaitA = 1 /\ drWaitB > 0 THEN FALSE ELSE drPreferA
          /\ grpGraphHeld' = TRUE
          /\ tWait' = [tWait EXCEPT ![t] = "none"]
       \/ /\ tWait[t] = "none"
          /\ CanAcquireGroupGraph(t)
          /\ DrCanEnterA
          /\ drWaitA' = drWaitA
          /\ drActiveA' = drActiveA + 1
          /\ drPreferA' = IF drWaitA = 0 /\ drWaitB > 0 THEN FALSE ELSE drPreferA
          /\ grpGraphHeld' = TRUE
          /\ tWait' = tWait
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveB, drWaitB, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

\* Participating thread joins `GroupHold(GraphSubmit)`.
\* Hazard `OmitGroupParticipation`: joins physical group without recording `tGroupGraph[t]`.
GateJoinGroupGraph(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ grpGraphHeld
    /\ t \notin grpGraphMembers
    /\ CanJoinGroupGraph(t)
    /\ grpGraphMembers' = grpGraphMembers \cup {t}
    /\ tGroupGraph' = IF "OmitGroupParticipation" \in Hazards
                      THEN tGroupGraph
                      ELSE [tGroupGraph EXCEPT ![t] = TRUE]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupEager, tDrvDepth, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateLeaveGroupGraph(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ t \in grpGraphMembers
    /\ grpGraphMembers' = grpGraphMembers \ {t}
    /\ tGroupGraph' = [tGroupGraph EXCEPT ![t] = FALSE]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupEager, tDrvDepth, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateReleaseGroupGraph ==
    /\ EnableGate
    /\ grpGraphHeld /\ grpGraphMembers = {} /\ drActiveA > 0
    /\ grpGraphHeld' = FALSE
    /\ drActiveA' = drActiveA - 1
    /\ drPreferA' = IF drActiveA = 1
                    THEN IF drWaitB > 0 THEN FALSE
                         ELSE IF drWaitA > 0 THEN TRUE
                         ELSE drPreferA
                    ELSE drPreferA
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveB, drWaitA, drWaitB, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

\* --- Cross-thread `GroupHold(Eager)`: Tier 1 Side B -> Tier 2 Side A ---

GateBeginWaitGroupEagerT1(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ ~grpEagerHeld /\ ~tEagerAcq[t]
    /\ CanAcquireGroupEager(t)
    /\ ~CpCanEnterB
    /\ cpWaitB' = cpWaitB + 1
    /\ cpPreferA' = IF cpActiveA > 0 THEN FALSE ELSE cpPreferA
    /\ tWait' = [tWait EXCEPT ![t] = "eagerTier1B"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpDeferB,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateAcquireGroupEagerT1(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ ~grpEagerHeld /\ ~tEagerAcq[t]
    /\ \A t2 \in Threads : ~tEagerAcq[t2]
    /\ \/ /\ tWait[t] = "eagerTier1B"
          /\ CpCanEnterB
          /\ cpWaitB > 0
          /\ cpWaitB' = cpWaitB - 1
          /\ cpActiveB' = cpActiveB + 1
          /\ cpPreferA' = IF cpWaitB = 1 /\ cpWaitA > 0 THEN TRUE ELSE cpPreferA
          /\ tEagerAcq' = [tEagerAcq EXCEPT ![t] = TRUE]
          /\ tWait' = [tWait EXCEPT ![t] = "none"]
       \/ /\ tWait[t] = "none"
          /\ CanAcquireGroupEager(t)
          /\ CpCanEnterB
          /\ cpWaitB' = cpWaitB
          /\ cpActiveB' = cpActiveB + 1
          /\ cpPreferA' = IF cpWaitB = 0 /\ cpWaitA > 0 THEN TRUE ELSE cpPreferA
          /\ tEagerAcq' = [tEagerAcq EXCEPT ![t] = TRUE]
          /\ tWait' = tWait
    /\ UNCHANGED <<cpActiveA, cpWaitA, cpDeferB,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateBeginWaitGroupEagerT2(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ tEagerAcq[t]
    /\ ~DrCanEnterA
    /\ drWaitA' = drWaitA + 1
    /\ drPreferA' = IF drActiveB > 0 THEN TRUE ELSE drPreferA
    /\ tWait' = [tWait EXCEPT ![t] = "eagerTier2A"]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitB, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateAcquireGroupEagerT2(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tEagerAcq[t] /\ ~grpEagerHeld
    /\ \/ /\ tWait[t] = "eagerTier2A"
          /\ DrCanEnterA
          /\ drWaitA > 0
          /\ drWaitA' = drWaitA - 1
          /\ drActiveA' = drActiveA + 1
          /\ drPreferA' = IF drWaitA = 1 /\ drWaitB > 0 THEN FALSE ELSE drPreferA
          /\ tEagerAcq' = [tEagerAcq EXCEPT ![t] = FALSE]
          /\ grpEagerHeld' = TRUE
          /\ tWait' = [tWait EXCEPT ![t] = "none"]
       \/ /\ tWait[t] = "none"
          /\ DrCanEnterA
          /\ drWaitA' = drWaitA
          /\ drActiveA' = drActiveA + 1
          /\ drPreferA' = IF drWaitA = 0 /\ drWaitB > 0 THEN FALSE ELSE drPreferA
          /\ tEagerAcq' = [tEagerAcq EXCEPT ![t] = FALSE]
          /\ grpEagerHeld' = TRUE
          /\ tWait' = tWait
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveB, drWaitB, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerMembers,
                   tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateJoinGroupEager(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ grpEagerHeld
    /\ t \notin grpEagerMembers
    /\ CanJoinGroupEager(t)
    /\ grpEagerMembers' = grpEagerMembers \cup {t}
    /\ tGroupEager' = IF "OmitGroupParticipation" \in Hazards
                      THEN tGroupEager
                      ELSE [tGroupEager EXCEPT ![t] = TRUE]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tDrvDepth, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateLeaveGroupEager(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tWait[t] = "none"
    /\ t \in grpEagerMembers
    /\ grpEagerMembers' = grpEagerMembers \ {t}
    /\ tGroupEager' = [tGroupEager EXCEPT ![t] = FALSE]
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpDeferB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drDeferB, drPreferA,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerHeld,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tDrvDepth, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateReleaseGroupEager ==
    /\ EnableGate
    /\ grpEagerHeld /\ grpEagerMembers = {} /\ drActiveA > 0 /\ cpActiveB > 0
    /\ grpEagerHeld' = FALSE
    /\ drActiveA' = drActiveA - 1
    /\ drPreferA' = IF drActiveA = 1
                    THEN IF drWaitB > 0 THEN FALSE
                         ELSE IF drWaitA > 0 THEN TRUE
                         ELSE drPreferA
                    ELSE drPreferA
    /\ cpActiveB' = cpActiveB - 1
    /\ cpPreferA' = IF cpActiveB = 1 /\ cpWaitA > 0 THEN TRUE ELSE cpPreferA
    /\ UNCHANGED <<cpActiveA, cpWaitA, cpWaitB, cpDeferB,
                   drActiveB, drWaitA, drWaitB, drDeferB,
                   devWinHolder, graphDrvHolder,
                   grpGraphHeld, grpGraphMembers, grpEagerMembers,
                   tEagerAcq, tDevWin, tCapDepth, tPlanDepth, tGraphDrv, tGraphLaunch,
                   tGroupGraph, tGroupEager, tDrvDepth, tWait>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

\* ===========================================================================
\* Next-State Relation & Fairness
\* ===========================================================================

Next ==
    \* Part 1: Lease & retarget
    \/ \E g \in Graphs, S \in SUBSET Ranges : Capture(g, S)
    \/ \E src, dst \in Graphs : Retarget(src, dst)
    \/ \E g \in Graphs : Launch(g) \/ Drop(g) \/ Return(g)
    \/ Pass
    \/ \E r \in Ranges : GiveBack(r) \/ Release(r) \/ Remap(r)
    \* Part 2: Dual-generation lifecycle
    \/ \E b \in Buckets : LcInstallSteady(b) \/ LcSwitchBucket(b)
    \/ \E n \in 1..MaxGen, E \in SUBSET Buckets : LcPrepare(n, E)
    \/ \E b \in Buckets, g \in 1..MaxGen : LcInstallBg(b, g) \/ LcInstallOnDemand(b, g)
    \/ LcSwitch \/ LcCommit \/ LcRollback
    \* Part 3: Capture coordinator
    \/ \E g \in CaptureGens : CapSubmitWork(g) \/ CapCancelBgOlder(g) \/ CapCancelAndDrain(g)
                              \/ CapCompleteDrain(g) \/ CapStartBgWork(g)
                              \/ CapCancelInFlightCold(g) \/ CapCommitCold(g)
                              \/ CapBeginActiveCold(g)
    \/ \E r \in Runners, g \in CaptureGens : CapEnqueueRenew(r, g) \/ CapRunRenew(r, g)
    \/ \E k \in WorkerKeys : CapFinishBgBucket(k)
    \/ CapFinishActiveWork \/ CapFinishActiveCold
    \/ \E g \in CaptureGens, k \in WorkerKeys :
         CapTakeForInstall(g, k) \/ CapTryStartCold(g, k) \/ CapTakeColdForInstall(g, k)
    \/ \E g \in CaptureGens, k \in WorkerKeys, outcome \in {"stashed", "retryable", "failed", "cancelled"} :
         CapFinishCold(g, k, outcome)
    \/ \E g \in CaptureGens, k \in WorkerKeys, permanent \in BOOLEAN :
         CapDiscardCold(g, k, permanent)
    \* Part 4: Production gates, GroupHold & five-rank wait protocol
    \/ \E t \in Threads :
         GateBeginWaitDevWin(t) \/ GateEnterDevWin(t) \/ GateExitDevWin(t)
         \/ GateBeginWaitCapture(t) \/ GateEnterCapture(t) \/ GateExitCapture(t)
         \/ GateBeginWaitPlan(t) \/ GateEnterPlan(t) \/ GateExitPlan(t)
         \/ GateBeginWaitGraphDrv(t) \/ GateEnterGraphDrv(t) \/ GateExitGraphDrv(t)
         \/ GateBeginWaitGraphLaunch(t) \/ GateEnterGraphLaunch(t) \/ GateExitGraphLaunch(t)
         \/ GateBeginDeferDriverOp(t) \/ GateEndDeferDriverOp(t)
         \/ GateBeginWaitDriverOp(t) \/ GateEnterDriverOp(t) \/ GateExitDriverOp(t)
         \/ GateBeginWaitGroupGraph(t) \/ GateAcquireGroupGraph(t)
         \/ GateJoinGroupGraph(t) \/ GateLeaveGroupGraph(t)
         \/ GateBeginWaitGroupEagerT1(t) \/ GateAcquireGroupEagerT1(t)
         \/ GateBeginWaitGroupEagerT2(t) \/ GateAcquireGroupEagerT2(t)
         \/ GateJoinGroupEager(t) \/ GateLeaveGroupEager(t)
    \/ GateReleaseGroupGraph \/ GateReleaseGroupEager

Spec == Init /\ [][Next]_vars

\* Mutually exclusive Tier 1 (Capture vs. Plan) exits merged into one pair per thread.
GateExitTier1(t) == GateExitCapture(t) \/ GateExitPlan(t)
GateExitTier1Outer(t) ==
    MaxDepth > 1 /\ ((tCapDepth[t] = 1 /\ GateExitCapture(t)) \/ (tPlanDepth[t] = 1 /\ GateExitPlan(t)))

\* All 10 wait-completion transitions, two-phase `tEagerAcq` completion, and outermost `DriverOp`
\* release (`tDrvDepth[t] = 1`, which implies `tWait[t] = "none" /\ ~tEagerAcq[t]`) are mutually
\* exclusive on thread `t`'s state, so one strong-fairness clause per thread covers all of them.
GateWakeOrExitDrv(t) ==
    \/ (tDrvDepth[t] = 1 /\ GateExitDriverOp(t))
    \/ (tWait[t] = "none" /\ tEagerAcq[t] /\ GateAcquireGroupEagerT2(t))
    \/ /\ tWait[t] # "none"
       /\ \/ GateEnterDevWin(t)
          \/ GateEnterCapture(t)
          \/ GateEnterPlan(t)
          \/ GateEnterGraphDrv(t)
          \/ GateEnterGraphLaunch(t)
          \/ GateEndDeferDriverOp(t)
          \/ GateEnterDriverOp(t)
          \/ GateAcquireGroupGraph(t)
          \/ GateAcquireGroupEagerT1(t)
          \/ GateAcquireGroupEagerT2(t)

FairSpec ==
    /\ Spec
    /\ WF_vars(Pass)
    /\ \A g \in Graphs : WF_vars(Drop(g)) /\ WF_vars(Return(g))
    /\ \A r \in Ranges : WF_vars(Release(r))
    /\ WF_vars(CapFinishActiveWork)
    /\ WF_vars(CapFinishActiveCold)
    /\ \A r \in Runners, g \in CaptureGens : WF_vars(CapRunRenew(r, g))
    /\ \A g \in CaptureGens : WF_vars(CapCompleteDrain(g))
    /\ \A t \in Threads :
         SF_vars(GateExitDevWin(t))
         /\ SF_vars(GateExitTier1(t))
         /\ (IF MaxDepth > 1 THEN SF_vars(GateExitTier1Outer(t)) ELSE TRUE)
         /\ SF_vars(GateExitGraphDrv(t))
         /\ WF_vars(GateExitGraphLaunch(t))
         /\ WF_vars(GateExitDriverOp(t))
         /\ WF_vars(GateLeaveGroupGraph(t)) /\ WF_vars(GateLeaveGroupEager(t))
         /\ SF_vars(GateWakeOrExitDrv(t))
    /\ SF_vars(GateReleaseGroupGraph)
    /\ SF_vars(GateReleaseGroupEager)

\* ===========================================================================
\* Safety & Liveness Properties
\* ===========================================================================

Addressable(g) == \A n \in names[g] : mapped[n[1]] /\ epoch[n[1]] = n[2]

NoUnmappedUse ==
    /\ \A g \in Graphs : gstate[g] = "live" => Addressable(g)
    /\ \A i \in 1..Len(queue) : queue[i].kind = "replay" => (gstate[queue[i].g] # "gone" /\ Addressable(queue[i].g))

RetargetLeaseInherited ==
    \A g \in Graphs : gstate[g] = "live" => {n[1] : n \in names[g]} \subseteq leases[g]

UnexaminedNeverServedAsTrial ==
    phase = "trial" =>
        \A b \in Buckets :
            (role[b] = "unexamined" /\ LcComputesAt(b, serving) = serving) => LcChosen(b, serving) \in {0, serving}

UnexaminedEvictedOnCommit ==
    active \cap evictedUnexamined = {}

PendingEmptyBeforeCommit ==
    /\ (phase = "steady" => \A b \in Buckets : role[b] = "none")
    /\ (phase = "trial" => \A b \in Buckets : role[b] # "switched")

NoStaleInstallAfterCancel ==
    /\ ~staleInstallViolation
    /\ \A x \in stash : x[1] \notin bgCancelled

NoStaleColdStash ==
    \A x \in CaptureGens \X WorkerKeys : coldState[x] = "stashed" => ~CapIsColdBlocked(x[1])

NoUnmapWhileCaptureHoldsLease ==
    \A g \in drained : ~CapGenLeaseHeld(g)

RenewPreemptsColdCapture ==
    ~renewBlockedViolation

GateMutualExclusion ==
    /\ ~(cpActiveA > 0 /\ cpActiveB > 0)
    /\ ~(drActiveA > 0 /\ drActiveB > 0)

\* No thread waits on itself (directly or via its own active GroupHold).
NoSelfWait == \A t \in Threads : ~WaitsOn(t, t)

\* No two-thread AB-BA wait cycle exists in the physical wait-for graph.
NoTwoCycle == \A t1, t2 \in Threads : ~(WaitsOn(t1, t2) /\ WaitsOn(t2, t1))

\* Strict rank ascent across every wait-for edge guarantees acyclicity for cycles of ANY length.
WaitGraphAcyclic ==
    /\ NoSelfWait
    /\ NoTwoCycle
    /\ \A t1, t2 \in Threads :
           (WaitsOn(t1, t2) /\ tWait[t2] # "none") => WaitRank(tWait[t1]) < WaitRank(tWait[t2])

LockOrderAcyclic ==
    /\ WaitGraphAcyclic
    /\ \A t \in Threads : ~(tCapDepth[t] > 0 /\ (tPlanDepth[t] > 0 \/ tGroupEager[t] \/ tEagerAcq[t]))
    /\ \A t \in Threads : ~((tGraphLaunch[t] \/ tGroupGraph[t] \/ tGroupEager[t]) /\ tDrvDepth[t] > 0)
    /\ \A t \in Threads : ~(tGroupGraph[t] /\ tGroupEager[t])

Safety ==
    /\ TypeOK
    /\ NoUnmappedUse
    /\ RetargetLeaseInherited
    /\ UnexaminedNeverServedAsTrial
    /\ UnexaminedEvictedOnCommit
    /\ PendingEmptyBeforeCommit
    /\ NoStaleInstallAfterCancel
    /\ NoStaleColdStash
    /\ NoUnmapWhileCaptureHoldsLease
    /\ RenewPreemptsColdCapture
    /\ GateMutualExclusion
    /\ LockOrderAcyclic

\* Liveness properties.
\* Under strict serving priority (`DrShouldDeferB`), deferred DriverOps progress only when
\* submissions have gaps (`[]<>~DrShouldDeferB`), reflecting the deliberate production priority
\* contract.
RetiredReleased == \A r \in Ranges : (mapped[r] /\ ~owned[r]) ~> ~mapped[r]
RenewEventually == \A r \in Runners, g \in CaptureGens : (<<r, g>> \in renewPending) ~> (<<r, g>> \notin renewPending)
DrainedEventually ==
    \A g \in CaptureGens :
        (g \in pendingDrains /\ \A r \in Runners : defaultInst[r] # g) ~> (g \in drained)
GateProgress ==
    \* Unconditional serving & active DriverOp progress (even without serving gaps):
    \* `tGraphLaunch[t]` and `tDrvDepth[t] > 0` are mutually exclusive on `t`.
    /\ \A t \in Threads :
         (tGraphLaunch[t] \/ tDrvDepth[t] = MaxDepth) ~> (~tGraphLaunch[t] /\ tDrvDepth[t] < MaxDepth)
    /\ \A t \in Threads :
         (tWait[t] \in {"tier2A", "grpGraphTier2A", "eagerTier2A"}) ~> (tWait[t] = "none")
    \* Under serving gaps (`[]<>~DrShouldDeferB`), EVERY waiting thread and outer scope progresses:
    \* `tCapDepth[t] > 0` and `tPlanDepth[t] > 0` are mutually exclusive on `t`.
    /\ ([]<>~DrShouldDeferB) => \A t \in Threads :
         (tCapDepth[t] = MaxDepth \/ tPlanDepth[t] = MaxDepth) ~> (tCapDepth[t] < MaxDepth /\ tPlanDepth[t] < MaxDepth)
    /\ ([]<>~DrShouldDeferB) => \A t \in Threads : (tWait[t] # "none") ~> (tWait[t] = "none")

\* ===========================================================================
\* Non-Vacuity Witnesses (each MUST be violated in the design)
\* ===========================================================================

NoRetiringWhileLeased == ~\E r \in Ranges : mapped[r] /\ ~owned[r] /\ Leased(r)
NoDropBeforeLastReplay == ~\E g \in Graphs : gstate[g] = "dropped" /\ \E i \in 1..Len(queue) : queue[i].g = g
NoRemapAfterGraph == ~\E r \in Ranges, g \in Graphs : epoch[r] > 0 /\ \E e \in 0..MaxMaps : <<r, e>> \in names[g]
NoRetargetWitness == retargeted = {}
NoUnexaminedCommitWitness == evictedUnexamined = {}
NoUnexaminedTrialWitness == ~(phase = "trial" /\ \E b \in Buckets : role[b] = "unexamined")
NoDrainedWitness == drained = {}
NoColdStashWitness == ~\E x \in CaptureGens \X WorkerKeys : coldState[x] = "stashed"
NoRenewWitness == ~\E r \in Runners : defaultInst[r] # (IF CaptureGens = {} THEN 1 ELSE CHOOSE g \in CaptureGens : \A g2 \in CaptureGens : g <= g2)
NoValidNestingWitness == ~\E t \in Threads : tDevWin[t] /\ tPlanDepth[t] > 0 /\ tGraphDrv[t] /\ tDrvDepth[t] > 0
NoGroupHoldWitness == ~(grpGraphHeld /\ grpGraphMembers # {})
NoWaitDeferWitness == ~\E t \in Threads : tWait[t] = "tier2DeferB"
=============================================================================
