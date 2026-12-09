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
(* 4. Two-tier bipartite gate & lock ordering (`TwoTierGate`):             *)
(*    Tier 1 (`Capture` vs `Plan`) and Tier 2 (`CollectiveSubmit` vs       *)
(*    `DriverOp`) phase-alternating mutual exclusion plus per-thread       *)
(*    acyclic lock ordering (`Tier 1 < Tier 2` and `Capture != Plan`).     *)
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
    examined,
    pending,
    switched,
    held,
    unexamined,
    active,
    evictedUnexamined,
    \* 3. Capture coordinator state (`capVars`)
    activeWork,
    queuedWork,
    defaultInst,
    stash,
    bgCancelled,
    retired,
    pendingDrains,
    drained,
    renewPending,
    staleInstallViolation,
    renewBlockedViolation,
    \* 4. Two-tier gate state (`gateVars`)
    cpActiveA,
    cpActiveB,
    cpWaitA,
    cpWaitB,
    cpPreferA,
    drActiveA,
    drActiveB,
    drWaitA,
    drWaitB,
    drPreferA,
    tCapDepth,
    tPlanDepth,
    tDrvDepth,
    tSubmitActive,
    lockOrderViolation

leaseVars == <<mapped, epoch, owned, gstate, names, leases, launched, observed, queue, replays, retargeted>>
lcVars == <<serving, phase, nextGen, keptGen, examined, pending, switched, held, unexamined, active, evictedUnexamined>>
capVars == <<activeWork, queuedWork, defaultInst, stash, bgCancelled, retired, pendingDrains, drained,
             renewPending, staleInstallViolation, renewBlockedViolation>>
gateVars == <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpPreferA,
              drActiveA, drActiveB, drWaitA, drWaitB, drPreferA,
              tCapDepth, tPlanDepth, tDrvDepth, tSubmitActive, lockOrderViolation>>
vars == <<leaseVars, lcVars, capVars, gateVars>>

Items == [kind : {"replay", "point"}, g : Graphs]
WorkerKeys == Runners \X WorkerBuckets
MaxGateActive == Cardinality(Threads)

\* ---------------------------------------------------------------------------
\* Helper operators
\* ---------------------------------------------------------------------------

\* Whether any graph holds a lease of range `r`.
Leased(r) == \E g \in Graphs : r \in leases[g]

\* Whether a capture-thread generation `g` still holds any lease.
CapGenLeaseHeld(g) ==
    \/ activeWork = g
    \/ g \in queuedWork
    \/ \E x \in stash : x[1] = g
    \/ \E r \in Runners : defaultInst[r] = g

\* Dual-generation lifecycle `computes_at(b, stamp)`.
LcComputesAt(b, stamp) ==
    LET base ==
            CASE phase = "preparing" /\ b \in switched -> nextGen
              [] phase = "trial"     /\ b \in held     -> keptGen
              [] OTHER                                 -> serving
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
          /\ b \in unexamined
          /\ "UnexaminedUsedAsTrial" \notin Hazards
       THEN IF <<b, top>> \in active THEN top ELSE 0
       ELSE LcServedGen(b, top)

\* Bipartite gate entry predicates with hazard `GateMutualExclusionBroken`.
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
    /\ examined \in SUBSET Buckets
    /\ pending \in SUBSET Buckets
    /\ switched \in SUBSET Buckets
    /\ held \in SUBSET Buckets
    /\ unexamined \in SUBSET Buckets
    /\ active \in SUBSET (Buckets \X (1..MaxGen))
    /\ evictedUnexamined \in SUBSET (Buckets \X (1..MaxGen))
    \* 3. Capture coordinator
    /\ activeWork \in CaptureGens \cup {0}
    /\ queuedWork \in SUBSET CaptureGens
    /\ defaultInst \in [Runners -> CaptureGens]
    /\ stash \in SUBSET (CaptureGens \X WorkerKeys)
    /\ bgCancelled \in SUBSET CaptureGens
    /\ retired \in SUBSET CaptureGens
    /\ pendingDrains \in SUBSET CaptureGens
    /\ drained \in SUBSET CaptureGens
    /\ renewPending \in SUBSET (Runners \X CaptureGens)
    /\ staleInstallViolation \in BOOLEAN
    /\ renewBlockedViolation \in BOOLEAN
    \* 4. Two-tier gate
    /\ cpActiveA \in Nat /\ cpActiveB \in Nat /\ cpWaitA \in Nat /\ cpWaitB \in Nat
    /\ cpPreferA \in BOOLEAN
    /\ drActiveA \in Nat /\ drActiveB \in Nat /\ drWaitA \in Nat /\ drWaitB \in Nat
    /\ drPreferA \in BOOLEAN
    /\ tCapDepth \in [Threads -> 0..MaxDepth]
    /\ tPlanDepth \in [Threads -> 0..MaxDepth]
    /\ tDrvDepth \in [Threads -> 0..MaxDepth]
    /\ tSubmitActive \in [Threads -> BOOLEAN]
    /\ lockOrderViolation \in BOOLEAN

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
    /\ examined = {}
    /\ pending = {}
    /\ switched = {}
    /\ held = {}
    /\ unexamined = {}
    /\ active = {}
    /\ evictedUnexamined = {}
    \* 3. Capture coordinator
    /\ activeWork = 0
    /\ queuedWork = {}
    /\ defaultInst = [r \in Runners |-> IF CaptureGens = {} THEN 1 ELSE CHOOSE g \in CaptureGens : \A g2 \in CaptureGens : g <= g2]
    /\ stash = {}
    /\ bgCancelled = {}
    /\ retired = {}
    /\ pendingDrains = {}
    /\ drained = {}
    /\ renewPending = {}
    /\ staleInstallViolation = FALSE
    /\ renewBlockedViolation = FALSE
    \* 4. Two-tier gate
    /\ cpActiveA = 0 /\ cpActiveB = 0 /\ cpWaitA = 0 /\ cpWaitB = 0 /\ cpPreferA = TRUE
    /\ drActiveA = 0 /\ drActiveB = 0 /\ drWaitA = 0 /\ drWaitB = 0 /\ drPreferA = TRUE
    /\ tCapDepth = [t \in Threads |-> 0]
    /\ tPlanDepth = [t \in Threads |-> 0]
    /\ tDrvDepth = [t \in Threads |-> 0]
    /\ tSubmitActive = [t \in Threads |-> FALSE]
    /\ lockOrderViolation = FALSE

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
    /\ UNCHANGED <<serving, phase, nextGen, keptGen, examined, pending, switched, held, unexamined, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* Begin preparing generation `n > serving` over examined subset `E \subseteq Buckets`.
LcPrepare(n, E) ==
    /\ EnableLifecycle
    /\ phase = "steady"
    /\ n \in 1..MaxGen /\ n > serving
    /\ phase' = "preparing"
    /\ nextGen' = n
    /\ keptGen' = 0
    /\ examined' = E
    /\ pending' = E
    /\ switched' = {}
    /\ held' = {}
    /\ unexamined' = {}
    /\ UNCHANGED <<serving, active, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* Background capture installs examined bucket `b` for the preparing or trial generation.
LcInstallBg(b, g) ==
    /\ EnableLifecycle
    /\ b \in pending
    /\ \/ (phase = "preparing" /\ g = nextGen)
       \/ (phase = "trial" /\ g = serving)
    /\ pending' = pending \ {b}
    /\ active' = active \cup {<<b, g>>}
    /\ UNCHANGED <<serving, phase, nextGen, keptGen, examined, switched, held, unexamined, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* On-demand cold capture during `Preparing` or `Trial` (for serving, next, or kept).
LcInstallOnDemand(b, g) ==
    /\ EnableLifecycle
    /\ <<b, g>> \notin active
    /\ \/ /\ phase = "preparing" /\ g = serving
          /\ unexamined' = IF b \notin examined THEN unexamined \cup {b} ELSE unexamined
          /\ UNCHANGED <<pending, held>>
       \/ /\ phase = "preparing" /\ g = nextGen
          /\ pending' = pending \ {b}
          /\ UNCHANGED <<held, unexamined>>
       \/ /\ phase = "trial" /\ g = serving
          /\ pending' = pending \ {b}
          /\ held' = held \ {b}
          /\ unexamined' = unexamined \ {b}
       \/ /\ phase = "trial" /\ g = keptGen
          /\ UNCHANGED <<pending, held, unexamined>>
    /\ active' = active \cup {<<b, g>>}
    /\ UNCHANGED <<serving, phase, nextGen, keptGen, examined, switched, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* Switch an installed examined bucket ahead (hot subset) or release a held bucket during trial.
LcSwitchBucket(b) ==
    /\ EnableLifecycle
    /\ b \notin pending
    /\ \/ /\ phase = "preparing" /\ b \in examined /\ b \notin switched
          /\ switched' = switched \cup {b}
          /\ UNCHANGED held
       \/ /\ phase = "trial" /\ b \in held
          /\ held' = held \ {b}
          /\ UNCHANGED switched
    /\ UNCHANGED <<serving, phase, nextGen, keptGen, examined, pending, unexamined, active, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* Switch whole into `Trial` once the hot subset is switched; unswitched examined buckets enter `held`.
LcSwitch ==
    /\ EnableLifecycle
    /\ phase = "preparing"
    /\ keptGen' = serving
    /\ serving' = nextGen
    /\ phase' = "trial"
    /\ nextGen' = 0
    /\ held' = examined \ switched
    /\ examined' = {}
    /\ switched' = {}
    /\ UNCHANGED <<pending, unexamined, active, evictedUnexamined>>
    /\ UNCHANGED <<leaseVars, capVars, gateVars>>

\* Commit `Trial`: requires `pending = {}`. Evicts superseded graphs AND unexamined older-gen
\* cold buckets. Hazard `UnexaminedLeakedAtCommit`: omits evicting unexamined older-gen buckets.
LcCommit ==
    /\ EnableLifecycle
    /\ phase = "trial"
    /\ pending = {}
    /\ LET superseded == {x \in active : \E y \in active : y[1] = x[1] /\ y[2] > x[2]}
           staleUnex  == {x \in active : x[1] \in unexamined /\ x[2] # serving}
           evicted    == IF "UnexaminedLeakedAtCommit" \in Hazards
                         THEN superseded
                         ELSE superseded \cup staleUnex
       IN /\ active' = active \ evicted
          /\ evictedUnexamined' = evictedUnexamined \cup staleUnex
    /\ phase' = "steady"
    /\ nextGen' = 0
    /\ keptGen' = 0
    /\ examined' = {}
    /\ pending' = {}
    /\ switched' = {}
    /\ held' = {}
    /\ unexamined' = {}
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
    /\ examined' = {}
    /\ pending' = {}
    /\ switched' = {}
    /\ held' = {}
    /\ unexamined' = {}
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
    /\ UNCHANGED <<activeWork, defaultInst, stash, bgCancelled, retired, pendingDrains, drained,
                   renewPending, staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

CapCancelBgOlder(next) ==
    /\ EnableCapture
    /\ next \in CaptureGens
    /\ LET older == {g \in CaptureGens : g < next}
       IN /\ bgCancelled' = bgCancelled \cup older
          /\ queuedWork' = queuedWork \ older
          /\ stash' = {x \in stash : x[1] \notin older}
    /\ UNCHANGED <<activeWork, defaultInst, retired, pendingDrains, drained,
                   renewPending, staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

CapCancelAndDrain(g) ==
    /\ EnableCapture
    /\ g \in CaptureGens
    /\ g \notin drained
    /\ bgCancelled' = bgCancelled \cup {g}
    /\ retired' = retired \cup {g}
    /\ queuedWork' = queuedWork \ {g}
    /\ stash' = {x \in stash : x[1] # g}
    /\ renewPending' = {p \in renewPending : p[2] # g}
    /\ pendingDrains' = pendingDrains \cup {g}
    /\ UNCHANGED <<activeWork, defaultInst, drained, staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

CapEnqueueRenew(r, g) ==
    /\ EnableCapture
    /\ r \in Runners /\ g \in CaptureGens
    /\ g \notin retired /\ g \notin drained
    /\ <<r, g>> \notin renewPending
    /\ renewPending' = renewPending \cup {<<r, g>>}
    /\ UNCHANGED <<activeWork, queuedWork, defaultInst, stash, bgCancelled, retired,
                   pendingDrains, drained, staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* High-priority `Renew` executes immediately, preempting cold background captures.
CapRunRenew(r, g) ==
    /\ EnableCapture
    /\ <<r, g>> \in renewPending
    /\ renewPending' = renewPending \ {<<r, g>>}
    /\ defaultInst' = [defaultInst EXCEPT ![r] = g]
    /\ UNCHANGED <<activeWork, queuedWork, stash, bgCancelled, retired, pendingDrains, drained,
                   staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* Complete a pending `DrainGeneration(g)` once all capture-thread leases of `g` are zero.
\* Hazard `DrainBeforeWorkDropped`: completes drain even while `activeWork = g`.
CapCompleteDrain(g) ==
    /\ EnableCapture
    /\ g \in pendingDrains /\ g \in retired
    /\ ~CapGenLeaseHeld(g) \/ "DrainBeforeWorkDropped" \in Hazards
    /\ pendingDrains' = pendingDrains \ {g}
    /\ drained' = drained \cup {g}
    /\ UNCHANGED <<activeWork, queuedWork, defaultInst, stash, bgCancelled, retired,
                   renewPending, staleInstallViolation, renewBlockedViolation>>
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
    /\ UNCHANGED <<defaultInst, stash, bgCancelled, retired, pendingDrains, drained,
                   renewPending, staleInstallViolation>>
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
    /\ UNCHANGED <<activeWork, queuedWork, defaultInst, bgCancelled, retired,
                   pendingDrains, drained, renewPending>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

CapFinishActiveWork ==
    /\ EnableCapture
    /\ activeWork # 0
    /\ activeWork' = 0
    /\ UNCHANGED <<queuedWork, defaultInst, stash, bgCancelled, retired, pendingDrains, drained,
                   renewPending, staleInstallViolation, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

CapTakeForInstall(g, k) ==
    /\ EnableCapture
    /\ <<g, k>> \in stash
    /\ stash' = stash \ {<<g, k>>}
    /\ staleInstallViolation' = (staleInstallViolation \/ (g \in bgCancelled))
    /\ UNCHANGED <<activeWork, queuedWork, defaultInst, bgCancelled, retired,
                   pendingDrains, drained, renewPending, renewBlockedViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, gateVars>>

\* ===========================================================================
\* PART 4: Two-Tier Bipartite Gate & Lock-Order Acyclicity
\* ===========================================================================

GateEnterCapture(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tCapDepth[t] < MaxDepth
    /\ LET badOrder == tPlanDepth[t] > 0 \/ tDrvDepth[t] > 0 \/ tSubmitActive[t]
       IN /\ ~badOrder \/ "LockOrderInversion" \in Hazards
          /\ (tCapDepth[t] > 0 \/ CpCanEnterA)
          /\ cpActiveA' = IF tCapDepth[t] = 0 THEN cpActiveA + 1 ELSE cpActiveA
          /\ tCapDepth' = [tCapDepth EXCEPT ![t] = @ + 1]
          /\ lockOrderViolation' = (lockOrderViolation \/ badOrder)
    /\ UNCHANGED <<cpActiveB, cpWaitA, cpWaitB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drPreferA,
                   tPlanDepth, tDrvDepth, tSubmitActive>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateExitCapture(t) ==
    /\ EnableGate
    /\ t \in Threads /\ tCapDepth[t] > 0
    /\ LET release == tCapDepth[t] = 1
       IN /\ tCapDepth' = [tCapDepth EXCEPT ![t] = @ - 1]
          /\ cpActiveA' = IF release /\ cpActiveA > 0 THEN cpActiveA - 1 ELSE cpActiveA
          /\ cpPreferA' = IF release /\ cpActiveA = 1
                          THEN IF cpWaitB > 0 THEN FALSE
                               ELSE IF cpWaitA > 0 THEN TRUE
                               ELSE cpPreferA
                          ELSE cpPreferA
    /\ UNCHANGED <<cpActiveB, cpWaitA, cpWaitB,
                   drActiveA, drActiveB, drWaitA, drWaitB, drPreferA,
                   tPlanDepth, tDrvDepth, tSubmitActive, lockOrderViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateEnterPlan(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tPlanDepth[t] < MaxDepth
    /\ LET badOrder == tCapDepth[t] > 0 \/ tDrvDepth[t] > 0 \/ tSubmitActive[t]
       IN /\ ~badOrder \/ "LockOrderInversion" \in Hazards
          /\ (tPlanDepth[t] > 0 \/ CpCanEnterB)
          /\ cpActiveB' = IF tPlanDepth[t] = 0 THEN cpActiveB + 1 ELSE cpActiveB
          /\ tPlanDepth' = [tPlanDepth EXCEPT ![t] = @ + 1]
          /\ lockOrderViolation' = (lockOrderViolation \/ badOrder)
    /\ UNCHANGED <<cpActiveA, cpWaitA, cpWaitB, cpPreferA,
                   drActiveA, drActiveB, drWaitA, drWaitB, drPreferA,
                   tCapDepth, tDrvDepth, tSubmitActive>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateExitPlan(t) ==
    /\ EnableGate
    /\ t \in Threads /\ tPlanDepth[t] > 0
    /\ LET release == tPlanDepth[t] = 1
       IN /\ tPlanDepth' = [tPlanDepth EXCEPT ![t] = @ - 1]
          /\ cpActiveB' = IF release /\ cpActiveB > 0 THEN cpActiveB - 1 ELSE cpActiveB
          /\ cpPreferA' = IF release /\ cpActiveB = 1 /\ cpWaitA > 0 THEN TRUE ELSE cpPreferA
    /\ UNCHANGED <<cpActiveA, cpWaitA, cpWaitB,
                   drActiveA, drActiveB, drWaitA, drWaitB, drPreferA,
                   tCapDepth, tDrvDepth, tSubmitActive, lockOrderViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateEnterSubmit(t) ==
    /\ EnableGate
    /\ t \in Threads /\ ~tSubmitActive[t]
    /\ LET badOrder == tDrvDepth[t] > 0
       IN /\ ~badOrder \/ "LockOrderInversion" \in Hazards
          /\ DrCanEnterA
          /\ drActiveA' = drActiveA + 1
          /\ tSubmitActive' = [tSubmitActive EXCEPT ![t] = TRUE]
          /\ lockOrderViolation' = (lockOrderViolation \/ badOrder)
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpPreferA,
                   drActiveB, drWaitA, drWaitB, drPreferA,
                   tCapDepth, tPlanDepth, tDrvDepth>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateExitSubmit(t) ==
    /\ EnableGate
    /\ t \in Threads /\ tSubmitActive[t] /\ drActiveA > 0
    /\ tSubmitActive' = [tSubmitActive EXCEPT ![t] = FALSE]
    /\ drActiveA' = drActiveA - 1
    /\ drPreferA' = IF drActiveA = 1
                    THEN IF drWaitB > 0 THEN FALSE
                         ELSE IF drWaitA > 0 THEN TRUE
                         ELSE drPreferA
                    ELSE drPreferA
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpPreferA,
                   drActiveB, drWaitA, drWaitB,
                   tCapDepth, tPlanDepth, tDrvDepth, lockOrderViolation>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateEnterDriverOp(t) ==
    /\ EnableGate
    /\ t \in Threads
    /\ tDrvDepth[t] < MaxDepth
    /\ LET badOrder == tSubmitActive[t]
       IN /\ ~badOrder \/ "LockOrderInversion" \in Hazards
          /\ (tDrvDepth[t] > 0 \/ DrCanEnterB)
          /\ drActiveB' = IF tDrvDepth[t] = 0 THEN drActiveB + 1 ELSE drActiveB
          /\ tDrvDepth' = [tDrvDepth EXCEPT ![t] = @ + 1]
          /\ lockOrderViolation' = (lockOrderViolation \/ badOrder)
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpPreferA,
                   drActiveA, drWaitA, drWaitB, drPreferA,
                   tCapDepth, tPlanDepth, tSubmitActive>>
    /\ UNCHANGED <<leaseVars, lcVars, capVars>>

GateExitDriverOp(t) ==
    /\ EnableGate
    /\ t \in Threads /\ tDrvDepth[t] > 0
    /\ LET release == tDrvDepth[t] = 1
       IN /\ tDrvDepth' = [tDrvDepth EXCEPT ![t] = @ - 1]
          /\ drActiveB' = IF release /\ drActiveB > 0 THEN drActiveB - 1 ELSE drActiveB
          /\ drPreferA' = IF release /\ drActiveB = 1 /\ drWaitA > 0 THEN TRUE ELSE drPreferA
    /\ UNCHANGED <<cpActiveA, cpActiveB, cpWaitA, cpWaitB, cpPreferA,
                   drActiveA, drWaitA, drWaitB,
                   tCapDepth, tPlanDepth, tSubmitActive, lockOrderViolation>>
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
    \/ \E r \in Runners, g \in CaptureGens : CapEnqueueRenew(r, g) \/ CapRunRenew(r, g)
    \/ \E k \in WorkerKeys : CapFinishBgBucket(k)
    \/ CapFinishActiveWork
    \/ \E g \in CaptureGens, k \in WorkerKeys : CapTakeForInstall(g, k)
    \* Part 4: Two-tier gate
    \/ \E t \in Threads :
         GateEnterCapture(t) \/ GateExitCapture(t)
         \/ GateEnterPlan(t) \/ GateExitPlan(t)
         \/ GateEnterSubmit(t) \/ GateExitSubmit(t)
         \/ GateEnterDriverOp(t) \/ GateExitDriverOp(t)

Spec == Init /\ [][Next]_vars

FairSpec ==
    /\ Spec
    /\ WF_vars(Pass)
    /\ \A g \in Graphs : WF_vars(Drop(g)) /\ WF_vars(Return(g))
    /\ \A r \in Ranges : WF_vars(Release(r))
    /\ WF_vars(CapFinishActiveWork)
    /\ \A r \in Runners, g \in CaptureGens : WF_vars(CapRunRenew(r, g))
    /\ \A g \in CaptureGens : WF_vars(CapCompleteDrain(g))
    /\ \A t \in Threads :
         WF_vars(GateExitCapture(t)) /\ WF_vars(GateExitPlan(t))
         /\ WF_vars(GateExitSubmit(t)) /\ WF_vars(GateExitDriverOp(t))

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
        \A b \in unexamined :
            LcComputesAt(b, serving) = serving => LcChosen(b, serving) \in {0, serving}

UnexaminedEvictedOnCommit ==
    active \cap evictedUnexamined = {}

PendingEmptyBeforeCommit ==
    /\ (phase = "steady" => pending = {})
    /\ (phase = "preparing" => pending \subseteq examined /\ switched \subseteq examined /\ switched \cap pending = {})
    /\ (phase = "trial" => pending \subseteq held)

NoStaleInstallAfterCancel ==
    /\ ~staleInstallViolation
    /\ \A x \in stash : x[1] \notin bgCancelled

NoUnmapWhileCaptureHoldsLease ==
    \A g \in drained : ~CapGenLeaseHeld(g)

RenewPreemptsColdCapture ==
    ~renewBlockedViolation

GateMutualExclusion ==
    /\ ~(cpActiveA > 0 /\ cpActiveB > 0)
    /\ ~(drActiveA > 0 /\ drActiveB > 0)

LockOrderAcyclic ==
    /\ ~lockOrderViolation
    /\ \A t \in Threads : ~(tCapDepth[t] > 0 /\ tPlanDepth[t] > 0)
    /\ \A t \in Threads : ~(tSubmitActive[t] /\ tDrvDepth[t] > 0)

Safety ==
    /\ TypeOK
    /\ NoUnmappedUse
    /\ RetargetLeaseInherited
    /\ UnexaminedNeverServedAsTrial
    /\ UnexaminedEvictedOnCommit
    /\ PendingEmptyBeforeCommit
    /\ NoStaleInstallAfterCancel
    /\ NoUnmapWhileCaptureHoldsLease
    /\ RenewPreemptsColdCapture
    /\ GateMutualExclusion
    /\ LockOrderAcyclic

\* Liveness properties
RetiredReleased == \A r \in Ranges : (mapped[r] /\ ~owned[r]) ~> ~mapped[r]
RenewEventually == \A r \in Runners, g \in CaptureGens : (<<r, g>> \in renewPending) ~> (<<r, g>> \notin renewPending)
DrainedEventually ==
    \A g \in CaptureGens :
        (g \in pendingDrains /\ \A r \in Runners : defaultInst[r] # g) ~> (g \in drained)
GateProgress ==
    /\ \A t \in Threads : (tCapDepth[t] = MaxDepth) ~> (tCapDepth[t] < MaxDepth)
    /\ \A t \in Threads : (tPlanDepth[t] = MaxDepth) ~> (tPlanDepth[t] < MaxDepth)
    /\ \A t \in Threads : (tDrvDepth[t] = MaxDepth) ~> (tDrvDepth[t] < MaxDepth)
    /\ \A t \in Threads : tSubmitActive[t] ~> ~tSubmitActive[t]

\* ===========================================================================
\* Non-Vacuity Witnesses (each MUST be violated in the design)
\* ===========================================================================

NoRetiringWhileLeased == ~\E r \in Ranges : mapped[r] /\ ~owned[r] /\ Leased(r)
NoDropBeforeLastReplay == ~\E g \in Graphs : gstate[g] = "dropped" /\ \E i \in 1..Len(queue) : queue[i].g = g
NoRemapAfterGraph == ~\E r \in Ranges, g \in Graphs : epoch[r] > 0 /\ \E e \in 0..MaxMaps : <<r, e>> \in names[g]
NoRetargetWitness == retargeted = {}
NoUnexaminedCommitWitness == evictedUnexamined = {}
NoUnexaminedTrialWitness == ~(phase = "trial" /\ unexamined # {})
NoDrainedWitness == drained = {}
NoRenewWitness == ~\E r \in Runners : defaultInst[r] # (IF CaptureGens = {} THEN 1 ELSE CHOOSE g \in CaptureGens : \A g2 \in CaptureGens : g <= g2)
NoValidNestingWitness == ~\E t \in Threads : tPlanDepth[t] > 0 /\ tDrvDepth[t] > 0
=============================================================================
