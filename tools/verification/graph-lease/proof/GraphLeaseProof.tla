--------------------------- MODULE GraphLeaseProof ---------------------------
(***************************************************************************)
(* Unbounded TLAPS inductive safety proof for `GraphLease.tla` under       *)
(* `Design /\ Sizes` (for arbitrary `Ranges`, `Graphs`, `Buckets`,         *)
(* `Runners`, `WorkerBuckets`, `CaptureGens`, `Threads`, and arbitrary     *)
(* bounds `MaxReplays`, `MaxMaps`, `MaxGen`, `MaxDepth`, with all four     *)
(* sub-machines simultaneously enabled).                                   *)
(***************************************************************************)
EXTENDS GraphLease, SequenceTheorems, NaturalsInduction, TLAPS

Design == Hazards = {}

Sizes ==
    /\ EnableLease \in BOOLEAN
    /\ EnableLifecycle \in BOOLEAN
    /\ EnableCapture \in BOOLEAN
    /\ EnableGate \in BOOLEAN
    /\ MaxReplays \in Nat
    /\ MaxMaps \in Nat
    /\ MaxGen \in Nat /\ MaxGen >= 1
    /\ MaxDepth \in Nat
    /\ 0 \notin CaptureGens
    /\ 0 \notin Threads
    /\ CaptureGens \subseteq Nat
    /\ (Runners # {} => CaptureGens # {})

ASSUME Assumptions == Design /\ Sizes

(***************************************************************************)
(* Factored Type & Inductive Invariants (one domain per sub-machine)       *)
(***************************************************************************)

TypeOKLease ==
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

TypeOKLc ==
    /\ serving \in 1..MaxGen
    /\ phase \in {"steady", "preparing", "trial"}
    /\ nextGen \in 0..MaxGen
    /\ keptGen \in 0..MaxGen
    /\ role \in [Buckets -> BucketRoles]
    /\ active \in SUBSET (Buckets \X (1..MaxGen))
    /\ evictedUnexamined \in SUBSET (Buckets \X (1..MaxGen))

TypeOKCap ==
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

TypeOKGate ==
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

LeaseIndInv ==
    /\ TypeOKLease
    /\ \A g \in Graphs : gstate[g] \in {"none", "live"} => ~observed[g]
    /\ \A g \in Graphs :
          (gstate[g] = "live" \/ (gstate[g] = "dropped" /\ ~observed[g])) =>
              \A n \in names[g] : n[1] \in leases[g]
    /\ \A g \in Graphs : \A n \in names[g] :
          n[1] \in leases[g] => mapped[n[1]] /\ epoch[n[1]] = n[2]
    /\ \A i \in 1..Len(queue) :
          /\ queue[i].g \in Graphs
          /\ launched[queue[i].g]
          /\ queue[i].kind = "replay" =>
                (gstate[queue[i].g] = "live" \/ (gstate[queue[i].g] = "dropped" /\ ~observed[queue[i].g]))
          /\ queue[i].kind = "point" =>
                (gstate[queue[i].g] = "dropped" /\ ~observed[queue[i].g])
    /\ \A i, j \in 1..Len(queue) :
          (i < j /\ queue[i].kind = "point") => queue[j].g # queue[i].g

LcIndInv ==
    /\ TypeOKLc
    /\ (phase = "steady" =>
          /\ nextGen = 0 /\ keptGen = 0
          /\ \A b \in Buckets : role[b] = "none")
    /\ (phase = "preparing" =>
          /\ nextGen \in 1..MaxGen /\ nextGen > serving /\ keptGen = 0)
    /\ (phase = "trial" =>
          /\ nextGen = 0 /\ keptGen \in 1..MaxGen /\ keptGen < serving
          /\ \A b \in Buckets : role[b] # "switched")
    /\ \A x \in active :
          \/ (phase = "steady" /\ x[2] <= serving)
          \/ (phase = "preparing" /\ (x[2] <= serving \/ x[2] = nextGen))
          \/ (phase = "trial" /\ (x[2] <= keptGen \/ x[2] = serving))
    /\ \A x \in evictedUnexamined : x[2] < IF phase = "trial" THEN keptGen ELSE serving
    /\ active \cap evictedUnexamined = {}

CapIndInv ==
    /\ TypeOKCap
    /\ retired \subseteq bgCancelled
    /\ drained \subseteq retired
    /\ \A x \in stash : x[1] \notin bgCancelled
    /\ \A x \in CaptureGens \X WorkerKeys : coldState[x] = "stashed" => ~CapIsColdBlocked(x[1])
    /\ \A g \in queuedWork : g \notin bgCancelled
    /\ \A p \in renewPending : p[2] \notin retired /\ p[2] \notin drained
    /\ \A g \in drained : ~CapGenLeaseHeld(g)
    /\ ~staleInstallViolation
    /\ ~renewBlockedViolation

GateIndInv ==
    /\ TypeOKGate
    /\ ~(cpActiveA > 0 /\ cpActiveB > 0)
    /\ ~(drActiveA > 0 /\ drActiveB > 0)
    /\ (devWinHolder \in Threads => tDevWin[devWinHolder])
    /\ \A t \in Threads : tDevWin[t] => devWinHolder = t
    /\ (graphDrvHolder \in Threads => tGraphDrv[graphDrvHolder])
    /\ \A t \in Threads : tGraphDrv[t] => graphDrvHolder = t
    /\ (~grpGraphHeld => grpGraphMembers = {})
    /\ (~grpEagerHeld => grpEagerMembers = {})
    /\ \A t \in Threads : (t \in grpGraphMembers) <=> tGroupGraph[t]
    /\ \A t \in Threads : (t \in grpEagerMembers) <=> tGroupEager[t]
    /\ \A t \in Threads : ~(tCapDepth[t] > 0 /\ (tPlanDepth[t] > 0 \/ tGroupEager[t] \/ tEagerAcq[t]))
    /\ \A t \in Threads : ~((tGraphLaunch[t] \/ tGroupGraph[t] \/ tGroupEager[t]) /\ tDrvDepth[t] > 0)
    /\ \A t \in Threads : ~(tGroupGraph[t] /\ tGroupEager[t])
    /\ \A t \in Threads : tEagerAcq[t] => ~THoldsAtOrAbove(t, 3) /\ tCapDepth[t] = 0 /\ tPlanDepth[t] = 0
    /\ \A t \in Threads : tEagerAcq[t] => tWait[t] \in {"none", "eagerTier2A"}
    /\ \A t \in Threads : tWait[t] = "eagerTier2A" => tEagerAcq[t]
    /\ \A t \in Threads : tWait[t] # "none" => ~THoldsAtOrAbove(t, WaitRank(tWait[t]))

IndInv ==
    /\ LeaseIndInv
    /\ LcIndInv
    /\ CapIndInv
    /\ GateIndInv

(***************************************************************************)
(* Frame Lemmas (instant discharge for untouched sub-machines)             *)
(***************************************************************************)

LEMMA FrameLease ==
  ASSUME LeaseIndInv, UNCHANGED leaseVars
  PROVE  LeaseIndInv'
  BY DEF LeaseIndInv, TypeOKLease, leaseVars

LEMMA FrameLc ==
  ASSUME LcIndInv, UNCHANGED lcVars
  PROVE  LcIndInv'
  BY DEF LcIndInv, TypeOKLc, lcVars

LEMMA FrameCap ==
  ASSUME CapIndInv, UNCHANGED capVars
  PROVE  CapIndInv'
  BY DEF CapIndInv, TypeOKCap, capVars, CapGenLeaseHeld, CapIsColdBlocked

LEMMA FrameGate ==
  ASSUME GateIndInv, UNCHANGED gateVars
  PROVE  GateIndInv'
  BY DEF GateIndInv, TypeOKGate, THoldsAtOrAbove, gateVars

(***************************************************************************)
(* Initiation: Init => IndInv                                              *)
(***************************************************************************)

LEMMA InitImpliesIndInv == Init => IndInv
  <1> SUFFICES ASSUME Init PROVE IndInv
    OBVIOUS
  <1>1. LeaseIndInv
    <2>1. << >> \in Seq(Items) /\ Len(<< >>) = 0
      BY EmptySeq
    <2> QED
      BY <2>1, Assumptions DEF Init, LeaseIndInv, TypeOKLease, Sizes, Items
  <1>2. LcIndInv
    BY Assumptions DEF Init, LcIndInv, TypeOKLc, Sizes, BucketRoles
  <1>3. CapIndInv
    <2>1. IF CaptureGens = {} THEN TRUE
          ELSE (CHOOSE g \in CaptureGens : \A g2 \in CaptureGens : g <= g2) \in CaptureGens
      <3> SUFFICES ASSUME CaptureGens # {} PROVE (CHOOSE g \in CaptureGens : \A g2 \in CaptureGens : g <= g2) \in CaptureGens
        OBVIOUS
      <3>1. \E g \in CaptureGens : \A g2 \in CaptureGens : g <= g2
        <4> DEFINE P(n) == n \in CaptureGens
        <4>1. \E n \in Nat : P(n)
          BY Assumptions DEF Sizes, P
        <4>2. \E n \in Nat : P(n) /\ \A m \in 0..(n - 1) : ~P(m)
          <5> SUFFICES ASSUME ~(\E n \in Nat : P(n) /\ \A m \in 0..(n - 1) : ~P(m)) PROVE FALSE
            OBVIOUS
          <5> DEFINE Q(k) == \A m \in 0..k : ~P(m)
          <5>1. Q(0)
            BY DEF Q
          <5>2. \A k \in Nat : Q(k) => Q(k + 1)
            BY DEF Q
          <5>3. \A k \in Nat : Q(k)
            <6> HIDE DEF Q
            <6> QED
              BY <5>1, <5>2, NatInduction, IsaM("blast")
          <5>4. PICK n \in Nat : P(n)
            BY <4>1
          <5> QED
            BY <5>3, <5>4 DEF Q
        <4>3. PICK n \in Nat : P(n) /\ \A m \in 0..(n - 1) : ~P(m)
          BY <4>2
        <4> QED
          BY <4>3, Assumptions DEF Sizes, P
      <3> QED
        BY <3>1
    <2> QED
      BY <2>1, Assumptions DEF Init, CapIndInv, TypeOKCap, Sizes, WorkerKeys, ColdStates, CapIsColdBlocked
  <1>4. GateIndInv
    BY Assumptions DEF Init, GateIndInv, TypeOKGate, Sizes, WaitStates, THoldsAtOrAbove, WaitRank
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF IndInv

(***************************************************************************)
(* IndInv => Safety                                                        *)
(***************************************************************************)

LEMMA IndInvImpliesSafety == IndInv => Safety
  <1> SUFFICES ASSUME IndInv PROVE Safety
    OBVIOUS
  <1>1. TypeOK
    BY DEF IndInv, LeaseIndInv, LcIndInv, CapIndInv, GateIndInv,
           TypeOK, TypeOKLease, TypeOKLc, TypeOKCap, TypeOKGate
  <1>2. NoUnmappedUse /\ RetargetLeaseInherited
    BY DEF IndInv, LeaseIndInv, NoUnmappedUse, RetargetLeaseInherited, Addressable
  <1>3. UnexaminedNeverServedAsTrial
    BY Assumptions DEF IndInv, LcIndInv, TypeOKLc, UnexaminedNeverServedAsTrial, LcChosen, LcComputesAt, Design, BucketRoles
  <1>4. UnexaminedEvictedOnCommit /\ PendingEmptyBeforeCommit
    BY DEF IndInv, LcIndInv, UnexaminedEvictedOnCommit, PendingEmptyBeforeCommit
  <1>5. NoStaleInstallAfterCancel /\ NoStaleColdStash /\ NoUnmapWhileCaptureHoldsLease /\ RenewPreemptsColdCapture
    BY DEF IndInv, CapIndInv, NoStaleInstallAfterCancel, NoStaleColdStash,
           NoUnmapWhileCaptureHoldsLease, RenewPreemptsColdCapture
  <1>6. GateMutualExclusion /\ LockOrderAcyclic
    <2>1. GateMutualExclusion
      BY DEF IndInv, GateIndInv, GateMutualExclusion
    <2>2. \A t1, t2 \in Threads : WaitsOn(t1, t2) => THoldsAtOrAbove(t2, WaitRank(tWait[t1]))
      BY Assumptions DEF IndInv, GateIndInv, TypeOKGate, WaitsOn, THoldsAtOrAbove, WaitRank, WaitStates
    <2>3. \A t \in Threads, r1, r2 \in 1..4 : (r1 <= r2 /\ THoldsAtOrAbove(t, r2)) => THoldsAtOrAbove(t, r1)
      BY DEF THoldsAtOrAbove
    <2>4. \A t \in Threads : tWait[t] # "none" => WaitRank(tWait[t]) \in 1..4
      BY DEF IndInv, GateIndInv, TypeOKGate, WaitStates, WaitRank
    <2>5. NoSelfWait
      BY <2>2 DEF IndInv, GateIndInv, NoSelfWait, WaitsOn
    <2>6. \A t1, t2 \in Threads : (WaitsOn(t1, t2) /\ tWait[t2] # "none") => WaitRank(tWait[t1]) < WaitRank(tWait[t2])
      <3> SUFFICES ASSUME NEW t1 \in Threads, NEW t2 \in Threads, WaitsOn(t1, t2), tWait[t2] # "none"
                   PROVE  WaitRank(tWait[t1]) < WaitRank(tWait[t2])
        OBVIOUS
      <3>1. WaitRank(tWait[t1]) \in 1..4 /\ WaitRank(tWait[t2]) \in 1..4
        BY <2>4 DEF WaitsOn
      <3>2. THoldsAtOrAbove(t2, WaitRank(tWait[t1]))
        BY <2>2
      <3>3. ~THoldsAtOrAbove(t2, WaitRank(tWait[t2]))
        BY DEF IndInv, GateIndInv
      <3> QED
        BY <2>3, <3>1, <3>2, <3>3
    <2>7. NoTwoCycle
      <3> SUFFICES ASSUME NEW t1 \in Threads, NEW t2 \in Threads, WaitsOn(t1, t2), WaitsOn(t2, t1)
                   PROVE  FALSE
        BY DEF NoTwoCycle
      <3>1. tWait[t1] # "none" /\ tWait[t2] # "none"
        BY DEF WaitsOn
      <3>2. WaitRank(tWait[t1]) < WaitRank(tWait[t2]) /\ WaitRank(tWait[t2]) < WaitRank(tWait[t1])
        BY <2>6, <3>1
      <3>3. WaitRank(tWait[t1]) \in 1..4 /\ WaitRank(tWait[t2]) \in 1..4
        BY <2>4, <3>1
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <2>1, <2>5, <2>6, <2>7 DEF IndInv, GateIndInv, LockOrderAcyclic, WaitGraphAcyclic
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF Safety

(***************************************************************************)
(* Step Preservation: Part 1 (Lease & Retarget)                            *)
(***************************************************************************)

LEMMA CapturePreserves ==
  ASSUME IndInv, NEW g \in Graphs, NEW S \in SUBSET Ranges, Capture(g, S)
  PROVE  IndInv'
  <1>1. LeaseIndInv'
    BY Assumptions DEF IndInv, LeaseIndInv, TypeOKLease, Capture, Design, Sizes
  <1>2. LcIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLc, FrameCap, FrameGate DEF IndInv, Capture
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA RetargetPreserves ==
  ASSUME IndInv, NEW src \in Graphs, NEW dst \in Graphs, Retarget(src, dst)
  PROVE  IndInv'
  <1>1. LeaseIndInv'
    BY Assumptions DEF IndInv, LeaseIndInv, TypeOKLease, Retarget, Design, Sizes
  <1>2. LcIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLc, FrameCap, FrameGate DEF IndInv, Retarget
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LaunchPreserves ==
  ASSUME IndInv, NEW g \in Graphs, Launch(g)
  PROVE  IndInv'
  <1>1. LeaseIndInv'
    <2>1. [kind |-> "replay", g |-> g] \in Items
      BY DEF Items
    <2>2. /\ queue' \in Seq(Items)
          /\ Len(queue) \in Nat
          /\ Len(queue') = Len(queue) + 1
          /\ queue'[Len(queue) + 1] = [kind |-> "replay", g |-> g]
          /\ \A i \in 1..Len(queue) : queue'[i] = queue[i]
      BY <2>1, AppendProperties, LenProperties DEF IndInv, LeaseIndInv, TypeOKLease, Launch
    <2>3. \A i \in 1..Len(queue) : queue[i].kind = "point" => queue[i].g # g
      BY DEF IndInv, LeaseIndInv, Launch
    <2> QED
      BY <2>2, <2>3, Assumptions DEF IndInv, LeaseIndInv, TypeOKLease, Launch, Sizes
  <1>2. LcIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLc, FrameCap, FrameGate DEF IndInv, Launch
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA DropPreserves ==
  ASSUME IndInv, NEW g \in Graphs, Drop(g)
  PROVE  IndInv'
  <1>1. LeaseIndInv'
    <2> CASE launched[g]
      <3>1. [kind |-> "point", g |-> g] \in Items
        BY DEF Items
      <3>2. /\ queue' \in Seq(Items)
            /\ Len(queue) \in Nat
            /\ Len(queue') = Len(queue) + 1
            /\ queue'[Len(queue) + 1] = [kind |-> "point", g |-> g]
            /\ \A i \in 1..Len(queue) : queue'[i] = queue[i]
        BY <3>1, AppendProperties, LenProperties DEF IndInv, LeaseIndInv, TypeOKLease, Drop
      <3>3. \A i \in 1..Len(queue) : queue[i].kind = "point" => queue[i].g # g
        BY DEF IndInv, LeaseIndInv, Drop
      <3> QED
        BY <3>2, <3>3, Assumptions DEF IndInv, LeaseIndInv, TypeOKLease, Drop, Sizes
    <2> CASE ~launched[g]
      <3>1. \A i \in 1..Len(queue) : queue[i].g # g
        BY DEF IndInv, LeaseIndInv, Drop
      <3> QED
        BY <3>1 DEF IndInv, LeaseIndInv, TypeOKLease, Drop
    <2> QED
      OBVIOUS
  <1>2. LcIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLc, FrameCap, FrameGate DEF IndInv, Drop
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA PassPreserves ==
  ASSUME IndInv, Pass
  PROVE  IndInv'
  <1>1. LeaseIndInv'
    <2>1. queue \in Seq(Items) /\ queue # << >>
      BY DEF IndInv, LeaseIndInv, TypeOKLease, Pass
    <2>2. /\ queue' \in Seq(Items)
          /\ Len(queue) \in Nat /\ Len(queue) >= 1
          /\ Len(queue') = Len(queue) - 1
          /\ Head(queue) = queue[1]
          /\ \A i \in 1..Len(queue') : queue'[i] = queue[i + 1]
      BY <2>1, HeadTailProperties, LenProperties DEF Pass
    <2>3. Head(queue).kind = "point" => \A i \in 1..Len(queue') : queue'[i].g # Head(queue).g
      <3> SUFFICES ASSUME Head(queue).kind = "point", NEW i \in 1..Len(queue')
                   PROVE  queue'[i].g # Head(queue).g
        OBVIOUS
      <3>1. 1 \in 1..Len(queue) /\ i + 1 \in 1..Len(queue) /\ 1 < i + 1
        BY <2>2
      <3>2. queue[i + 1].g # queue[1].g
        BY <2>2, <3>1 DEF IndInv, LeaseIndInv
      <3> QED
        BY <2>2, <3>2
    <2>4. \A i, j \in 1..Len(queue') : (i < j /\ queue'[i].kind = "point") => queue'[j].g # queue'[i].g
      <3> SUFFICES ASSUME NEW i \in 1..Len(queue'), NEW j \in 1..Len(queue'),
                          i < j, queue'[i].kind = "point"
                   PROVE  queue'[j].g # queue'[i].g
        OBVIOUS
      <3>1. i + 1 \in 1..Len(queue) /\ j + 1 \in 1..Len(queue) /\ i + 1 < j + 1
        BY <2>2
      <3> QED
        BY <2>2, <3>1 DEF IndInv, LeaseIndInv
    <2>5. \A i \in 1..Len(queue') :
            /\ queue'[i].g \in Graphs
            /\ launched[queue'[i].g]
            /\ queue'[i].kind = "replay" =>
                  (gstate'[queue'[i].g] = "live" \/ (gstate'[queue'[i].g] = "dropped" /\ ~observed'[queue'[i].g]))
            /\ queue'[i].kind = "point" =>
                  (gstate'[queue'[i].g] = "dropped" /\ ~observed'[queue'[i].g])
      <3> SUFFICES ASSUME NEW i \in 1..Len(queue')
                   PROVE  /\ queue'[i].g \in Graphs
                          /\ launched[queue'[i].g]
                          /\ queue'[i].kind = "replay" =>
                                (gstate'[queue'[i].g] = "live" \/ (gstate'[queue'[i].g] = "dropped" /\ ~observed'[queue'[i].g]))
                          /\ queue'[i].kind = "point" =>
                                (gstate'[queue'[i].g] = "dropped" /\ ~observed'[queue'[i].g])
        OBVIOUS
      <3>1. i + 1 \in 1..Len(queue) /\ queue'[i] = queue[i + 1]
        BY <2>2
      <3> QED
        BY <2>3, <3>1 DEF IndInv, LeaseIndInv, TypeOKLease, Pass
    <2> QED
      BY <2>2, <2>4, <2>5, Assumptions DEF IndInv, LeaseIndInv, TypeOKLease, Pass, Sizes
  <1>2. LcIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLc, FrameCap, FrameGate DEF IndInv, Pass
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA ReturnPreserves ==
  ASSUME IndInv, NEW g \in Graphs, Return(g)
  PROVE  IndInv'
  <1>1. LeaseIndInv'
    BY Assumptions DEF IndInv, LeaseIndInv, TypeOKLease, Return, Design
  <1>2. LcIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLc, FrameCap, FrameGate DEF IndInv, Return
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GiveBackPreserves ==
  ASSUME IndInv, NEW r \in Ranges, GiveBack(r)
  PROVE  IndInv'
  <1>1. LeaseIndInv'
    BY DEF IndInv, LeaseIndInv, TypeOKLease, GiveBack
  <1>2. LcIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLc, FrameCap, FrameGate DEF IndInv, GiveBack
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA ReleasePreserves ==
  ASSUME IndInv, NEW r \in Ranges, Release(r)
  PROVE  IndInv'
  <1>1. LeaseIndInv'
    BY Assumptions DEF IndInv, LeaseIndInv, TypeOKLease, Release, Leased, Design
  <1>2. LcIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLc, FrameCap, FrameGate DEF IndInv, Release
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA RemapPreserves ==
  ASSUME IndInv, NEW r \in Ranges, Remap(r)
  PROVE  IndInv'
  <1>1. LeaseIndInv'
    BY Assumptions DEF IndInv, LeaseIndInv, TypeOKLease, Remap, Sizes
  <1>2. LcIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLc, FrameCap, FrameGate DEF IndInv, Remap
  <1> QED
    BY <1>1, <1>2 DEF IndInv

(***************************************************************************)
(* Step Preservation: Part 2 (Dual-Generation Lifecycle)                   *)
(***************************************************************************)

LEMMA LcInstallSteadyPreserves ==
  ASSUME IndInv, NEW b \in Buckets, LcInstallSteady(b)
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY DEF IndInv, LcIndInv, TypeOKLc, LcInstallSteady
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcInstallSteady
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcPreparePreserves ==
  ASSUME IndInv, NEW n \in 1..MaxGen, NEW E \in SUBSET Buckets, LcPrepare(n, E)
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY DEF IndInv, LcIndInv, TypeOKLc, BucketRoles, LcPrepare
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcPrepare
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcInstallBgPreserves ==
  ASSUME IndInv, NEW b \in Buckets, NEW g \in 1..MaxGen, LcInstallBg(b, g)
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY DEF IndInv, LcIndInv, TypeOKLc, BucketRoles, LcInstallBg
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcInstallBg
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcInstallOnDemandPreserves ==
  ASSUME IndInv, NEW b \in Buckets, NEW g \in 1..MaxGen, LcInstallOnDemand(b, g)
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY DEF IndInv, LcIndInv, TypeOKLc, BucketRoles, LcInstallOnDemand
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcInstallOnDemand
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcSwitchBucketPreserves ==
  ASSUME IndInv, NEW b \in Buckets, LcSwitchBucket(b)
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY DEF IndInv, LcIndInv, TypeOKLc, BucketRoles, LcSwitchBucket
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcSwitchBucket
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcSwitchPreserves ==
  ASSUME IndInv, LcSwitch
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY DEF IndInv, LcIndInv, TypeOKLc, BucketRoles, LcSwitch
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcSwitch
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcCommitPreserves ==
  ASSUME IndInv, LcCommit
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY Assumptions DEF IndInv, LcIndInv, TypeOKLc, BucketRoles, LcCommit, Design
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcCommit
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcRollbackPreserves ==
  ASSUME IndInv, LcRollback
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY Assumptions DEF IndInv, LcIndInv, TypeOKLc, BucketRoles, LcRollback, Sizes
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcRollback
  <1> QED
    BY <1>1, <1>2 DEF IndInv

(***************************************************************************)
(* Step Preservation: Part 3 (Capture Coordinator)                         *)
(***************************************************************************)

LEMMA CapSubmitWorkPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapSubmitWork(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapSubmitWork, CapGenLeaseHeld, CapIsColdBlocked
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapSubmitWork
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapCancelBgOlderPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapCancelBgOlder(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapCancelBgOlder, CapGenLeaseHeld, CapIsColdBlocked
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapCancelBgOlder
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapCancelAndDrainPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapCancelAndDrain(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapCancelAndDrain, CapGenLeaseHeld, CapIsColdBlocked, ColdStates
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapCancelAndDrain
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapEnqueueRenewPreserves ==
  ASSUME IndInv, NEW r \in Runners, NEW g \in CaptureGens, CapEnqueueRenew(r, g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapEnqueueRenew, CapGenLeaseHeld, CapIsColdBlocked
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapEnqueueRenew
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapRunRenewPreserves ==
  ASSUME IndInv, NEW r \in Runners, NEW g \in CaptureGens, CapRunRenew(r, g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapRunRenew, CapGenLeaseHeld, CapIsColdBlocked
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapRunRenew
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapCompleteDrainPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapCompleteDrain(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY Assumptions DEF IndInv, CapIndInv, TypeOKCap, CapCompleteDrain, CapGenLeaseHeld, CapIsColdBlocked, Design
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapCompleteDrain
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapStartBgWorkPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapStartBgWork(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY Assumptions DEF IndInv, CapIndInv, TypeOKCap, CapStartBgWork, CapGenLeaseHeld, CapIsColdBlocked, Design
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapStartBgWork
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapFinishBgBucketPreserves ==
  ASSUME IndInv, NEW k \in WorkerKeys, CapFinishBgBucket(k)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY Assumptions DEF IndInv, CapIndInv, TypeOKCap, CapFinishBgBucket, CapGenLeaseHeld, CapIsColdBlocked, Design
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapFinishBgBucket
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapFinishActiveWorkPreserves ==
  ASSUME IndInv, CapFinishActiveWork
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY Assumptions DEF IndInv, CapIndInv, TypeOKCap, CapFinishActiveWork, CapGenLeaseHeld, CapIsColdBlocked, Sizes
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapFinishActiveWork
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapTakeForInstallPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, NEW k \in WorkerKeys, CapTakeForInstall(g, k)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapTakeForInstall, CapGenLeaseHeld, CapIsColdBlocked
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapTakeForInstall
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapCancelInFlightColdPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapCancelInFlightCold(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapCancelInFlightCold, CapGenLeaseHeld, CapIsColdBlocked, ColdStates
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapCancelInFlightCold
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapCommitColdPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapCommitCold(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY Assumptions DEF IndInv, CapIndInv, TypeOKCap, CapCommitCold, CapGenLeaseHeld, CapIsColdBlocked,
                       ColdStates, Design
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapCommitCold
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapTryStartColdPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, NEW k \in WorkerKeys, CapTryStartCold(g, k)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapTryStartCold, CapGenLeaseHeld, CapIsColdBlocked, ColdStates
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapTryStartCold
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapBeginActiveColdPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapBeginActiveCold(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapBeginActiveCold, CapGenLeaseHeld, CapIsColdBlocked
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapBeginActiveCold
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapFinishActiveColdPreserves ==
  ASSUME IndInv, CapFinishActiveCold
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY Assumptions DEF IndInv, CapIndInv, TypeOKCap, CapFinishActiveCold, CapGenLeaseHeld,
                       CapIsColdBlocked, Sizes
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapFinishActiveCold
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapFinishColdPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, NEW k \in WorkerKeys,
         NEW outcome \in {"stashed", "retryable", "failed", "cancelled"},
         CapFinishCold(g, k, outcome)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapFinishCold, CapGenLeaseHeld, CapIsColdBlocked, ColdStates
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapFinishCold
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapTakeColdForInstallPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, NEW k \in WorkerKeys, CapTakeColdForInstall(g, k)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapTakeColdForInstall, CapGenLeaseHeld, CapIsColdBlocked, ColdStates
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapTakeColdForInstall
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapDiscardColdPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, NEW k \in WorkerKeys, NEW permanent \in BOOLEAN,
         CapDiscardCold(g, k, permanent)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapDiscardCold, CapGenLeaseHeld, CapIsColdBlocked, ColdStates
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapDiscardCold
  <1> QED
    BY <1>1, <1>2 DEF IndInv

(***************************************************************************)
(* Step Preservation: Part 4 (Production Gates, GroupHold & Five-Rank Wait)*)
(***************************************************************************)

LEMMA GateDevWinPreserves ==
  ASSUME IndInv, NEW t \in Threads,
         GateBeginWaitDevWin(t) \/ GateEnterDevWin(t) \/ GateExitDevWin(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    <2>1. CASE GateBeginWaitDevWin(t)
      BY <2>1, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateBeginWaitDevWin
    <2>2. CASE GateEnterDevWin(t)
      BY <2>2, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateEnterDevWin
    <2>3. CASE GateExitDevWin(t)
      BY <2>3, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateExitDevWin
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateBeginWaitDevWin, GateEnterDevWin, GateExitDevWin
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateCapturePreserves ==
  ASSUME IndInv, NEW t \in Threads,
         GateBeginWaitCapture(t) \/ GateEnterCapture(t) \/ GateExitCapture(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    <2>1. CASE GateBeginWaitCapture(t)
      BY <2>1, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanTryCapture, CpCanEnterA, GateBeginWaitCapture
    <2>2. CASE GateEnterCapture(t)
      BY <2>2, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanTryCapture, CpCanEnterA, GateEnterCapture
    <2>3. CASE GateExitCapture(t)
      BY <2>3, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateExitCapture
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateBeginWaitCapture, GateEnterCapture, GateExitCapture
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GatePlanPreserves ==
  ASSUME IndInv, NEW t \in Threads,
         GateBeginWaitPlan(t) \/ GateEnterPlan(t) \/ GateExitPlan(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    <2>1. CASE GateBeginWaitPlan(t)
      BY <2>1, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanTryPlan, CpCanEnterB, GateBeginWaitPlan
    <2>2. CASE GateEnterPlan(t)
      BY <2>2, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanTryPlan, CpCanEnterB, GateEnterPlan
    <2>3. CASE GateExitPlan(t)
      BY <2>3, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateExitPlan
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateBeginWaitPlan, GateEnterPlan, GateExitPlan
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateGraphDrvPreserves ==
  ASSUME IndInv, NEW t \in Threads,
         GateBeginWaitGraphDrv(t) \/ GateEnterGraphDrv(t) \/ GateExitGraphDrv(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    <2>1. CASE GateBeginWaitGraphDrv(t)
      BY <2>1, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateBeginWaitGraphDrv
    <2>2. CASE GateEnterGraphDrv(t)
      BY <2>2, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateEnterGraphDrv
    <2>3. CASE GateExitGraphDrv(t)
      BY <2>3, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateExitGraphDrv
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateBeginWaitGraphDrv, GateEnterGraphDrv, GateExitGraphDrv
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateGraphLaunchPreserves ==
  ASSUME IndInv, NEW t \in Threads,
         GateBeginWaitGraphLaunch(t) \/ GateEnterGraphLaunch(t) \/ GateExitGraphLaunch(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    <2>1. CASE GateBeginWaitGraphLaunch(t)
      BY <2>1, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, TNeedsGraphLaunchLock, DrCanEnterA,
                               GateBeginWaitGraphLaunch
    <2>2. CASE GateEnterGraphLaunch(t)
      BY <2>2, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, TNeedsGraphLaunchLock, DrCanEnterA,
                               GateEnterGraphLaunch
    <2>3. CASE GateExitGraphLaunch(t)
      BY <2>3, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateExitGraphLaunch
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateBeginWaitGraphLaunch, GateEnterGraphLaunch, GateExitGraphLaunch
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateDriverOpPreserves ==
  ASSUME IndInv, NEW t \in Threads,
         GateBeginDeferDriverOp(t) \/ GateEndDeferDriverOp(t)
         \/ GateBeginWaitDriverOp(t) \/ GateEnterDriverOp(t) \/ GateExitDriverOp(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    <2>1. CASE GateBeginDeferDriverOp(t)
      BY <2>1, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanTryDriverOp, DrShouldDeferB,
                               GateBeginDeferDriverOp
    <2>2. CASE GateEndDeferDriverOp(t)
      BY <2>2, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, DrShouldDeferB, GateEndDeferDriverOp
    <2>3. CASE GateBeginWaitDriverOp(t)
      BY <2>3, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanTryDriverOp, DrCanEnterB, DrShouldDeferB,
                               GateBeginWaitDriverOp
    <2>4. CASE GateEnterDriverOp(t)
      BY <2>4, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanTryDriverOp, DrCanEnterB, DrShouldDeferB,
                               GateEnterDriverOp
    <2>5. CASE GateExitDriverOp(t)
      BY <2>5, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateExitDriverOp
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateBeginDeferDriverOp, GateEndDeferDriverOp,
                                         GateBeginWaitDriverOp, GateEnterDriverOp, GateExitDriverOp
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateGroupGraphPreserves ==
  ASSUME IndInv, NEW t \in Threads,
         GateBeginWaitGroupGraph(t) \/ GateAcquireGroupGraph(t)
         \/ GateJoinGroupGraph(t) \/ GateLeaveGroupGraph(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    <2>1. CASE GateBeginWaitGroupGraph(t)
      BY <2>1, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanAcquireGroupGraph, DrCanEnterA,
                               GateBeginWaitGroupGraph
    <2>2. CASE GateAcquireGroupGraph(t)
      BY <2>2, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanAcquireGroupGraph, DrCanEnterA,
                               GateAcquireGroupGraph
    <2>3. CASE GateJoinGroupGraph(t)
      BY <2>3, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanJoinGroupGraph, GateJoinGroupGraph
    <2>4. CASE GateLeaveGroupGraph(t)
      BY <2>4, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateLeaveGroupGraph
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateBeginWaitGroupGraph, GateAcquireGroupGraph,
                                         GateJoinGroupGraph, GateLeaveGroupGraph
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateGroupEagerPreserves ==
  ASSUME IndInv, NEW t \in Threads,
         GateBeginWaitGroupEagerT1(t) \/ GateAcquireGroupEagerT1(t)
         \/ GateBeginWaitGroupEagerT2(t) \/ GateAcquireGroupEagerT2(t)
         \/ GateJoinGroupEager(t) \/ GateLeaveGroupEager(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    <2>1. CASE GateBeginWaitGroupEagerT1(t)
      BY <2>1, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanAcquireGroupEager, CpCanEnterB,
                               GateBeginWaitGroupEagerT1
    <2>2. CASE GateAcquireGroupEagerT1(t)
      BY <2>2, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanAcquireGroupEager, CpCanEnterB,
                               GateAcquireGroupEagerT1
    <2>3. CASE GateBeginWaitGroupEagerT2(t)
      BY <2>3, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, DrCanEnterA, GateBeginWaitGroupEagerT2
    <2>4. CASE GateAcquireGroupEagerT2(t)
      BY <2>4, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, DrCanEnterA, GateAcquireGroupEagerT2
    <2>5. CASE GateJoinGroupEager(t)
      BY <2>5, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, CanJoinGroupEager, GateJoinGroupEager
    <2>6. CASE GateLeaveGroupEager(t)
      BY <2>6, Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                               THoldsAtOrAbove, GateLeaveGroupEager
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateBeginWaitGroupEagerT1, GateAcquireGroupEagerT1,
                                         GateBeginWaitGroupEagerT2, GateAcquireGroupEagerT2,
                                         GateJoinGroupEager, GateLeaveGroupEager
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateReleaseGroupPreserves ==
  ASSUME IndInv, GateReleaseGroupGraph \/ GateReleaseGroupEager
  PROVE  IndInv'
  <1>1. GateIndInv'
    BY Assumptions DEF IndInv, GateIndInv, TypeOKGate, Design, Sizes, WaitStates, WaitRank,
                       THoldsAtOrAbove, GateReleaseGroupGraph, GateReleaseGroupEager
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateReleaseGroupGraph, GateReleaseGroupEager
  <1> QED
    BY <1>1, <1>2 DEF IndInv

(***************************************************************************)
(* Combined Inductive Step & Main Unbounded Safety Theorem                 *)
(***************************************************************************)

LEMMA NextPreservesIndInv == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
    OBVIOUS
  <1>1. CASE UNCHANGED vars
    BY <1>1, FrameLease, FrameLc, FrameCap, FrameGate DEF IndInv, vars
  <1>2. CASE Next
    <2>1. CASE \E g \in Graphs, S \in SUBSET Ranges : Capture(g, S)
      BY <2>1, CapturePreserves
    <2>2. CASE \E src, dst \in Graphs : Retarget(src, dst)
      BY <2>2, RetargetPreserves
    <2>3. CASE \E g \in Graphs : Launch(g) \/ Drop(g) \/ Return(g)
      BY <2>3, LaunchPreserves, DropPreserves, ReturnPreserves
    <2>4. CASE Pass
      BY <2>4, PassPreserves
    <2>5. CASE \E r \in Ranges : GiveBack(r) \/ Release(r) \/ Remap(r)
      BY <2>5, GiveBackPreserves, ReleasePreserves, RemapPreserves
    <2>6. CASE \E b \in Buckets : LcInstallSteady(b) \/ LcSwitchBucket(b)
      BY <2>6, LcInstallSteadyPreserves, LcSwitchBucketPreserves
    <2>7. CASE \E n \in 1..MaxGen, E \in SUBSET Buckets : LcPrepare(n, E)
      BY <2>7, LcPreparePreserves
    <2>8. CASE \E b \in Buckets, g \in 1..MaxGen : LcInstallBg(b, g) \/ LcInstallOnDemand(b, g)
      BY <2>8, LcInstallBgPreserves, LcInstallOnDemandPreserves
    <2>9. CASE LcSwitch \/ LcCommit \/ LcRollback
      BY <2>9, LcSwitchPreserves, LcCommitPreserves, LcRollbackPreserves
    <2>10. CASE \E g \in CaptureGens : CapSubmitWork(g) \/ CapCancelBgOlder(g) \/ CapCancelAndDrain(g)
                                        \/ CapCompleteDrain(g) \/ CapStartBgWork(g)
                                        \/ CapCancelInFlightCold(g) \/ CapCommitCold(g)
                                        \/ CapBeginActiveCold(g)
      BY <2>10, CapSubmitWorkPreserves, CapCancelBgOlderPreserves, CapCancelAndDrainPreserves,
                CapCompleteDrainPreserves, CapStartBgWorkPreserves,
                CapCancelInFlightColdPreserves, CapCommitColdPreserves, CapBeginActiveColdPreserves
    <2>11. CASE \E r \in Runners, g \in CaptureGens : CapEnqueueRenew(r, g) \/ CapRunRenew(r, g)
      BY <2>11, CapEnqueueRenewPreserves, CapRunRenewPreserves
    <2>12. CASE \E k \in WorkerKeys : CapFinishBgBucket(k)
      BY <2>12, CapFinishBgBucketPreserves
    <2>13. CASE CapFinishActiveWork \/ CapFinishActiveCold
      BY <2>13, CapFinishActiveWorkPreserves, CapFinishActiveColdPreserves
    <2>14. CASE \E g \in CaptureGens, k \in WorkerKeys :
                  CapTakeForInstall(g, k) \/ CapTryStartCold(g, k) \/ CapTakeColdForInstall(g, k)
      BY <2>14, CapTakeForInstallPreserves, CapTryStartColdPreserves, CapTakeColdForInstallPreserves
    <2>14b. CASE \E g \in CaptureGens, k \in WorkerKeys, outcome \in {"stashed", "retryable", "failed", "cancelled"} :
                  CapFinishCold(g, k, outcome)
      BY <2>14b, CapFinishColdPreserves
    <2>14c. CASE \E g \in CaptureGens, k \in WorkerKeys, permanent \in BOOLEAN :
                  CapDiscardCold(g, k, permanent)
      BY <2>14c, CapDiscardColdPreserves
    <2>15. CASE \E t \in Threads :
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
      BY <2>15, GateDevWinPreserves, GateCapturePreserves, GatePlanPreserves,
                GateGraphDrvPreserves, GateGraphLaunchPreserves, GateDriverOpPreserves,
                GateGroupGraphPreserves, GateGroupEagerPreserves
    <2>16. CASE GateReleaseGroupGraph \/ GateReleaseGroupEager
      BY <2>16, GateReleaseGroupPreserves
    <2> QED
      BY <1>2, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9,
         <2>10, <2>11, <2>12, <2>13, <2>14, <2>14b, <2>14c, <2>15, <2>16 DEF Next
  <1> QED
    BY <1>1, <1>2

THEOREM UnboundedSafety == Spec => []Safety
  <1>1. Init => IndInv
    BY InitImpliesIndInv
  <1>2. IndInv /\ [Next]_vars => IndInv'
    BY NextPreservesIndInv
  <1>3. Spec => []IndInv
    BY <1>1, <1>2, PTL DEF Spec
  <1> QED
    BY <1>3, IndInvImpliesSafety, PTL
=============================================================================
