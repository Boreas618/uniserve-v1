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
    /\ examined \in SUBSET Buckets
    /\ pending \in SUBSET Buckets
    /\ switched \in SUBSET Buckets
    /\ held \in SUBSET Buckets
    /\ unexamined \in SUBSET Buckets
    /\ active \in SUBSET (Buckets \X (1..MaxGen))
    /\ evictedUnexamined \in SUBSET (Buckets \X (1..MaxGen))

TypeOKCap ==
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

TypeOKGate ==
    /\ cpActiveA \in Nat /\ cpActiveB \in Nat /\ cpWaitA \in Nat /\ cpWaitB \in Nat
    /\ cpPreferA \in BOOLEAN
    /\ drActiveA \in Nat /\ drActiveB \in Nat /\ drWaitA \in Nat /\ drWaitB \in Nat
    /\ drPreferA \in BOOLEAN
    /\ tCapDepth \in [Threads -> 0..MaxDepth]
    /\ tPlanDepth \in [Threads -> 0..MaxDepth]
    /\ tDrvDepth \in [Threads -> 0..MaxDepth]
    /\ tSubmitActive \in [Threads -> BOOLEAN]
    /\ lockOrderViolation \in BOOLEAN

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
          /\ examined = {} /\ pending = {} /\ switched = {} /\ held = {} /\ unexamined = {})
    /\ (phase = "preparing" =>
          /\ nextGen \in 1..MaxGen /\ nextGen > serving /\ keptGen = 0
          /\ held = {}
          /\ pending \subseteq examined
          /\ switched \subseteq examined
          /\ switched \cap pending = {}
          /\ unexamined \cap examined = {})
    /\ (phase = "trial" =>
          /\ nextGen = 0 /\ keptGen \in 1..MaxGen /\ keptGen < serving
          /\ examined = {} /\ switched = {}
          /\ pending \subseteq held
          /\ unexamined \cap held = {})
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
    /\ \A g \in queuedWork : g \notin bgCancelled
    /\ \A p \in renewPending : p[2] \notin retired /\ p[2] \notin drained
    /\ \A g \in drained : ~CapGenLeaseHeld(g)
    /\ ~staleInstallViolation
    /\ ~renewBlockedViolation

GateIndInv ==
    /\ TypeOKGate
    /\ ~(cpActiveA > 0 /\ cpActiveB > 0)
    /\ ~(drActiveA > 0 /\ drActiveB > 0)
    /\ ~lockOrderViolation
    /\ \A t \in Threads : ~(tCapDepth[t] > 0 /\ tPlanDepth[t] > 0)
    /\ \A t \in Threads : ~(tSubmitActive[t] /\ tDrvDepth[t] > 0)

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
  BY DEF CapIndInv, TypeOKCap, capVars, CapGenLeaseHeld

LEMMA FrameGate ==
  ASSUME GateIndInv, UNCHANGED gateVars
  PROVE  GateIndInv'
  BY DEF GateIndInv, TypeOKGate, gateVars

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
    BY Assumptions DEF Init, LcIndInv, TypeOKLc, Sizes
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
      BY <2>1, Assumptions DEF Init, CapIndInv, TypeOKCap, Sizes, WorkerKeys
  <1>4. GateIndInv
    BY Assumptions DEF Init, GateIndInv, TypeOKGate, Sizes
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
    BY Assumptions DEF IndInv, LcIndInv, TypeOKLc, UnexaminedNeverServedAsTrial, LcChosen, Design
  <1>4. UnexaminedEvictedOnCommit /\ PendingEmptyBeforeCommit
    BY DEF IndInv, LcIndInv, UnexaminedEvictedOnCommit, PendingEmptyBeforeCommit
  <1>5. NoStaleInstallAfterCancel /\ NoUnmapWhileCaptureHoldsLease /\ RenewPreemptsColdCapture
    BY DEF IndInv, CapIndInv, NoStaleInstallAfterCancel, NoUnmapWhileCaptureHoldsLease, RenewPreemptsColdCapture
  <1>6. GateMutualExclusion /\ LockOrderAcyclic
    BY DEF IndInv, GateIndInv, GateMutualExclusion, LockOrderAcyclic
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
    BY DEF IndInv, LcIndInv, TypeOKLc, LcPrepare
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcPrepare
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcInstallBgPreserves ==
  ASSUME IndInv, NEW b \in Buckets, NEW g \in 1..MaxGen, LcInstallBg(b, g)
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY DEF IndInv, LcIndInv, TypeOKLc, LcInstallBg
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcInstallBg
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcInstallOnDemandPreserves ==
  ASSUME IndInv, NEW b \in Buckets, NEW g \in 1..MaxGen, LcInstallOnDemand(b, g)
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY DEF IndInv, LcIndInv, TypeOKLc, LcInstallOnDemand
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcInstallOnDemand
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcSwitchBucketPreserves ==
  ASSUME IndInv, NEW b \in Buckets, LcSwitchBucket(b)
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY DEF IndInv, LcIndInv, TypeOKLc, LcSwitchBucket
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcSwitchBucket
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcSwitchPreserves ==
  ASSUME IndInv, LcSwitch
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY DEF IndInv, LcIndInv, TypeOKLc, LcSwitch
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcSwitch
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcCommitPreserves ==
  ASSUME IndInv, LcCommit
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY Assumptions DEF IndInv, LcIndInv, TypeOKLc, LcCommit, Design
  <1>2. LeaseIndInv' /\ CapIndInv' /\ GateIndInv'
    BY FrameLease, FrameCap, FrameGate DEF IndInv, LcCommit
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA LcRollbackPreserves ==
  ASSUME IndInv, LcRollback
  PROVE  IndInv'
  <1>1. LcIndInv'
    BY Assumptions DEF IndInv, LcIndInv, TypeOKLc, LcRollback, Sizes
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
    BY DEF IndInv, CapIndInv, TypeOKCap, CapSubmitWork, CapGenLeaseHeld
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapSubmitWork
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapCancelBgOlderPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapCancelBgOlder(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapCancelBgOlder, CapGenLeaseHeld
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapCancelBgOlder
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapCancelAndDrainPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapCancelAndDrain(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapCancelAndDrain, CapGenLeaseHeld
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapCancelAndDrain
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapEnqueueRenewPreserves ==
  ASSUME IndInv, NEW r \in Runners, NEW g \in CaptureGens, CapEnqueueRenew(r, g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapEnqueueRenew, CapGenLeaseHeld
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapEnqueueRenew
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapRunRenewPreserves ==
  ASSUME IndInv, NEW r \in Runners, NEW g \in CaptureGens, CapRunRenew(r, g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapRunRenew, CapGenLeaseHeld
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapRunRenew
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapCompleteDrainPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapCompleteDrain(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY Assumptions DEF IndInv, CapIndInv, TypeOKCap, CapCompleteDrain, CapGenLeaseHeld, Design
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapCompleteDrain
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapStartBgWorkPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, CapStartBgWork(g)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY Assumptions DEF IndInv, CapIndInv, TypeOKCap, CapStartBgWork, CapGenLeaseHeld, Design
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapStartBgWork
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapFinishBgBucketPreserves ==
  ASSUME IndInv, NEW k \in WorkerKeys, CapFinishBgBucket(k)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY Assumptions DEF IndInv, CapIndInv, TypeOKCap, CapFinishBgBucket, CapGenLeaseHeld, Design
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapFinishBgBucket
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapFinishActiveWorkPreserves ==
  ASSUME IndInv, CapFinishActiveWork
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY Assumptions DEF IndInv, CapIndInv, TypeOKCap, CapFinishActiveWork, CapGenLeaseHeld, Sizes
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapFinishActiveWork
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA CapTakeForInstallPreserves ==
  ASSUME IndInv, NEW g \in CaptureGens, NEW k \in WorkerKeys, CapTakeForInstall(g, k)
  PROVE  IndInv'
  <1>1. CapIndInv'
    BY DEF IndInv, CapIndInv, TypeOKCap, CapTakeForInstall, CapGenLeaseHeld
  <1>2. LeaseIndInv' /\ LcIndInv' /\ GateIndInv'
    BY FrameLease, FrameLc, FrameGate DEF IndInv, CapTakeForInstall
  <1> QED
    BY <1>1, <1>2 DEF IndInv

(***************************************************************************)
(* Step Preservation: Part 4 (Two-Tier Gate)                               *)
(***************************************************************************)

LEMMA GateEnterCapturePreserves ==
  ASSUME IndInv, NEW t \in Threads, GateEnterCapture(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    BY Assumptions DEF IndInv, GateIndInv, TypeOKGate, GateEnterCapture, CpCanEnterA, Design, Sizes
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateEnterCapture
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateExitCapturePreserves ==
  ASSUME IndInv, NEW t \in Threads, GateExitCapture(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    BY Assumptions DEF IndInv, GateIndInv, TypeOKGate, GateExitCapture, Sizes
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateExitCapture
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateEnterPlanPreserves ==
  ASSUME IndInv, NEW t \in Threads, GateEnterPlan(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    BY Assumptions DEF IndInv, GateIndInv, TypeOKGate, GateEnterPlan, CpCanEnterB, Design, Sizes
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateEnterPlan
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateExitPlanPreserves ==
  ASSUME IndInv, NEW t \in Threads, GateExitPlan(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    BY Assumptions DEF IndInv, GateIndInv, TypeOKGate, GateExitPlan, Sizes
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateExitPlan
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateEnterSubmitPreserves ==
  ASSUME IndInv, NEW t \in Threads, GateEnterSubmit(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    BY Assumptions DEF IndInv, GateIndInv, TypeOKGate, GateEnterSubmit, DrCanEnterA, Design, Sizes
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateEnterSubmit
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateExitSubmitPreserves ==
  ASSUME IndInv, NEW t \in Threads, GateExitSubmit(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    BY Assumptions DEF IndInv, GateIndInv, TypeOKGate, GateExitSubmit, Sizes
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateExitSubmit
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateEnterDriverOpPreserves ==
  ASSUME IndInv, NEW t \in Threads, GateEnterDriverOp(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    BY Assumptions DEF IndInv, GateIndInv, TypeOKGate, GateEnterDriverOp, DrCanEnterB, Design, Sizes
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateEnterDriverOp
  <1> QED
    BY <1>1, <1>2 DEF IndInv

LEMMA GateExitDriverOpPreserves ==
  ASSUME IndInv, NEW t \in Threads, GateExitDriverOp(t)
  PROVE  IndInv'
  <1>1. GateIndInv'
    BY Assumptions DEF IndInv, GateIndInv, TypeOKGate, GateExitDriverOp, Sizes
  <1>2. LeaseIndInv' /\ LcIndInv' /\ CapIndInv'
    BY FrameLease, FrameLc, FrameCap DEF IndInv, GateExitDriverOp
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
      BY <2>10, CapSubmitWorkPreserves, CapCancelBgOlderPreserves, CapCancelAndDrainPreserves,
                CapCompleteDrainPreserves, CapStartBgWorkPreserves
    <2>11. CASE \E r \in Runners, g \in CaptureGens : CapEnqueueRenew(r, g) \/ CapRunRenew(r, g)
      BY <2>11, CapEnqueueRenewPreserves, CapRunRenewPreserves
    <2>12. CASE \E k \in WorkerKeys : CapFinishBgBucket(k)
      BY <2>12, CapFinishBgBucketPreserves
    <2>13. CASE CapFinishActiveWork
      BY <2>13, CapFinishActiveWorkPreserves
    <2>14. CASE \E g \in CaptureGens, k \in WorkerKeys : CapTakeForInstall(g, k)
      BY <2>14, CapTakeForInstallPreserves
    <2>15. CASE \E t \in Threads :
                  GateEnterCapture(t) \/ GateExitCapture(t)
                  \/ GateEnterPlan(t) \/ GateExitPlan(t)
                  \/ GateEnterSubmit(t) \/ GateExitSubmit(t)
                  \/ GateEnterDriverOp(t) \/ GateExitDriverOp(t)
      BY <2>15, GateEnterCapturePreserves, GateExitCapturePreserves,
                GateEnterPlanPreserves, GateExitPlanPreserves,
                GateEnterSubmitPreserves, GateExitSubmitPreserves,
                GateEnterDriverOpPreserves, GateExitDriverOpPreserves
    <2> QED
      BY <1>2, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9,
         <2>10, <2>11, <2>12, <2>13, <2>14, <2>15 DEF Next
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
