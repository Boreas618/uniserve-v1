----------------------------- MODULE ExecProof ------------------------------
(***************************************************************************)
(* The TLAPS proof of `KvExecutor`'s safety guarantees (X1 to X4, the      *)
(* buffer pool model's assumptions A1 to A4):                              *)
(*     Spec => []Safety   (Mapped, Stamped, Completed, Isolated)           *)
(*     Spec => Rising     ([][word' >= word]_vars)                         *)
(* under `Design` (no hazard switched on) and `Sizes`.                     *)
(***************************************************************************)
EXTENDS ExecInductive, SequenceTheorems, NaturalsInduction, TLAPS

ASSUME ExecAssumptions == Design /\ Sizes

-----------------------------------------------------------------------------
(* Min and Max of a non-empty bounded set of natural numbers.              *)

LEMMA MinNatProp ==
  ASSUME NEW S, S \subseteq Nat, S # {}
  PROVE  /\ Min(S) \in S
         /\ \A y \in S : Min(S) <= y
  <1>1. PICK n \in S : TRUE
    BY S # {}
  <1> DEFINE P(k) == k \in S
  <1>2. n \in Nat /\ P(n)
    BY <1>1 DEF P
  <1>3. HIDE DEF P
  <1>4. \E m \in Nat : P(m) /\ \A k \in 0..(m - 1) : ~P(k)
    BY <1>2, SmallestNatural
  <1>5. PICK m \in Nat : m \in S /\ \A k \in 0..(m - 1) : k \notin S
    BY <1>4 DEF P
  <1>6. \A y \in S : m <= y
    <2> SUFFICES ASSUME NEW y \in S PROVE m <= y OBVIOUS
    <2>1. y \in Nat BY S \subseteq Nat
    <2>2. ~(y < m) BY <1>5, <2>1
    <2> QED BY <2>1, <2>2
  <1>7. \E x \in S : \A y \in S : x <= y
    BY <1>5, <1>6
  <1> QED BY <1>7 DEF Min

LEMMA MaxNatProp ==
  ASSUME NEW B \in Nat, NEW S, S \subseteq 0..B, S # {}
  PROVE  /\ Max(S) \in S
         /\ \A y \in S : y <= Max(S)
  <1> DEFINE T == {B - x : x \in S}
  <1>1. T \subseteq Nat /\ T # {}
    BY S # {}, S \subseteq 0..B
  <1>2. Min(T) \in T /\ \A z \in T : Min(T) <= z
    BY <1>1, MinNatProp
  <1>3. PICK m \in S : B - m = Min(T)
    BY <1>2
  <1>4. \A y \in S : y <= m
    <2> SUFFICES ASSUME NEW y \in S PROVE y <= m OBVIOUS
    <2>1. B - y \in T BY S \subseteq 0..B
    <2>2. B - m <= B - y BY <1>2, <1>3, <2>1
    <2> QED BY <2>2, <1>3, S \subseteq 0..B
  <1>5. \E x \in S : \A y \in S : x >= y
    BY <1>3, <1>4
  <1> QED BY <1>5 DEF Max

-----------------------------------------------------------------------------
(* Initiation and Safety from ExecIndInv.                                  *)

THEOREM ExecInitInv == Init => ExecIndInv
  <1> SUFFICES ASSUME Init PROVE ExecIndInv OBVIOUS
  <1> USE ExecAssumptions DEF Init, Design, Sizes
  <1>1. ExecTypeInv
    BY EmptySeq DEF ExecTypeInv, AllJobs
  <1>2. PoolInv
    BY DEF PoolInv
  <1>3. BatchOrderInv
    BY EmptySeq DEF BatchOrderInv
  <1>4. StampIdInv
    BY EmptySeq DEF StampIdInv
  <1>5. TableInv
    BY EmptySeq DEF TableInv, PosFree, PosHeld, PosReleasing
  <1>6. PendingInv /\ Isolated
    BY DEF PendingInv, Isolated
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF ExecIndInv

THEOREM ExecInvSafe == ExecIndInv => Safety
  <1> SUFFICES ASSUME ExecIndInv PROVE Safety OBVIOUS
  <1> USE ExecAssumptions DEF Design, Sizes
  <1>1. Mapped
    <2> SUFFICES ASSUME NEW r \in Ranks, NEW p \in Positions, tbl[r][p] # None
                 PROVE  owner[p] = tbl[r][p]
      BY DEF Mapped
    <2>1. owner[p] # None
      BY DEF ExecIndInv, TableInv, PosFree
    <2>2. CASE p \notin releasing
      BY <2>1, <2>2 DEF ExecIndInv, TableInv, PosHeld
    <2>3. CASE p \in releasing
      <3>1. PosReleasing(p) BY <2>3 DEF ExecIndInv, TableInv
      <3>2. PICK i \in 1..Len(jobs) :
              /\ jobs[i].k = "stamp" /\ jobs[i].p = p /\ jobs[i].u = owner[p]
              /\ at[r] < i => tbl[r][p] \in {None, owner[p]}
              /\ at[r] >= i => tbl[r][p] = None
        BY <3>1 DEF PosReleasing
      <3>3. at[r] \in 0..Len(jobs) BY DEF ExecIndInv, ExecTypeInv
      <3> QED BY <3>2, <3>3
    <2> QED BY <2>2, <2>3
  <1>2. Stamped
    <2> SUFFICES ASSUME NEW q \in pending, NEW r \in Ranks, NEW b \in running[r],
                        <<q.p, q.u>> \in b.reads
                 PROVE  b.n <= q.s
      BY DEF Stamped
    <2>1. q.p \in Positions /\ q.u \in Units /\ q.s \in Nat
      BY DEF ExecIndInv, ExecTypeInv
    <2>2. q.p \in releasing /\ q.u = owner[q.p]
      BY DEF ExecIndInv, PendingInv
    <2>3. PICK i \in 1..Len(jobs) :
            /\ jobs[i].k = "stamp" /\ jobs[i].p = q.p /\ jobs[i].u = q.u
            /\ (\A m \in (i + 1)..Len(jobs) : jobs[m].p # q.p)
            /\ at[r] >= i /\ stamps[jobs[i].id][r] <= q.s
      BY DEF ExecIndInv, PendingInv
    <2>4. PosReleasing(q.p)
      BY <2>1, <2>2 DEF ExecIndInv, TableInv
    <2>5. PICK j \in 1..Len(jobs) :
            /\ jobs[j].k = "stamp" /\ jobs[j].p = q.p /\ jobs[j].u = owner[q.p]
            /\ (\A m \in (j + 1)..Len(jobs) : jobs[m].p # q.p)
            /\ (at[r] >= j => \A bx \in running[r] : <<q.p, owner[q.p]>> \in bx.reads => bx.n <= stamps[jobs[j].id][r])
      BY <2>4 DEF PosReleasing
    <2>6. i = j
      <3>1. ~(i < j) BY <2>3, <2>5
      <3>2. ~(j < i) BY <2>3, <2>5
      <3> QED BY <3>1, <3>2
    <2>7. b.n <= stamps[jobs[i].id][r]
      BY <2>2, <2>3, <2>5, <2>6
    <2>8. stamps[jobs[i].id][r] \in {-1} \cup (0..nbatch) /\ b.n \in 1..launched[r] /\ nbatch \in Nat
      BY <2>3, <2>1, ElementOfSeq DEF ExecIndInv, ExecTypeInv, StampIdInv
    <2> QED BY <2>3, <2>7, <2>8, <2>1
  <1>3. Completed
    <2> SUFFICES ASSUME NEW r \in Ranks, NEW b \in running[r] PROVE b.n > word
      BY DEF Completed
    <2>1. b.n > done[r] /\ ended[r] <= done[r] /\ word <= ended[r]
      BY DEF ExecIndInv, BatchOrderInv
    <2>2. b.n \in Nat /\ done[r] \in Nat /\ ended[r] \in Nat /\ word \in Nat
      BY DEF ExecIndInv, ExecTypeInv
    <2> QED BY <2>1, <2>2
  <1>4. Isolated
    BY DEF ExecIndInv
  <1> QED BY <1>1, <1>2, <1>3, <1>4 DEF Safety

-----------------------------------------------------------------------------
(* Inductive step per action of `KvExecutor`.                              *)

LEMMA StepAllocate ==
  ASSUME ExecIndInv, NEW p \in Positions, NEW u \in Units, Allocate(p, u)
  PROVE  ExecIndInv'
  <1> USE ExecAssumptions DEF Design, Sizes, Allocate, Room, Hand
  <1> DEFINE j == [k |-> "map", p |-> p, u |-> u, id |-> 0]
  <1>0. /\ j \in AllJobs /\ jobs \in Seq(AllJobs) /\ Len(jobs) \in Nat
        /\ owner \in [Positions -> Units \cup {None}]
        /\ \A px \in Positions : owner'[px] = IF px = p THEN u ELSE owner[px]
    BY DEF ExecIndInv, ExecTypeInv, AllJobs, LenProperties
  <1>a. /\ jobs' \in Seq(AllJobs)
        /\ Len(jobs') = Len(jobs) + 1
        /\ \A m \in 1..Len(jobs) : jobs'[m] = jobs[m]
        /\ jobs'[Len(jobs) + 1] = j
    BY <1>0, AppendProperties
  <1>1. ExecTypeInv'
    BY <1>0, <1>a DEF ExecIndInv, ExecTypeInv
  <1>2. PoolInv'
    <2>1. p \notin releasing BY DEF ExecIndInv, PoolInv
    <2>2. \A px \in Positions : owner'[px] # None => owner'[px] \notin free'
      BY <1>0 DEF ExecIndInv, PoolInv
    <2>3. \A p1, p2 \in Positions : p1 # p2 /\ owner'[p1] # None => owner'[p1] # owner'[p2]
      BY <1>0 DEF ExecIndInv, PoolInv
    <2>4. \A px \in releasing' : owner'[px] # None
      BY <1>0, <2>1 DEF ExecIndInv, PoolInv, ExecTypeInv
    <2> QED BY <2>2, <2>3, <2>4 DEF PoolInv
  <1>3. BatchOrderInv'
    <2>1. \A m \in 1..Len(jobs') : jobs'[m].k = "batch" => m \in 1..Len(jobs) /\ jobs'[m] = jobs[m]
      BY <1>0, <1>a
    <2>2. \A i \in 1..Len(jobs') : jobs'[i].k = "batch" => jobs'[i].n \in 1..nbatch'
      BY <2>1 DEF ExecIndInv, BatchOrderInv
    <2>3. \A i, k \in 1..Len(jobs') :
            jobs'[i].k = "batch" /\ jobs'[k].k = "batch" /\ i < k => jobs'[i].n < jobs'[k].n
      BY <2>1 DEF ExecIndInv, BatchOrderInv
    <2>4. \A r \in Ranks :
            /\ \A i \in 1..at'[r] : jobs'[i].k = "batch" => jobs'[i].n <= launched'[r]
            /\ \A i \in (at'[r] + 1)..Len(jobs') : jobs'[i].k = "batch" => jobs'[i].n > launched'[r]
            /\ \A b \in running'[r] : b.n > done'[r] /\ b.n <= launched'[r]
            /\ \A b1, b2 \in running'[r] : b1.n = b2.n => b1 = b2
            /\ done'[r] <= launched'[r] /\ ended'[r] <= done'[r] /\ word' <= ended'[r]
      BY <2>1, <1>0, <1>a DEF ExecIndInv, BatchOrderInv, ExecTypeInv
    <2> QED BY <2>2, <2>3, <2>4 DEF BatchOrderInv
  <1>4. StampIdInv'
    <2>1. \A m \in 1..Len(jobs') : jobs'[m].k = "stamp" => m \in 1..Len(jobs) /\ jobs'[m] = jobs[m]
      BY <1>0, <1>a
    <2>2. \A i \in 1..Len(jobs) : jobs[i].k = "stamp" /\ jobs[i].id \notin sent =>
            jobs[i].p \in Positions /\ jobs[i].p # p /\ jobs[i].p \in releasing /\ jobs[i].u = owner'[jobs[i].p]
      BY <1>0, ElementOfSeq DEF ExecIndInv, StampIdInv, PoolInv, ExecTypeInv, AllJobs
    <2> QED BY <2>1, <2>2, <1>0, <1>a DEF ExecIndInv, StampIdInv, ExecTypeInv
  <1>5. TableInv'
    <2> SUFFICES ASSUME NEW px \in Positions
                 PROVE  /\ (owner'[px] = None => PosFree(px)')
                        /\ (owner'[px] # None /\ px \notin releasing' => PosHeld(px)')
                        /\ (px \in releasing' => PosReleasing(px)')
      BY DEF TableInv
    <2>1. CASE px = p
      <3>1. owner'[px] = u /\ u # None /\ px \notin releasing'
        BY <1>0, <2>1 DEF ExecIndInv, PoolInv
      <3>2. PosFree(p)
        BY DEF ExecIndInv, TableInv
      <3>3. PosHeld(px)'
        <4> SUFFICES ASSUME NEW r \in Ranks
                     PROVE  /\ tbl'[r][px] \in {None, owner'[px]}
                            /\ \A m \in (at'[r] + 1)..Len(jobs') :
                                  /\ (jobs'[m].k = "map" /\ jobs'[m].p = px => jobs'[m].u = owner'[px])
                                  /\ ~(jobs'[m].k = "stamp" /\ jobs'[m].p = px)
          BY DEF PosHeld
        <4>1. tbl'[r][px] = None BY <2>1, <3>2 DEF PosFree
        <4>2. \A m \in (at[r] + 1)..Len(jobs) : jobs[m].p # p BY <3>2 DEF PosFree
        <4>3. at[r] \in 0..Len(jobs) BY DEF ExecIndInv, ExecTypeInv
        <4> QED BY <1>0, <2>1, <3>1, <4>1, <4>2, <4>3, <1>a
      <3> QED BY <3>1, <3>3
    <2>2. CASE px # p
      <3>1. owner'[px] = owner[px] /\ (px \in releasing' <=> px \in releasing)
        BY <1>0, <2>2
      <3>2. j.p # px BY <2>2
      <3>3. owner'[px] = None => PosFree(px)'
        BY <1>0, <3>1, <3>2, <1>a DEF ExecIndInv, TableInv, PosFree, ExecTypeInv
      <3>4. owner'[px] # None /\ px \notin releasing' => PosHeld(px)'
        BY <1>0, <3>1, <3>2, <1>a DEF ExecIndInv, TableInv, PosHeld, ExecTypeInv
      <3>5. px \in releasing' => PosReleasing(px)'
        <4> SUFFICES ASSUME px \in releasing' PROVE PosReleasing(px)' OBVIOUS
        <4>1. PosReleasing(px) BY <3>1 DEF ExecIndInv, TableInv
        <4>2. PICK i \in 1..Len(jobs) :
                /\ jobs[i].k = "stamp" /\ jobs[i].p = px /\ jobs[i].u = owner[px]
                /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # px
                /\ \A r \in Ranks :
                      /\ at[r] < i =>
                            /\ tbl[r][px] \in {None, owner[px]}
                            /\ \A m \in (at[r] + 1)..(i - 1) :
                                  /\ (jobs[m].k = "map" /\ jobs[m].p = px => jobs[m].u = owner[px])
                                  /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = px)
                      /\ at[r] >= i =>
                            /\ tbl[r][px] = None
                            /\ \A b \in running[r] : <<px, owner[px]>> \in b.reads => b.n <= stamps[jobs[i].id][r]
          BY <4>1 DEF PosReleasing
        <4>3. i \in 1..Len(jobs') /\ jobs'[i] = jobs[i] BY <1>0, <1>a
        <4>4. \A m \in (i + 1)..Len(jobs') : jobs'[m].p # px
          BY <1>0, <4>2, <3>2, <1>a
        <4>5. \A r \in Ranks :
                /\ at'[r] < i =>
                      /\ tbl'[r][px] \in {None, owner'[px]}
                      /\ \A m \in (at'[r] + 1)..(i - 1) :
                            /\ (jobs'[m].k = "map" /\ jobs'[m].p = px => jobs'[m].u = owner'[px])
                            /\ ~(jobs'[m].k = "stamp" /\ jobs'[m].p = px)
                /\ at'[r] >= i =>
                      /\ tbl'[r][px] = None
                      /\ \A b \in running'[r] : <<px, owner'[px]>> \in b.reads => b.n <= stamps'[jobs'[i].id][r]
          BY <1>0, <4>2, <4>3, <3>1, <1>a DEF ExecIndInv, ExecTypeInv
        <4> QED BY <4>2, <4>3, <4>4, <4>5, <3>1 DEF PosReleasing
      <3> QED BY <3>3, <3>4, <3>5
    <2> QED BY <2>1, <2>2
  <1>6. PendingInv'
    <2>1. \A q \in pending : q.p \in Positions /\ q.p # p
      BY DEF ExecIndInv, PendingInv, PoolInv, ExecTypeInv
    <2>2. \A q \in pending' :
            /\ q.p \in releasing'
            /\ q.u = owner'[q.p]
            /\ \E i \in 1..Len(jobs') :
                  /\ jobs'[i].k = "stamp" /\ jobs'[i].p = q.p /\ jobs'[i].u = q.u
                  /\ jobs'[i].id \in sent'
                  /\ \A m \in (i + 1)..Len(jobs') : jobs'[m].p # q.p
                  /\ \A r \in Ranks : at'[r] >= i /\ stamps'[jobs'[i].id][r] <= q.s
      <3> SUFFICES ASSUME NEW q \in pending PROVE
            /\ q.p \in releasing'
            /\ q.u = owner'[q.p]
            /\ \E i \in 1..Len(jobs') :
                  /\ jobs'[i].k = "stamp" /\ jobs'[i].p = q.p /\ jobs'[i].u = q.u
                  /\ jobs'[i].id \in sent'
                  /\ \A m \in (i + 1)..Len(jobs') : jobs'[m].p # q.p
                  /\ \A r \in Ranks : at'[r] >= i /\ stamps'[jobs'[i].id][r] <= q.s
        OBVIOUS
      <3>1. q.p \in Positions /\ q.p # p /\ owner'[q.p] = owner[q.p] BY <1>0, <2>1
      <3>2. q.p \in releasing /\ q.u = owner[q.p] BY DEF ExecIndInv, PendingInv
      <3>3. PICK i \in 1..Len(jobs) :
              /\ jobs[i].k = "stamp" /\ jobs[i].p = q.p /\ jobs[i].u = q.u
              /\ jobs[i].id \in sent
              /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # q.p
              /\ \A r \in Ranks : at[r] >= i /\ stamps[jobs[i].id][r] <= q.s
        BY DEF ExecIndInv, PendingInv
      <3>4. i \in 1..Len(jobs') /\ jobs'[i] = jobs[i] BY <1>0, <1>a
      <3>5. \A m \in (i + 1)..Len(jobs') : jobs'[m].p # q.p BY <1>0, <3>1, <3>3, <1>a
      <3> QED BY <3>1, <3>2, <3>3, <3>4, <3>5
    <2> QED BY <2>2 DEF ExecIndInv, PendingInv
  <1>7. Isolated'
    <2> SUFFICES ASSUME NEW r \in Ranks, NEW b \in running[r], NEW e \in b.reads
                 PROVE  e[2] \notin free' /\ owner'[e[1]] = e[2]
      BY DEF Isolated
    <2>1. e[2] \notin free /\ owner[e[1]] = e[2] /\ e[1] \in Positions /\ e[2] \in Units
      BY DEF ExecIndInv, Isolated, ExecTypeInv
    <2>2. e[1] # p BY <2>1
    <2> QED BY <1>0, <2>1, <2>2
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF ExecIndInv

LEMMA StepRelease ==
  ASSUME ExecIndInv, NEW p \in Positions, Release(p)
  PROVE  ExecIndInv'
  <1> USE ExecAssumptions DEF Design, Sizes, Release, Room, Hand
  <1> DEFINE nid == Len(stamps) + 1
             j == [k |-> "stamp", p |-> p, u |-> owner[p], id |-> nid]
             ns == [r \in Ranks |-> -1]
  <1>0. /\ jobs \in Seq(AllJobs) /\ Len(jobs) \in Nat
        /\ stamps \in Seq([Ranks -> {-1} \cup (0..nbatch)]) /\ Len(stamps) \in Nat
        /\ owner[p] \in Units
        /\ j \in AllJobs
        /\ ns \in [Ranks -> {-1} \cup (0..nbatch)]
    BY DEF ExecIndInv, ExecTypeInv, AllJobs, LenProperties
  <1>a. /\ jobs' \in Seq(AllJobs)
        /\ Len(jobs') = Len(jobs) + 1
        /\ \A m \in 1..Len(jobs) : jobs'[m] = jobs[m]
        /\ jobs'[Len(jobs) + 1] = j
    BY <1>0, AppendProperties
  <1>b. /\ stamps' \in Seq([Ranks -> {-1} \cup (0..nbatch)])
        /\ Len(stamps') = Len(stamps) + 1
        /\ \A id \in 1..Len(stamps) : stamps'[id] = stamps[id]
        /\ stamps'[nid] = ns
    BY <1>0, AppendProperties
  <1>1. ExecTypeInv'
    \* By parts: the variables `Release` leaves, the job and stamp it appends, and the bounds
    \* that read their lengths.
    <2>1. /\ free' \subseteq Units /\ owner' \in [Positions -> Units \cup {None}]
          /\ pending' \subseteq [p : Positions, u : Units, s : Nat]
          /\ nbatch' \in 0..MaxBatch
          /\ tbl' \in [Ranks -> [Positions -> Units \cup {None}]]
          /\ launched' \in [Ranks -> 0..nbatch'] /\ done' \in [Ranks -> 0..nbatch']
          /\ ended' \in [Ranks -> 0..nbatch'] /\ word' \in 0..nbatch'
      BY DEF ExecIndInv, ExecTypeInv
    <2>2. /\ DOMAIN running' = Ranks
          /\ running' = [rx \in Ranks |-> running'[rx]]
          /\ \A r \in Ranks : \A b \in running'[r] :
                /\ b = [n |-> b.n, reads |-> b.reads]
                /\ b.n \in 1..launched'[r]
                /\ b.reads \subseteq Positions \X Units
      BY DEF ExecIndInv, ExecTypeInv
    <2>3. jobs' \in Seq(AllJobs) /\ Len(jobs') <= MaxJobs
      BY <1>0, <1>a
    <2>4. at' \in [Ranks -> 0..Len(jobs')]
      <3>1. at \in [Ranks -> 0..Len(jobs)] BY DEF ExecIndInv, ExecTypeInv
      <3> QED BY <3>1, <1>0, <1>a
    <2>5. /\ stamps' \in Seq([Ranks -> {-1} \cup (0..nbatch')])
          /\ releasing' \subseteq Positions
      BY <1>b DEF ExecIndInv, ExecTypeInv
    <2>6. sent' \subseteq 1..Len(stamps')
      <3>1. sent \subseteq 1..Len(stamps) BY DEF ExecIndInv, ExecTypeInv
      <3> QED BY <3>1, <1>0, <1>b
    <2> QED BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6 DEF ExecTypeInv
  <1>2. PoolInv'
    BY DEF ExecIndInv, PoolInv
  <1>3. BatchOrderInv'
    <2>1. \A m \in 1..Len(jobs') : jobs'[m].k = "batch" => m \in 1..Len(jobs) /\ jobs'[m] = jobs[m]
      BY <1>0, <1>a
    <2>2. \A i \in 1..Len(jobs') : jobs'[i].k = "batch" => jobs'[i].n \in 1..nbatch'
      BY <2>1 DEF ExecIndInv, BatchOrderInv
    <2>3. \A i, k \in 1..Len(jobs') :
            jobs'[i].k = "batch" /\ jobs'[k].k = "batch" /\ i < k => jobs'[i].n < jobs'[k].n
      BY <2>1 DEF ExecIndInv, BatchOrderInv
    <2>4. \A r \in Ranks :
            /\ \A i \in 1..at'[r] : jobs'[i].k = "batch" => jobs'[i].n <= launched'[r]
            /\ \A i \in (at'[r] + 1)..Len(jobs') : jobs'[i].k = "batch" => jobs'[i].n > launched'[r]
            /\ \A b \in running'[r] : b.n > done'[r] /\ b.n <= launched'[r]
            /\ \A b1, b2 \in running'[r] : b1.n = b2.n => b1 = b2
            /\ done'[r] <= launched'[r] /\ ended'[r] <= done'[r] /\ word' <= ended'[r]
      BY <2>1, <1>0, <1>a DEF ExecIndInv, BatchOrderInv, ExecTypeInv
    <2> QED BY <2>2, <2>3, <2>4 DEF BatchOrderInv
  <1>4. StampIdInv'
    <2>1. \A i \in 1..Len(jobs') : jobs'[i].k = "stamp" => jobs'[i].id \in 1..Len(stamps')
      BY <1>a, <1>b, <1>0 DEF ExecIndInv, StampIdInv
    <2>2. \A i, k \in 1..Len(jobs') :
            jobs'[i].k = "stamp" /\ jobs'[k].k = "stamp" /\ jobs'[i].id = jobs'[k].id => i = k
      BY <1>a, <1>b, <1>0 DEF ExecIndInv, StampIdInv
    <2>3. \A id \in 1..Len(stamps') : \E i \in 1..Len(jobs') : jobs'[i].k = "stamp" /\ jobs'[i].id = id
      <3> SUFFICES ASSUME NEW id \in 1..Len(stamps') PROVE \E i \in 1..Len(jobs') : jobs'[i].k = "stamp" /\ jobs'[i].id = id OBVIOUS
      <3>1. CASE id = nid
        <4>1. Len(jobs) + 1 \in 1..Len(jobs') /\ jobs'[Len(jobs) + 1].k = "stamp" /\ jobs'[Len(jobs) + 1].id = nid
          BY <1>a, <1>0
        <4> QED BY <3>1, <4>1
      <3>2. CASE id \in 1..Len(stamps)
        <4>1. PICK i \in 1..Len(jobs) : jobs[i].k = "stamp" /\ jobs[i].id = id
          BY <3>2 DEF ExecIndInv, StampIdInv
        <4> QED BY <4>1, <1>a, <1>0
      <3> QED BY <3>1, <3>2, <1>b, <1>0
    <2>4. \A i \in 1..Len(jobs') : jobs'[i].k = "stamp" =>
            \A r \in Ranks : stamps'[jobs'[i].id][r] >= 0 <=> i <= at'[r]
      <3> SUFFICES ASSUME NEW i \in 1..Len(jobs'), jobs'[i].k = "stamp", NEW r \in Ranks
                   PROVE  stamps'[jobs'[i].id][r] >= 0 <=> i <= at[r] OBVIOUS
      <3>1. at[r] \in 0..Len(jobs) BY DEF ExecIndInv, ExecTypeInv
      <3>2. CASE i = Len(jobs) + 1
        BY <3>2, <3>1, <1>a, <1>b, <1>0
      <3>3. CASE i \in 1..Len(jobs)
        <4>1. jobs[i].id \in 1..Len(stamps) BY <3>3, <1>a DEF ExecIndInv, StampIdInv
        <4> QED BY <3>3, <4>1, <1>a, <1>b DEF ExecIndInv, StampIdInv
      <3> QED BY <3>2, <3>3, <1>a, <1>0
    <2>5. \A i \in 1..Len(jobs') : jobs'[i].k = "stamp" /\ jobs'[i].id \notin sent' =>
            /\ jobs'[i].p \in releasing'
            /\ jobs'[i].u = owner'[jobs'[i].p]
            /\ \A m \in (i + 1)..Len(jobs') : jobs'[m].p # jobs'[i].p
      <3> SUFFICES ASSUME NEW i \in 1..Len(jobs'), jobs'[i].k = "stamp", jobs'[i].id \notin sent
                   PROVE  /\ jobs'[i].p \in releasing'
                          /\ jobs'[i].u = owner[jobs'[i].p]
                          /\ \A m \in (i + 1)..Len(jobs') : jobs'[m].p # jobs'[i].p OBVIOUS
      <3>1. CASE i = Len(jobs) + 1
        BY <3>1, <1>a, <1>0
      <3>2. CASE i \in 1..Len(jobs)
        <4>1. jobs[i].p \in releasing /\ jobs[i].u = owner[jobs[i].p]
              /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # jobs[i].p
          BY <3>2, <1>a DEF ExecIndInv, StampIdInv
        <4>2. jobs[i].p # p BY <4>1
        <4> QED BY <3>2, <4>1, <4>2, <1>a, <1>0
      <3> QED BY <3>1, <3>2, <1>a, <1>0
    <2> QED BY <2>1, <2>2, <2>3, <2>4, <2>5 DEF StampIdInv
  <1>5. TableInv'
    <2> SUFFICES ASSUME NEW px \in Positions
                 PROVE  /\ (owner'[px] = None => PosFree(px)')
                        /\ (owner'[px] # None /\ px \notin releasing' => PosHeld(px)')
                        /\ (px \in releasing' => PosReleasing(px)')
      BY DEF TableInv
    <2>1. CASE px = p
      <3>1. owner'[px] # None /\ px \in releasing' BY <2>1
      <3>2. PosHeld(p) BY DEF ExecIndInv, TableInv
      <3>3. PosReleasing(px)'
        <4> DEFINE i == Len(jobs) + 1
        <4>1. i \in 1..Len(jobs') /\ jobs'[i].k = "stamp" /\ jobs'[i].p = px /\ jobs'[i].u = owner'[px]
          BY <2>1, <1>a, <1>0
        <4>2. \A m \in (i + 1)..Len(jobs') : jobs'[m].p # px
          BY <1>a, <1>0
        <4>3. \A r \in Ranks : at'[r] < i
          BY <1>0 DEF ExecIndInv, ExecTypeInv
        <4>4. \A r \in Ranks :
                /\ at'[r] < i =>
                      /\ tbl'[r][px] \in {None, owner'[px]}
                      /\ \A m \in (at'[r] + 1)..(i - 1) :
                            /\ (jobs'[m].k = "map" /\ jobs'[m].p = px => jobs'[m].u = owner'[px])
                            /\ ~(jobs'[m].k = "stamp" /\ jobs'[m].p = px)
                /\ at'[r] >= i =>
                      /\ tbl'[r][px] = None
                      /\ \A b \in running'[r] : <<px, owner'[px]>> \in b.reads => b.n <= stamps'[jobs'[i].id][r]
          BY <2>1, <3>2, <4>3, <1>a, <1>0 DEF PosHeld, ExecIndInv, ExecTypeInv
        <4> QED BY <4>1, <4>2, <4>4 DEF PosReleasing
      <3> QED BY <3>1, <3>3
    <2>2. CASE px # p
      <3>1. j.p # px /\ (px \in releasing' <=> px \in releasing) BY <2>2
      <3>2. owner'[px] = None => PosFree(px)'
        BY <1>0, <3>1, <1>a DEF ExecIndInv, TableInv, PosFree, ExecTypeInv
      <3>3. owner'[px] # None /\ px \notin releasing' => PosHeld(px)'
        BY <1>0, <3>1, <1>a DEF ExecIndInv, TableInv, PosHeld, ExecTypeInv
      <3>4. px \in releasing' => PosReleasing(px)'
        <4> SUFFICES ASSUME px \in releasing' PROVE PosReleasing(px)' OBVIOUS
        <4>1. PosReleasing(px) BY <3>1 DEF ExecIndInv, TableInv
        <4>2. PICK i \in 1..Len(jobs) :
                /\ jobs[i].k = "stamp" /\ jobs[i].p = px /\ jobs[i].u = owner[px]
                /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # px
                /\ \A r \in Ranks :
                      /\ at[r] < i =>
                            /\ tbl[r][px] \in {None, owner[px]}
                            /\ \A m \in (at[r] + 1)..(i - 1) :
                                  /\ (jobs[m].k = "map" /\ jobs[m].p = px => jobs[m].u = owner[px])
                                  /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = px)
                      /\ at[r] >= i =>
                            /\ tbl[r][px] = None
                            /\ \A b \in running[r] : <<px, owner[px]>> \in b.reads => b.n <= stamps[jobs[i].id][r]
          BY <4>1 DEF PosReleasing
        <4>3. jobs[i].id \in 1..Len(stamps) BY <4>2 DEF ExecIndInv, StampIdInv
        <4>4. i \in 1..Len(jobs') /\ jobs'[i] = jobs[i] /\ stamps'[jobs[i].id] = stamps[jobs[i].id]
          BY <1>0, <4>3, <1>a, <1>b
        <4>5. \A m \in (i + 1)..Len(jobs') : jobs'[m].p # px
          BY <1>0, <4>2, <3>1, <1>a
        <4>6. \A r \in Ranks :
                /\ at'[r] < i =>
                      /\ tbl'[r][px] \in {None, owner'[px]}
                      /\ \A m \in (at'[r] + 1)..(i - 1) :
                            /\ (jobs'[m].k = "map" /\ jobs'[m].p = px => jobs'[m].u = owner'[px])
                            /\ ~(jobs'[m].k = "stamp" /\ jobs'[m].p = px)
                /\ at'[r] >= i =>
                      /\ tbl'[r][px] = None
                      /\ \A b \in running'[r] : <<px, owner'[px]>> \in b.reads => b.n <= stamps'[jobs'[i].id][r]
          BY <1>0, <4>2, <4>4, <1>a DEF ExecIndInv, ExecTypeInv
        <4> QED BY <4>2, <4>4, <4>5, <4>6 DEF PosReleasing
      <3> QED BY <3>2, <3>3, <3>4
    <2> QED BY <2>1, <2>2
  <1>6. PendingInv'
    <2>1. \A q \in pending' :
            /\ q.p \in releasing' /\ q.u = owner'[q.p]
            /\ \E i \in 1..Len(jobs') :
                  /\ jobs'[i].k = "stamp" /\ jobs'[i].p = q.p /\ jobs'[i].u = q.u
                  /\ jobs'[i].id \in sent'
                  /\ \A m \in (i + 1)..Len(jobs') : jobs'[m].p # q.p
                  /\ \A r \in Ranks : at'[r] >= i /\ stamps'[jobs'[i].id][r] <= q.s
      <3> SUFFICES ASSUME NEW q \in pending PROVE
            /\ q.p \in releasing' /\ q.u = owner[q.p]
            /\ \E i \in 1..Len(jobs') :
                  /\ jobs'[i].k = "stamp" /\ jobs'[i].p = q.p /\ jobs'[i].u = q.u
                  /\ jobs'[i].id \in sent
                  /\ \A m \in (i + 1)..Len(jobs') : jobs'[m].p # q.p
                  /\ \A r \in Ranks : at[r] >= i /\ stamps'[jobs'[i].id][r] <= q.s OBVIOUS
      <3>1. q.p \in releasing /\ q.u = owner[q.p] /\ q.p # p BY DEF ExecIndInv, PendingInv
      <3>2. PICK i \in 1..Len(jobs) :
              /\ jobs[i].k = "stamp" /\ jobs[i].p = q.p /\ jobs[i].u = q.u
              /\ jobs[i].id \in sent
              /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # q.p
              /\ \A r \in Ranks : at[r] >= i /\ stamps[jobs[i].id][r] <= q.s
        BY DEF ExecIndInv, PendingInv
      <3>3. jobs[i].id \in 1..Len(stamps) BY <3>2 DEF ExecIndInv, StampIdInv
      <3>4. i \in 1..Len(jobs') /\ jobs'[i] = jobs[i] /\ stamps'[jobs[i].id] = stamps[jobs[i].id]
        BY <1>0, <3>3, <1>a, <1>b
      <3>5. \A m \in (i + 1)..Len(jobs') : jobs'[m].p # q.p BY <1>0, <3>1, <3>2, <1>a
      <3> QED BY <3>1, <3>2, <3>4, <3>5
    <2> QED BY <2>1 DEF ExecIndInv, PendingInv
  <1>7. Isolated'
    BY DEF ExecIndInv, Isolated
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF ExecIndInv

LEMMA StepBatch ==
  ASSUME ExecIndInv, Batch
  PROVE  ExecIndInv'
  <1> USE ExecAssumptions DEF Design, Sizes, Batch, Room, Hand
  <1> DEFINE j == [k |-> "batch", n |-> nbatch + 1, p |-> None, u |-> None, id |-> 0]
  <1>0. /\ jobs \in Seq(AllJobs) /\ Len(jobs) \in Nat /\ nbatch \in 0..MaxBatch
        /\ j \in AllJobs
    BY DEF ExecIndInv, ExecTypeInv, AllJobs, LenProperties
  <1>a. /\ jobs' \in Seq(AllJobs)
        /\ Len(jobs') = Len(jobs) + 1
        /\ \A m \in 1..Len(jobs) : jobs'[m] = jobs[m]
        /\ jobs'[Len(jobs) + 1] = j
    BY <1>0, AppendProperties
  <1>1. ExecTypeInv'
    <2>1. nbatch' \in 0..MaxBatch /\ 0..nbatch \subseteq 0..nbatch'
      BY <1>0
    <2>2. stamps \in Seq([Ranks -> {-1} \cup (0..nbatch')])
      <3>1. [Ranks -> {-1} \cup (0..nbatch)] \subseteq [Ranks -> {-1} \cup (0..nbatch')]
        BY <2>1
      <3> QED BY <3>1, SeqMonotonic DEF ExecIndInv, ExecTypeInv
    <2> QED BY <1>a, <2>1, <2>2 DEF ExecIndInv, ExecTypeInv
  <1>2. PoolInv'
    BY DEF ExecIndInv, PoolInv
  <1>3. BatchOrderInv'
    <2>1. \A i \in 1..Len(jobs') : jobs'[i].k = "batch" => jobs'[i].n \in 1..nbatch'
      BY <1>a, <1>0 DEF ExecIndInv, BatchOrderInv
    <2>2. \A i, k \in 1..Len(jobs') :
            jobs'[i].k = "batch" /\ jobs'[k].k = "batch" /\ i < k => jobs'[i].n < jobs'[k].n
      BY <1>a, <1>0 DEF ExecIndInv, BatchOrderInv
    <2>3. \A r \in Ranks :
            /\ \A i \in 1..at'[r] : jobs'[i].k = "batch" => jobs'[i].n <= launched'[r]
            /\ \A i \in (at'[r] + 1)..Len(jobs') : jobs'[i].k = "batch" => jobs'[i].n > launched'[r]
            /\ \A b \in running'[r] : b.n > done'[r] /\ b.n <= launched'[r]
            /\ \A b1, b2 \in running'[r] : b1.n = b2.n => b1 = b2
            /\ done'[r] <= launched'[r] /\ ended'[r] <= done'[r] /\ word' <= ended'[r]
      <3> SUFFICES ASSUME NEW r \in Ranks PROVE
            /\ \A i \in 1..at[r] : jobs'[i].k = "batch" => jobs'[i].n <= launched[r]
            /\ \A i \in (at[r] + 1)..Len(jobs') : jobs'[i].k = "batch" => jobs'[i].n > launched[r]
            /\ \A b \in running[r] : b.n > done[r] /\ b.n <= launched[r]
            /\ \A b1, b2 \in running[r] : b1.n = b2.n => b1 = b2
            /\ done[r] <= launched[r] /\ ended[r] <= done[r] /\ word <= ended[r]
        OBVIOUS
      <3>1. at[r] \in 0..Len(jobs) /\ launched[r] \in 0..nbatch BY DEF ExecIndInv, ExecTypeInv
      <3>2. \A i \in 1..at[r] : jobs'[i].k = "batch" => jobs'[i].n <= launched[r]
        BY <3>1, <1>0, <1>a DEF ExecIndInv, BatchOrderInv
      <3>3. \A i \in (at[r] + 1)..Len(jobs') : jobs'[i].k = "batch" => jobs'[i].n > launched[r]
        BY <3>1, <1>0, <1>a DEF ExecIndInv, BatchOrderInv
      <3> QED BY <3>2, <3>3 DEF ExecIndInv, BatchOrderInv
    <2> QED BY <2>1, <2>2, <2>3 DEF BatchOrderInv
  <1>4. StampIdInv'
    <2>1. \A m \in 1..Len(jobs') : jobs'[m].k = "stamp" => m \in 1..Len(jobs) /\ jobs'[m] = jobs[m]
      BY <1>0, <1>a
    <2>2. \A p \in Positions : j.p # p
      OBVIOUS
    <2> QED BY <2>1, <2>2, <1>0, <1>a DEF ExecIndInv, StampIdInv, ExecTypeInv
  <1>5. TableInv'
    <2> SUFFICES ASSUME NEW px \in Positions
                 PROVE  /\ (owner'[px] = None => PosFree(px)')
                        /\ (owner'[px] # None /\ px \notin releasing' => PosHeld(px)')
                        /\ (px \in releasing' => PosReleasing(px)')
      BY DEF TableInv
    <2>0. j.p # px OBVIOUS
    <2>1. owner'[px] = None => PosFree(px)'
      BY <1>0, <2>0, <1>a DEF ExecIndInv, TableInv, PosFree, ExecTypeInv
    <2>2. owner'[px] # None /\ px \notin releasing' => PosHeld(px)'
      \* By rank and by job: the batch job appended names no position.
      <3> SUFFICES ASSUME owner[px] # None, px \notin releasing, NEW r \in Ranks
                   PROVE  /\ tbl[r][px] \in {None, owner[px]}
                          /\ \A m \in (at[r] + 1)..Len(jobs') :
                                /\ (jobs'[m].k = "map" /\ jobs'[m].p = px => jobs'[m].u = owner[px])
                                /\ ~(jobs'[m].k = "stamp" /\ jobs'[m].p = px)
        BY DEF PosHeld
      <3>1. PosHeld(px) BY DEF ExecIndInv, TableInv
      <3>2. at[r] \in 0..Len(jobs) BY DEF ExecIndInv, ExecTypeInv
      <3>3. ASSUME NEW m \in (at[r] + 1)..Len(jobs')
            PROVE  /\ (jobs'[m].k = "map" /\ jobs'[m].p = px => jobs'[m].u = owner[px])
                   /\ ~(jobs'[m].k = "stamp" /\ jobs'[m].p = px)
        <4>1. CASE m \in 1..Len(jobs)
          <5>1. jobs'[m] = jobs[m] /\ m \in (at[r] + 1)..Len(jobs) BY <4>1, <1>0, <1>a, <3>2
          <5> QED BY <3>1, <5>1 DEF PosHeld
        <4>2. CASE m = Len(jobs) + 1
          BY <4>2, <1>a, <2>0
        <4> QED BY <1>0, <1>a, <3>2, <4>1, <4>2
      <3> QED BY <3>1, <3>3 DEF PosHeld
    <2>3. px \in releasing' => PosReleasing(px)'
      <3> SUFFICES ASSUME px \in releasing PROVE PosReleasing(px)' OBVIOUS
      <3>1. PICK i \in 1..Len(jobs) :
              /\ jobs[i].k = "stamp" /\ jobs[i].p = px /\ jobs[i].u = owner[px]
              /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # px
              /\ \A r \in Ranks :
                    /\ at[r] < i =>
                          /\ tbl[r][px] \in {None, owner[px]}
                          /\ \A m \in (at[r] + 1)..(i - 1) :
                                /\ (jobs[m].k = "map" /\ jobs[m].p = px => jobs[m].u = owner[px])
                                /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = px)
                    /\ at[r] >= i =>
                          /\ tbl[r][px] = None
                          /\ \A b \in running[r] : <<px, owner[px]>> \in b.reads => b.n <= stamps[jobs[i].id][r]
        BY DEF ExecIndInv, TableInv, PosReleasing
      <3>2. i \in 1..Len(jobs') /\ jobs'[i] = jobs[i] BY <1>0, <1>a
      <3>3. \A m \in (i + 1)..Len(jobs') : jobs'[m].p # px BY <1>0, <3>1, <2>0, <1>a
      <3>4. \A r \in Ranks :
              /\ at'[r] < i =>
                    /\ tbl'[r][px] \in {None, owner'[px]}
                    /\ \A m \in (at'[r] + 1)..(i - 1) :
                          /\ (jobs'[m].k = "map" /\ jobs'[m].p = px => jobs'[m].u = owner'[px])
                          /\ ~(jobs'[m].k = "stamp" /\ jobs'[m].p = px)
              /\ at'[r] >= i =>
                    /\ tbl'[r][px] = None
                    /\ \A b \in running'[r] : <<px, owner'[px]>> \in b.reads => b.n <= stamps'[jobs'[i].id][r]
        BY <1>0, <3>1, <3>2, <1>a DEF ExecIndInv, ExecTypeInv
      <3> QED BY <3>1, <3>2, <3>3, <3>4 DEF PosReleasing
    <2> QED BY <2>1, <2>2, <2>3
  <1>6. PendingInv'
    <2> SUFFICES ASSUME NEW q \in pending PROVE
          /\ q.p \in releasing /\ q.u = owner[q.p]
          /\ \E i \in 1..Len(jobs') :
                /\ jobs'[i].k = "stamp" /\ jobs'[i].p = q.p /\ jobs'[i].u = q.u
                /\ jobs'[i].id \in sent
                /\ \A m \in (i + 1)..Len(jobs') : jobs'[m].p # q.p
                /\ \A r \in Ranks : at[r] >= i /\ stamps[jobs'[i].id][r] <= q.s
      BY DEF ExecIndInv, PendingInv
    <2>1. q.p \in releasing /\ q.u = owner[q.p] /\ q.p \in Positions
      BY DEF ExecIndInv, PendingInv, ExecTypeInv
    <2>2. PICK i \in 1..Len(jobs) :
            /\ jobs[i].k = "stamp" /\ jobs[i].p = q.p /\ jobs[i].u = q.u
            /\ jobs[i].id \in sent
            /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # q.p
            /\ \A r \in Ranks : at[r] >= i /\ stamps[jobs[i].id][r] <= q.s
      BY DEF ExecIndInv, PendingInv
    <2>3. i \in 1..Len(jobs') /\ jobs'[i] = jobs[i] BY <1>0, <1>a
    <2>4. \A m \in (i + 1)..Len(jobs') : jobs'[m].p # q.p BY <1>0, <2>1, <2>2, <1>a
    <2> QED BY <2>1, <2>2, <2>3, <2>4
  <1>7. Isolated'
    BY DEF ExecIndInv, Isolated
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF ExecIndInv

LEMMA StepSubmit ==
  ASSUME ExecIndInv, NEW i \in 1..Len(jobs), Submit(i)
  PROVE  ExecIndInv'
  <1> USE ExecAssumptions DEF Design, Sizes, Submit
  <1> DEFINE id == jobs[i].id
             S == {stamps[id][r] : r \in Ranks}
             qn == [p |-> jobs[i].p, u |-> jobs[i].u, s |-> Max(S)]
  <1>0. /\ jobs[i] \in AllJobs /\ jobs[i].p \in Positions /\ jobs[i].u \in Units
        /\ id \in 1..Len(stamps) /\ nbatch \in Nat
        /\ stamps[id] \in [Ranks -> {-1} \cup (0..nbatch)]
    BY ElementOfSeq DEF ExecIndInv, ExecTypeInv, AllJobs, StampIdInv
  <1>a. S \subseteq 0..nbatch /\ S # {}
    BY <1>0
  <1>b. Max(S) \in S /\ \A y \in S : y <= Max(S)
    BY <1>a, <1>0, MaxNatProp
  <1>c. Max(S) \in 0..nbatch /\ \A r \in Ranks : stamps[id][r] <= Max(S)
    BY <1>a, <1>b
  <1>d. jobs[i].p \in releasing /\ jobs[i].u = owner[jobs[i].p]
        /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # jobs[i].p
    BY DEF ExecIndInv, StampIdInv
  <1>e. \A r \in Ranks : at[r] >= i
    BY DEF ExecIndInv, StampIdInv
  <1>1. ExecTypeInv'
    BY <1>0, <1>c DEF ExecIndInv, ExecTypeInv
  <1>2. PoolInv' /\ BatchOrderInv' /\ TableInv' /\ Isolated'
    BY DEF ExecIndInv, PoolInv, BatchOrderInv, TableInv, PosFree, PosHeld, PosReleasing, Isolated
  <1>3. StampIdInv'
    BY DEF ExecIndInv, StampIdInv
  <1>4. PendingInv'
    <2>1. \A q \in pending : q.p # jobs[i].p
      <3> SUFFICES ASSUME NEW q \in pending, q.p = jobs[i].p PROVE FALSE OBVIOUS
      <3>1. PICK k \in 1..Len(jobs) :
              /\ jobs[k].k = "stamp" /\ jobs[k].p = q.p
              /\ jobs[k].id \in sent
              /\ \A m \in (k + 1)..Len(jobs) : jobs[m].p # q.p
        BY DEF ExecIndInv, PendingInv
      <3>2. k = i
        <4>1. ~(k < i) BY <3>1
        <4>2. ~(i < k) BY <1>d, <3>1
        <4> QED BY <4>1, <4>2
      <3> QED BY <3>1, <3>2
    <2>2. qn.p \in releasing /\ qn.u = owner[qn.p]
          /\ \E k \in 1..Len(jobs) :
                /\ jobs[k].k = "stamp" /\ jobs[k].p = qn.p /\ jobs[k].u = qn.u
                /\ jobs[k].id \in sent'
                /\ \A m \in (k + 1)..Len(jobs) : jobs[m].p # qn.p
                /\ \A r \in Ranks : at[r] >= k /\ stamps[jobs[k].id][r] <= qn.s
      BY <1>c, <1>d, <1>e
    <2> QED BY <2>1, <2>2 DEF ExecIndInv, PendingInv
  <1> QED BY <1>1, <1>2, <1>3, <1>4 DEF ExecIndInv

LEMMA StepTake ==
  ASSUME ExecIndInv, NEW q \in pending, Take(q)
  PROVE  ExecIndInv'
  <1> USE ExecAssumptions DEF Design, Sizes, Take
  <1>0. /\ q.p \in Positions /\ q.u \in Units /\ q.s \in Nat /\ q.p \in releasing /\ q.u = owner[q.p]
        /\ owner \in [Positions -> Units \cup {None}]
        /\ \A px \in Positions : owner'[px] = IF px = q.p THEN None ELSE owner[px]
    BY DEF ExecIndInv, ExecTypeInv, PendingInv
  <1>a. PICK i \in 1..Len(jobs) :
          /\ jobs[i].k = "stamp" /\ jobs[i].p = q.p /\ jobs[i].u = q.u
          /\ jobs[i].id \in sent
          /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # q.p
          /\ \A r \in Ranks : at[r] >= i /\ stamps[jobs[i].id][r] <= q.s
    BY DEF ExecIndInv, PendingInv
  <1>b. PosReleasing(q.p)
    BY <1>0 DEF ExecIndInv, TableInv
  <1>c. PICK j \in 1..Len(jobs) :
          /\ jobs[j].k = "stamp" /\ jobs[j].p = q.p /\ jobs[j].u = owner[q.p]
          /\ \A m \in (j + 1)..Len(jobs) : jobs[m].p # q.p
          /\ \A r \in Ranks : at[r] >= j =>
                /\ tbl[r][q.p] = None
                /\ \A b \in running[r] : <<q.p, owner[q.p]>> \in b.reads => b.n <= stamps[jobs[j].id][r]
    BY <1>b DEF PosReleasing
  <1>d. i = j
    <2>1. ~(i < j) BY <1>a, <1>c
    <2>2. ~(j < i) BY <1>a, <1>c
    <2> QED BY <2>1, <2>2
  <1>1. ExecTypeInv'
    BY <1>0 DEF ExecIndInv, ExecTypeInv
  <1>2. PoolInv'
    <2>1. \A px \in Positions : owner'[px] # None => owner'[px] \notin free'
      BY <1>0 DEF ExecIndInv, PoolInv
    <2>2. \A p1, p2 \in Positions : p1 # p2 /\ owner'[p1] # None => owner'[p1] # owner'[p2]
      BY <1>0 DEF ExecIndInv, PoolInv
    <2>3. \A px \in releasing' : owner'[px] # None
      BY <1>0 DEF ExecIndInv, PoolInv, ExecTypeInv
    <2> QED BY <2>1, <2>2, <2>3 DEF PoolInv
  <1>3. BatchOrderInv'
    BY DEF ExecIndInv, BatchOrderInv
  <1>4. StampIdInv'
    <2>1. \A m \in 1..Len(jobs) : jobs[m].k = "stamp" /\ jobs[m].id \notin sent =>
            jobs[m].p \in Positions /\ jobs[m].p # q.p /\ owner'[jobs[m].p] = owner[jobs[m].p]
      <3> SUFFICES ASSUME NEW m \in 1..Len(jobs), jobs[m].k = "stamp", jobs[m].id \notin sent
                   PROVE  jobs[m].p \in Positions /\ jobs[m].p # q.p /\ owner'[jobs[m].p] = owner[jobs[m].p] OBVIOUS
      <3>1. jobs[m].p \in Positions BY ElementOfSeq DEF ExecIndInv, ExecTypeInv, AllJobs
      <3>2. jobs[m].p # q.p
        <4> SUFFICES ASSUME jobs[m].p = q.p PROVE FALSE OBVIOUS
        <4>1. \A k \in (m + 1)..Len(jobs) : jobs[k].p # q.p BY DEF ExecIndInv, StampIdInv
        <4>2. m = i
          <5>1. ~(m < i) BY <4>1, <1>a
          <5>2. ~(i < m) BY <1>a
          <5> QED BY <5>1, <5>2
        <4> QED BY <4>2, <1>a
      <3> QED BY <1>0, <3>1, <3>2
    <2> QED BY <2>1 DEF ExecIndInv, StampIdInv
  <1>5. TableInv'
    <2> SUFFICES ASSUME NEW px \in Positions
                 PROVE  /\ (owner'[px] = None => PosFree(px)')
                        /\ (owner'[px] # None /\ px \notin releasing' => PosHeld(px)')
                        /\ (px \in releasing' => PosReleasing(px)')
      BY DEF TableInv
    <2>1. CASE px = q.p
      <3>1. owner'[px] = None /\ px \notin releasing' BY <1>0, <2>1
      <3>2. PosFree(px)'
        BY <2>1, <1>a, <1>c, <1>d DEF PosFree, ExecIndInv, ExecTypeInv
      <3> QED BY <3>1, <3>2
    <2>2. CASE px # q.p
      <3>1. owner'[px] = owner[px] /\ (px \in releasing' <=> px \in releasing) BY <1>0, <2>2
      <3> QED BY <3>1 DEF ExecIndInv, TableInv, PosFree, PosHeld, PosReleasing
    <2> QED BY <2>1, <2>2
  <1>6. PendingInv'
    <2>1. \A q2 \in pending' : q2.p \in Positions /\ q2.p # q.p /\ owner'[q2.p] = owner[q2.p]
      BY <1>0 DEF ExecIndInv, PendingInv, ExecTypeInv
    <2> QED BY <2>1 DEF ExecIndInv, PendingInv
  <1>7. Isolated'
    <2> SUFFICES ASSUME NEW r \in Ranks, NEW b \in running[r], NEW e \in b.reads
                 PROVE  e[2] \notin free' /\ owner'[e[1]] = e[2]
      BY DEF Isolated
    <2>1. e[2] \notin free /\ owner[e[1]] = e[2] /\ e[1] \in Positions /\ e[2] \in Units
      BY DEF ExecIndInv, Isolated, ExecTypeInv
    <2>2. b.n > word
      <3>1. b.n > done[r] /\ ended[r] <= done[r] /\ word <= ended[r]
        BY DEF ExecIndInv, BatchOrderInv
      <3>2. b.n \in Nat /\ done[r] \in Nat /\ ended[r] \in Nat /\ word \in Nat
        BY DEF ExecIndInv, ExecTypeInv
      <3> QED BY <3>1, <3>2
    <2>3. <<q.p, q.u>> \notin b.reads
      <3> SUFFICES ASSUME <<q.p, q.u>> \in b.reads PROVE FALSE OBVIOUS
      <3>1. b.n <= stamps[jobs[i].id][r]
        BY <1>0, <1>a, <1>c, <1>d
      <3>2. stamps[jobs[i].id][r] <= q.s /\ word >= q.s
        BY <1>a
      <3>3. stamps[jobs[i].id][r] \in {-1} \cup (0..nbatch) /\ nbatch \in Nat /\ word \in Nat /\ b.n \in Nat
        BY <1>a, ElementOfSeq DEF ExecIndInv, ExecTypeInv, StampIdInv
      <3> QED BY <2>2, <3>1, <3>2, <3>3, <1>0
    <2>4. e[1] # q.p
      <3> SUFFICES ASSUME e[1] = q.p PROVE FALSE OBVIOUS
      <3>1. e[2] = q.u BY <2>1, <1>0
      <3>2. e = <<q.p, q.u>> BY <2>1, <3>1 DEF ExecIndInv, ExecTypeInv
      <3> QED BY <3>2, <2>3
    <2>5. e[2] # q.u
      <3> SUFFICES ASSUME e[2] = q.u PROVE FALSE OBVIOUS
      <3>1. owner[e[1]] = owner[q.p] /\ owner[e[1]] # None BY <2>1, <1>0
      <3> QED BY <3>1, <2>4, <2>1, <1>0 DEF ExecIndInv, PoolInv
    <2> QED BY <1>0, <2>1, <2>4, <2>5
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF ExecIndInv

LEMMA StepRank ==
  ASSUME ExecIndInv, NEW r \in Ranks, Step(r)
  PROVE  ExecIndInv'
  <1> USE ExecAssumptions DEF Design, Sizes, Step, On
  <1> DEFINE idx == at[r] + 1
             j == jobs[idx]
  <1>0. /\ at \in [Ranks -> 0..Len(jobs)]
        /\ at[r] \in 0..Len(jobs) /\ idx \in 1..Len(jobs) /\ j \in AllJobs
        /\ Len(jobs) \in Nat /\ nbatch \in Nat
        /\ \A rx \in Ranks : at'[rx] = IF rx = r THEN idx ELSE at[rx]
    BY ElementOfSeq DEF ExecIndInv, ExecTypeInv, LenProperties
  <1>1. CASE j.k = "batch"
    <2> DEFINE bnew == [n |-> j.n, reads |-> {<<p, tbl[r][p]>> : p \in {x \in Positions : tbl[r][x] # None}}]
    <2>a. /\ j.n \in 1..nbatch /\ j.n > launched[r] /\ launched[r] \in 0..nbatch
          /\ launched \in [Ranks -> 0..nbatch]
          /\ DOMAIN running = Ranks
          /\ \A rx \in Ranks : launched'[rx] = IF rx = r THEN j.n ELSE launched[rx]
          /\ \A rx \in Ranks : running'[rx] = IF rx = r THEN running[r] \cup {bnew} ELSE running[rx]
      BY <1>1, <1>0 DEF ExecIndInv, BatchOrderInv, ExecTypeInv
    <2>b. \A rx \in Ranks, p \in Positions : tbl[rx][p] # None => owner[p] = tbl[rx][p] /\ tbl[rx][p] \in Units
      <3> SUFFICES ASSUME NEW rx \in Ranks, NEW p \in Positions, tbl[rx][p] # None
                   PROVE  owner[p] = tbl[rx][p] /\ tbl[rx][p] \in Units OBVIOUS
      <3>1. owner[p] = tbl[rx][p]
        BY ExecInvSafe DEF Safety, Mapped
      <3>2. tbl[rx][p] \in Units \cup {None} BY DEF ExecIndInv, ExecTypeInv
      <3> QED BY <3>1, <3>2
    <2>1. ExecTypeInv'
      <3>1. bnew.n \in 1..launched'[r] /\ bnew.reads \subseteq Positions \X Units
        BY <1>1, <2>a, <2>b
      <3>2. \A b \in running[r] : b.n \in 1..launched'[r]
        BY <1>1, <2>a DEF ExecIndInv, ExecTypeInv
      <3>3. DOMAIN running' = Ranks /\ running' = [rx \in Ranks |-> running'[rx]]
        BY <1>1, <2>a DEF ExecIndInv, ExecTypeInv
      <3>4. \A rx \in Ranks : \A b \in running'[rx] :
              b = [n |-> b.n, reads |-> b.reads] /\ b.n \in 1..launched'[rx] /\ b.reads \subseteq Positions \X Units
        BY <1>1, <2>a, <3>1, <3>2 DEF ExecIndInv, ExecTypeInv
      <3> QED BY <1>1, <1>0, <2>a, <3>3, <3>4 DEF ExecIndInv, ExecTypeInv
    <2>2. PoolInv'
      BY <1>1 DEF ExecIndInv, PoolInv
    <2>3. BatchOrderInv'
      <3>1. \A i \in 1..at'[r] : jobs[i].k = "batch" => jobs[i].n <= launched'[r]
        BY <1>1, <1>0, <2>a DEF ExecIndInv, BatchOrderInv
      <3>2. \A i \in (at'[r] + 1)..Len(jobs) : jobs[i].k = "batch" => jobs[i].n > launched'[r]
        BY <1>1, <1>0, <2>a DEF ExecIndInv, BatchOrderInv
      <3>3. \A b \in running'[r] : b.n > done'[r] /\ b.n <= launched'[r]
        BY <1>1, <2>a DEF ExecIndInv, BatchOrderInv, ExecTypeInv
      <3>4. \A b1, b2 \in running'[r] : b1.n = b2.n => b1 = b2
        BY <1>1, <2>a DEF ExecIndInv, BatchOrderInv, ExecTypeInv
      <3>5. done'[r] <= launched'[r]
        BY <1>1, <2>a DEF ExecIndInv, BatchOrderInv, ExecTypeInv
      <3> QED BY <1>1, <1>0, <2>a, <3>1, <3>2, <3>3, <3>4, <3>5 DEF ExecIndInv, BatchOrderInv
    <2>4. StampIdInv'
      <3>1. \A i \in 1..Len(jobs) : jobs[i].k = "stamp" => i # idx
        BY <1>1
      <3>2. \A i \in 1..Len(jobs) : jobs[i].k = "stamp" => \A rx \in Ranks : (i <= at'[rx] <=> i <= at[rx])
        BY <3>1, <1>0
      <3> QED BY <1>1, <3>2 DEF ExecIndInv, StampIdInv
    <2>5. TableInv'
      <3> SUFFICES ASSUME NEW px \in Positions
                   PROVE  /\ (owner[px] = None => PosFree(px)')
                          /\ (owner[px] # None /\ px \notin releasing => PosHeld(px)')
                          /\ (px \in releasing => PosReleasing(px)')
        BY <1>1 DEF TableInv
      <3>1. owner[px] = None => PosFree(px)'
        BY <1>1, <1>0 DEF ExecIndInv, TableInv, PosFree
      <3>2. owner[px] # None /\ px \notin releasing => PosHeld(px)'
        BY <1>1, <1>0 DEF ExecIndInv, TableInv, PosHeld
      <3>3. px \in releasing => PosReleasing(px)'
        <4> SUFFICES ASSUME px \in releasing PROVE PosReleasing(px)' OBVIOUS
        <4>1. PICK i \in 1..Len(jobs) :
                /\ jobs[i].k = "stamp" /\ jobs[i].p = px /\ jobs[i].u = owner[px]
                /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # px
                /\ \A rx \in Ranks :
                      /\ at[rx] < i =>
                            /\ tbl[rx][px] \in {None, owner[px]}
                            /\ \A m \in (at[rx] + 1)..(i - 1) :
                                  /\ (jobs[m].k = "map" /\ jobs[m].p = px => jobs[m].u = owner[px])
                                  /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = px)
                      /\ at[rx] >= i =>
                            /\ tbl[rx][px] = None
                            /\ \A b \in running[rx] : <<px, owner[px]>> \in b.reads => b.n <= stamps[jobs[i].id][rx]
          BY DEF ExecIndInv, TableInv, PosReleasing
        <4>2. i # idx BY <1>1, <4>1
        <4>3. (at'[r] < i <=> at[r] < i) /\ (at'[r] >= i <=> at[r] >= i) BY <4>2, <1>0
        <4>4. at'[r] >= i => <<px, owner[px]>> \notin bnew.reads
          <5> SUFFICES ASSUME at'[r] >= i PROVE <<px, owner[px]>> \notin bnew.reads OBVIOUS
          <5>1. tbl[r][px] = None BY <4>1, <4>3
          <5> QED BY <5>1
        <4>5. \A rx \in Ranks :
                /\ at'[rx] < i =>
                      /\ tbl'[rx][px] \in {None, owner'[px]}
                      /\ \A m \in (at'[rx] + 1)..(i - 1) :
                            /\ (jobs'[m].k = "map" /\ jobs'[m].p = px => jobs'[m].u = owner'[px])
                            /\ ~(jobs'[m].k = "stamp" /\ jobs'[m].p = px)
                /\ at'[rx] >= i =>
                      /\ tbl'[rx][px] = None
                      /\ \A b \in running'[rx] : <<px, owner'[px]>> \in b.reads => b.n <= stamps'[jobs'[i].id][rx]
          BY <1>1, <2>a, <4>1, <4>3, <4>4, <1>0
        <4> QED BY <4>1, <4>5 DEF PosReleasing
      <3> QED BY <3>1, <3>2, <3>3
    <2>6. PendingInv'
      BY <1>1, <1>0 DEF ExecIndInv, PendingInv
    <2>7. Isolated'
      <3> SUFFICES ASSUME NEW rx \in Ranks, NEW b \in running'[rx], NEW e \in b.reads
                   PROVE  e[2] \notin free /\ owner[e[1]] = e[2]
        BY <1>1 DEF Isolated
      <3>1. CASE rx = r /\ b = bnew
        <4>1. PICK px \in Positions : tbl[r][px] # None /\ e = <<px, tbl[r][px]>>
          BY <3>1
        <4>2. owner[px] = tbl[r][px] /\ owner[px] # None BY <4>1, <2>b
        <4>3. owner[px] \notin free BY <4>2 DEF ExecIndInv, PoolInv
        <4> QED BY <4>1, <4>2, <4>3
      <3>2. CASE ~(rx = r /\ b = bnew)
        <4>1. b \in running[rx] BY <3>2, <2>a
        <4> QED BY <4>1 DEF ExecIndInv, Isolated
      <3> QED BY <3>1, <3>2
    <2> QED BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7 DEF ExecIndInv
  <1>2. CASE j.k = "map"
    <2>a. /\ j.p \in Positions /\ j.u \in Units
          /\ tbl \in [Ranks -> [Positions -> Units \cup {None}]]
          /\ \A rx \in Ranks, px \in Positions :
                tbl'[rx][px] = IF rx = r /\ px = j.p THEN j.u ELSE tbl[rx][px]
      BY <1>2, <1>0 DEF AllJobs, ExecIndInv, ExecTypeInv
    <2>b. owner[j.p] = j.u
      <3>1. owner[j.p] # None
        BY <1>2, <1>0, <2>a DEF ExecIndInv, TableInv, PosFree
      <3>2. CASE j.p \notin releasing
        BY <3>1, <3>2, <1>2, <1>0, <2>a DEF ExecIndInv, TableInv, PosHeld
      <3>3. CASE j.p \in releasing
        <4>1. PICK i \in 1..Len(jobs) :
                /\ jobs[i].k = "stamp" /\ jobs[i].p = j.p /\ jobs[i].u = owner[j.p]
                /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # j.p
                /\ at[r] < i => \A m \in (at[r] + 1)..(i - 1) :
                                   jobs[m].k = "map" /\ jobs[m].p = j.p => jobs[m].u = owner[j.p]
          BY <3>3, <2>a DEF ExecIndInv, TableInv, PosReleasing
        <4>2. idx < i
          <5>1. idx # i BY <1>2, <4>1
          <5>2. ~(idx > i) BY <1>2, <4>1, <1>0
          <5> QED BY <5>1, <5>2, <1>0
        <4> QED BY <4>1, <4>2, <1>2, <1>0
      <3> QED BY <3>2, <3>3
    <2>1. ExecTypeInv'
      <3>1. at' \in [Ranks -> 0..Len(jobs)] BY <1>0
      <3>2. tbl' \in [Ranks -> [Positions -> Units \cup {None}]] BY <1>2, <2>a
      <3> QED BY <1>2, <3>1, <3>2 DEF ExecIndInv, ExecTypeInv
    <2>2. PoolInv' /\ Isolated'
      BY <1>2 DEF ExecIndInv, PoolInv, Isolated
    <2>3. BatchOrderInv'
      <3>1. \A i \in 1..Len(jobs) : jobs[i].k = "batch" => i # idx BY <1>2
      <3> QED BY <1>2, <3>1, <1>0 DEF ExecIndInv, BatchOrderInv
    <2>4. StampIdInv'
      <3>1. \A i \in 1..Len(jobs) : jobs[i].k = "stamp" => i # idx BY <1>2
      <3> QED BY <1>2, <3>1, <1>0 DEF ExecIndInv, StampIdInv
    <2>5. TableInv'
      <3> SUFFICES ASSUME NEW px \in Positions
                   PROVE  /\ (owner[px] = None => PosFree(px)')
                          /\ (owner[px] # None /\ px \notin releasing => PosHeld(px)')
                          /\ (px \in releasing => PosReleasing(px)')
        BY <1>2 DEF TableInv
      <3>1. owner[px] = None => PosFree(px)'
        <4> SUFFICES ASSUME owner[px] = None PROVE PosFree(px)' OBVIOUS
        <4>1. px # j.p BY <2>b, <2>a
        <4> QED BY <1>2, <2>a, <4>1, <1>0 DEF ExecIndInv, TableInv, PosFree
      <3>2. owner[px] # None /\ px \notin releasing => PosHeld(px)'
        BY <1>2, <2>a, <2>b, <1>0 DEF ExecIndInv, TableInv, PosHeld
      <3>3. px \in releasing => PosReleasing(px)'
        <4> SUFFICES ASSUME px \in releasing PROVE PosReleasing(px)' OBVIOUS
        <4>1. PICK i \in 1..Len(jobs) :
                /\ jobs[i].k = "stamp" /\ jobs[i].p = px /\ jobs[i].u = owner[px]
                /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # px
                /\ \A rx \in Ranks :
                      /\ at[rx] < i =>
                            /\ tbl[rx][px] \in {None, owner[px]}
                            /\ \A m \in (at[rx] + 1)..(i - 1) :
                                  /\ (jobs[m].k = "map" /\ jobs[m].p = px => jobs[m].u = owner[px])
                                  /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = px)
                      /\ at[rx] >= i =>
                            /\ tbl[rx][px] = None
                            /\ \A b \in running[rx] : <<px, owner[px]>> \in b.reads => b.n <= stamps[jobs[i].id][rx]
          BY DEF ExecIndInv, TableInv, PosReleasing
        <4>2. i # idx BY <1>2, <4>1
        <4>3. (at'[r] < i <=> at[r] < i) /\ (at'[r] >= i <=> at[r] >= i) BY <4>2, <1>0
        <4>4. px = j.p => idx < i
          BY <4>1, <4>2, <1>0
        <4>5. \A rx \in Ranks :
                /\ at'[rx] < i =>
                      /\ tbl'[rx][px] \in {None, owner'[px]}
                      /\ \A m \in (at'[rx] + 1)..(i - 1) :
                            /\ (jobs'[m].k = "map" /\ jobs'[m].p = px => jobs'[m].u = owner'[px])
                            /\ ~(jobs'[m].k = "stamp" /\ jobs'[m].p = px)
                /\ at'[rx] >= i =>
                      /\ tbl'[rx][px] = None
                      /\ \A b \in running'[rx] : <<px, owner'[px]>> \in b.reads => b.n <= stamps'[jobs'[i].id][rx]
          BY <1>2, <2>a, <4>1, <4>3, <4>4, <2>b, <1>0
        <4> QED BY <4>1, <4>5 DEF PosReleasing
      <3> QED BY <3>1, <3>2, <3>3
    <2>6. PendingInv'
      BY <1>2, <1>0 DEF ExecIndInv, PendingInv
    <2> QED BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6 DEF ExecIndInv
  <1>3. CASE j.k = "stamp"
    <2>a. /\ j.p \in Positions /\ j.u \in Units /\ j.id \in 1..Len(stamps) /\ launched[r] \in 0..nbatch
          /\ tbl \in [Ranks -> [Positions -> Units \cup {None}]]
          /\ \A rx \in Ranks, px \in Positions :
                tbl'[rx][px] = IF rx = r /\ px = j.p THEN None ELSE tbl[rx][px]
      BY <1>3, <1>0 DEF AllJobs, ExecIndInv, StampIdInv, ExecTypeInv
    <2>b. j.p \in releasing
      <3>1. owner[j.p] # None
        BY <1>3, <1>0, <2>a DEF ExecIndInv, TableInv, PosFree
      <3>2. j.p \in releasing
        BY <3>1, <1>3, <1>0, <2>a DEF ExecIndInv, TableInv, PosHeld
      <3> QED BY <3>2
    <2>c. PICK i0 \in 1..Len(jobs) :
            /\ jobs[i0].k = "stamp" /\ jobs[i0].p = j.p /\ jobs[i0].u = owner[j.p]
            /\ \A m \in (i0 + 1)..Len(jobs) : jobs[m].p # j.p
            /\ \A rx \in Ranks :
                  /\ at[rx] < i0 =>
                        /\ tbl[rx][j.p] \in {None, owner[j.p]}
                        /\ \A m \in (at[rx] + 1)..(i0 - 1) :
                              /\ (jobs[m].k = "map" /\ jobs[m].p = j.p => jobs[m].u = owner[j.p])
                              /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = j.p)
                  /\ at[rx] >= i0 =>
                        /\ tbl[rx][j.p] = None
                        /\ \A b \in running[rx] : <<j.p, owner[j.p]>> \in b.reads => b.n <= stamps[jobs[i0].id][rx]
      BY <2>b, <2>a DEF ExecIndInv, TableInv, PosReleasing
    <2>d. i0 = idx
      <3>1. ~(idx > i0) BY <2>c, <1>0
      <3>2. ~(idx < i0) BY <2>c, <1>3, <1>0
      <3> QED BY <3>1, <3>2, <1>0
    <2>e. /\ stamps' \in Seq([Ranks -> {-1} \cup (0..nbatch)])
          /\ Len(stamps') = Len(stamps)
          /\ \A id \in 1..Len(stamps) :
                stamps'[id] = IF id = j.id THEN [stamps[j.id] EXCEPT ![r] = launched[r]] ELSE stamps[id]
          /\ \A rx \in Ranks :
                stamps'[j.id][rx] = IF rx = r THEN launched[r] ELSE stamps[j.id][rx]
      <3>1. [stamps[j.id] EXCEPT ![r] = launched[r]] \in [Ranks -> {-1} \cup (0..nbatch)]
        BY <2>a, ElementOfSeq DEF ExecIndInv, ExecTypeInv
      <3>2. stamps' = [stamps EXCEPT ![j.id] = [stamps[j.id] EXCEPT ![r] = launched[r]]]
        BY <1>3, <2>a DEF ExecIndInv, ExecTypeInv
      <3>3. /\ stamps' \in Seq([Ranks -> {-1} \cup (0..nbatch)])
            /\ Len(stamps') = Len(stamps)
            /\ \A id \in 1..Len(stamps) :
                  stamps'[id] = IF id = j.id THEN [stamps[j.id] EXCEPT ![r] = launched[r]] ELSE stamps[id]
        BY <3>1, <3>2, <2>a, ExceptSeq DEF ExecIndInv, ExecTypeInv
      <3>4. \A rx \in Ranks : stamps'[j.id][rx] = IF rx = r THEN launched[r] ELSE stamps[j.id][rx]
        BY <3>3, <2>a, ElementOfSeq DEF ExecIndInv, ExecTypeInv
      <3> QED BY <3>3, <3>4
    <2>1. ExecTypeInv'
      BY <1>3, <1>0, <2>a, <2>e DEF ExecIndInv, ExecTypeInv
    <2>2. PoolInv' /\ Isolated'
      BY <1>3 DEF ExecIndInv, PoolInv, Isolated
    <2>3. BatchOrderInv'
      <3>1. \A i \in 1..Len(jobs) : jobs[i].k = "batch" => i # idx BY <1>3
      <3> QED BY <1>3, <3>1, <1>0 DEF ExecIndInv, BatchOrderInv
    <2>4. StampIdInv'
      <3>1. \A i \in 1..Len(jobs) : jobs[i].k = "stamp" =>
              \A rx \in Ranks : stamps'[jobs[i].id][rx] >= 0 <=> i <= at'[rx]
        <4> SUFFICES ASSUME NEW i \in 1..Len(jobs), jobs[i].k = "stamp", NEW rx \in Ranks
                     PROVE  stamps'[jobs[i].id][rx] >= 0 <=> i <= at'[rx] OBVIOUS
        <4>1. CASE i = idx /\ rx = r
          BY <4>1, <2>a, <2>e, <1>0
        <4>2. CASE i = idx /\ rx # r
          BY <4>2, <2>a, <2>e, <1>0 DEF ExecIndInv, StampIdInv
        <4>3. CASE i # idx
          <5>1. jobs[i].id \in 1..Len(stamps) /\ jobs[i].id # j.id
            BY <4>3, <1>3, <1>0 DEF ExecIndInv, StampIdInv
          <5>2. stamps'[jobs[i].id] = stamps[jobs[i].id] BY <5>1, <2>e
          <5>3. i <= at'[rx] <=> i <= at[rx] BY <4>3, <1>0
          <5> QED BY <5>2, <5>3 DEF ExecIndInv, StampIdInv
        <4> QED BY <4>1, <4>2, <4>3
      <3> QED BY <1>3, <2>e, <3>1 DEF ExecIndInv, StampIdInv
    <2>5. TableInv'
      <3> SUFFICES ASSUME NEW px \in Positions
                   PROVE  /\ (owner[px] = None => PosFree(px)')
                          /\ (owner[px] # None /\ px \notin releasing => PosHeld(px)')
                          /\ (px \in releasing => PosReleasing(px)')
        BY <1>3 DEF TableInv
      <3>1. owner[px] = None => PosFree(px)'
        <4> SUFFICES ASSUME owner[px] = None PROVE PosFree(px)' OBVIOUS
        <4>1. px # j.p BY <2>b, <2>a DEF ExecIndInv, PoolInv
        <4> QED BY <1>3, <2>a, <4>1, <1>0 DEF ExecIndInv, TableInv, PosFree
      <3>2. owner[px] # None /\ px \notin releasing => PosHeld(px)'
        <4> SUFFICES ASSUME owner[px] # None, px \notin releasing PROVE PosHeld(px)' OBVIOUS
        <4>1. px # j.p BY <2>b
        <4> QED BY <1>3, <2>a, <4>1, <1>0 DEF ExecIndInv, TableInv, PosHeld
      <3>3. px \in releasing => PosReleasing(px)'
        <4> SUFFICES ASSUME px \in releasing PROVE PosReleasing(px)' OBVIOUS
        <4>1. CASE px = j.p
          <5>1. at'[r] = i0 /\ tbl'[r][px] = None
            BY <4>1, <2>d, <2>a, <1>0
          <5>2. stamps'[jobs[i0].id][r] = launched[r]
            BY <2>d, <2>e
          <5>3. \A b \in running[r] : b.n <= launched[r]
            BY DEF ExecIndInv, BatchOrderInv
          <5>4. \A rx \in Ranks : rx # r => stamps'[jobs[i0].id][rx] = stamps[jobs[i0].id][rx]
            BY <2>d, <2>e
          <5>5. \A rx \in Ranks :
                  /\ at'[rx] < i0 =>
                        /\ tbl'[rx][px] \in {None, owner[px]}
                        /\ \A m \in (at'[rx] + 1)..(i0 - 1) :
                              /\ (jobs[m].k = "map" /\ jobs[m].p = px => jobs[m].u = owner[px])
                              /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = px)
                  /\ at'[rx] >= i0 =>
                        /\ tbl'[rx][px] = None
                        /\ \A b \in running[rx] : <<px, owner[px]>> \in b.reads => b.n <= stamps'[jobs[i0].id][rx]
            BY <4>1, <2>a, <2>c, <5>1, <5>2, <5>3, <5>4, <1>0
          <5> QED BY <4>1, <1>3, <2>c, <5>5 DEF PosReleasing
        <4>2. CASE px # j.p
          <5>1. PICK i \in 1..Len(jobs) :
                  /\ jobs[i].k = "stamp" /\ jobs[i].p = px /\ jobs[i].u = owner[px]
                  /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # px
                  /\ \A rx \in Ranks :
                        /\ at[rx] < i =>
                              /\ tbl[rx][px] \in {None, owner[px]}
                              /\ \A m \in (at[rx] + 1)..(i - 1) :
                                    /\ (jobs[m].k = "map" /\ jobs[m].p = px => jobs[m].u = owner[px])
                                    /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = px)
                        /\ at[rx] >= i =>
                              /\ tbl[rx][px] = None
                              /\ \A b \in running[rx] : <<px, owner[px]>> \in b.reads => b.n <= stamps[jobs[i].id][rx]
            BY DEF ExecIndInv, TableInv, PosReleasing
          <5>2. i # idx /\ jobs[i].id \in 1..Len(stamps) /\ jobs[i].id # j.id
            BY <4>2, <5>1, <1>3, <1>0 DEF ExecIndInv, StampIdInv
          <5>3. stamps'[jobs[i].id] = stamps[jobs[i].id]
            BY <5>2, <2>e
          <5>4. (at'[r] < i <=> at[r] < i) /\ (at'[r] >= i <=> at[r] >= i)
            BY <5>2, <1>0
          <5>5. \A rx \in Ranks :
                  /\ at'[rx] < i =>
                        /\ tbl'[rx][px] \in {None, owner[px]}
                        /\ \A m \in (at'[rx] + 1)..(i - 1) :
                              /\ (jobs[m].k = "map" /\ jobs[m].p = px => jobs[m].u = owner[px])
                              /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = px)
                  /\ at'[rx] >= i =>
                        /\ tbl'[rx][px] = None
                        /\ \A b \in running[rx] : <<px, owner[px]>> \in b.reads => b.n <= stamps'[jobs[i].id][rx]
            BY <4>2, <2>a, <5>1, <5>3, <5>4, <1>0
          <5> QED BY <1>3, <5>1, <5>5 DEF PosReleasing
        <4> QED BY <4>1, <4>2
      <3> QED BY <3>1, <3>2, <3>3
    <2>6. PendingInv'
      <3> SUFFICES ASSUME NEW q \in pending PROVE
            /\ q.p \in releasing /\ q.u = owner[q.p]
            /\ \E i \in 1..Len(jobs) :
                  /\ jobs[i].k = "stamp" /\ jobs[i].p = q.p /\ jobs[i].u = q.u
                  /\ jobs[i].id \in sent
                  /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # q.p
                  /\ \A rx \in Ranks : at'[rx] >= i /\ stamps'[jobs[i].id][rx] <= q.s
        BY <1>3 DEF ExecIndInv, PendingInv
      <3>1. q.p \in releasing /\ q.u = owner[q.p] BY DEF ExecIndInv, PendingInv
      <3>2. PICK i \in 1..Len(jobs) :
              /\ jobs[i].k = "stamp" /\ jobs[i].p = q.p /\ jobs[i].u = q.u
              /\ jobs[i].id \in sent
              /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # q.p
              /\ \A rx \in Ranks : at[rx] >= i /\ stamps[jobs[i].id][rx] <= q.s
        BY DEF ExecIndInv, PendingInv
      <3>3. i # idx BY <3>2, <1>0
      <3>4. jobs[i].id \in 1..Len(stamps) /\ jobs[i].id # j.id
        BY <3>3, <3>2, <1>3, <1>0 DEF ExecIndInv, StampIdInv
      <3>5. stamps'[jobs[i].id] = stamps[jobs[i].id]
        BY <3>4, <2>e
      <3>6. \A rx \in Ranks : at'[rx] >= i BY <3>2, <1>0
      <3> QED BY <3>1, <3>2, <3>5, <3>6
    <2> QED BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6 DEF ExecIndInv
  <1> QED BY <1>1, <1>2, <1>3, <1>0 DEF AllJobs

(* A batch that ends in any order keeps the order: the rank states d at or *)
(* above what it stated before and below every batch still open.          *)
LEMMA StepDeviceEnd ==
  ASSUME ExecIndInv, NEW r \in Ranks, NEW b \in running[r], NEW d \in 0..MaxBatch,
         DeviceEnd(r, b, d)
  PROVE  ExecIndInv'
  <1> USE ExecAssumptions DEF Design, Sizes
  <1>0. /\ DOMAIN running = Ranks /\ running = [rx \in Ranks |-> running[rx]]
        /\ done \in [Ranks -> 0..nbatch] /\ launched \in [Ranks -> 0..nbatch]
        /\ ended \in [Ranks -> 0..nbatch] /\ nbatch \in Nat
    BY DEF ExecIndInv, ExecTypeInv
  <1>c. /\ running' = [running EXCEPT ![r] = running[r] \ {b}]
        /\ done' = [done EXCEPT ![r] = d]
        /\ d \in done[r]..launched[r]
        /\ \A y \in running'[r] : y.n > d
        /\ UNCHANGED <<free, owner, pending, jobs, nbatch, at, tbl, launched, ended, stamps,
                       releasing, sent, word>>
    BY DEF DeviceEnd
  <1>d. /\ DOMAIN running' = Ranks /\ running' = [rx \in Ranks |-> running'[rx]]
        /\ \A rx \in Ranks : running'[rx] = IF rx = r THEN running[r] \ {b} ELSE running[rx]
        /\ \A rx \in Ranks : done'[rx] = IF rx = r THEN d ELSE done[rx]
    BY <1>0, <1>c
  <1>b. /\ d \in Nat /\ done[r] <= d /\ d <= launched[r] /\ d \in 0..nbatch
        /\ \A y \in running[r] \ {b} : y.n > d
    BY <1>0, <1>c, <1>d
  <1>1. ExecTypeInv'
    BY <1>0, <1>b, <1>c, <1>d DEF ExecIndInv, ExecTypeInv
  <1>2. PoolInv' /\ StampIdInv' /\ PendingInv' /\ Isolated'
    BY <1>c, <1>d DEF ExecIndInv, PoolInv, StampIdInv, PendingInv, Isolated
  <1>3. BatchOrderInv'
    <2>1. \A y \in running'[r] : y.n > done'[r] /\ y.n <= launched'[r]
      <3> SUFFICES ASSUME NEW y \in running[r] \ {b} PROVE y.n > d /\ y.n <= launched[r]
        BY <1>c, <1>d
      <3>1. y.n > d BY <1>b
      <3>2. y.n <= launched[r] BY DEF ExecIndInv, BatchOrderInv
      <3> QED BY <3>1, <3>2
    <2>2. ended[r] <= d
      <3>1. ended[r] <= done[r] BY DEF ExecIndInv, BatchOrderInv
      <3>2. ended[r] \in Nat /\ done[r] \in Nat BY <1>0
      <3> QED BY <3>1, <3>2, <1>b
    <2>3. \A rx \in Ranks :
            /\ \A i \in 1..at'[rx] : jobs'[i].k = "batch" => jobs'[i].n <= launched'[rx]
            /\ \A i \in (at'[rx] + 1)..Len(jobs') : jobs'[i].k = "batch" => jobs'[i].n > launched'[rx]
            /\ \A bx \in running'[rx] : bx.n > done'[rx] /\ bx.n <= launched'[rx]
            /\ \A b1, b2 \in running'[rx] : b1.n = b2.n => b1 = b2
            /\ done'[rx] <= launched'[rx]
            /\ ended'[rx] <= done'[rx]
            /\ word' <= ended'[rx]
      <3> SUFFICES ASSUME NEW rx \in Ranks PROVE
            /\ \A i \in 1..at[rx] : jobs[i].k = "batch" => jobs[i].n <= launched[rx]
            /\ \A i \in (at[rx] + 1)..Len(jobs) : jobs[i].k = "batch" => jobs[i].n > launched[rx]
            /\ \A bx \in running'[rx] : bx.n > done'[rx] /\ bx.n <= launched[rx]
            /\ \A b1, b2 \in running'[rx] : b1.n = b2.n => b1 = b2
            /\ done'[rx] <= launched[rx]
            /\ ended[rx] <= done'[rx]
            /\ word <= ended[rx]
        BY <1>c
      <3>1. CASE rx = r
        <4>1. done'[r] = d /\ running'[r] = running[r] \ {b} BY <1>d
        <4>2. \A b1, b2 \in running'[r] : b1.n = b2.n => b1 = b2
          BY <4>1 DEF ExecIndInv, BatchOrderInv
        <4>3. done'[r] <= launched[r] /\ ended[r] <= done'[r]
          BY <4>1, <1>b, <2>2
        <4> QED BY <3>1, <2>1, <4>2, <4>3, <1>c DEF ExecIndInv, BatchOrderInv
      <3>2. CASE rx # r
        BY <3>2, <1>d DEF ExecIndInv, BatchOrderInv
      <3> QED BY <3>1, <3>2
    <2> QED BY <2>3, <1>c DEF ExecIndInv, BatchOrderInv
  <1>4. TableInv'
    <2> SUFFICES ASSUME NEW px \in Positions
                 PROVE  /\ (owner[px] = None => PosFree(px)')
                        /\ (owner[px] # None /\ px \notin releasing => PosHeld(px)')
                        /\ (px \in releasing => PosReleasing(px)')
      BY <1>c DEF TableInv
    <2>1. owner[px] = None => PosFree(px)'
      BY <1>c DEF ExecIndInv, TableInv, PosFree
    <2>2. owner[px] # None /\ px \notin releasing => PosHeld(px)'
      BY <1>c DEF ExecIndInv, TableInv, PosHeld
    <2>3. px \in releasing => PosReleasing(px)'
      <3> SUFFICES ASSUME px \in releasing PROVE PosReleasing(px)' OBVIOUS
      <3>1. PICK i \in 1..Len(jobs) :
              /\ jobs[i].k = "stamp" /\ jobs[i].p = px /\ jobs[i].u = owner[px]
              /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # px
              /\ \A rx \in Ranks :
                    /\ at[rx] < i =>
                          /\ tbl[rx][px] \in {None, owner[px]}
                          /\ \A m \in (at[rx] + 1)..(i - 1) :
                                /\ (jobs[m].k = "map" /\ jobs[m].p = px => jobs[m].u = owner[px])
                                /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = px)
                    /\ at[rx] >= i =>
                          /\ tbl[rx][px] = None
                          /\ \A bx \in running[rx] : <<px, owner[px]>> \in bx.reads => bx.n <= stamps[jobs[i].id][rx]
        BY DEF ExecIndInv, TableInv, PosReleasing
      <3>2. \A rx \in Ranks : running'[rx] \subseteq running[rx] BY <1>d
      <3> QED BY <3>1, <3>2, <1>c DEF PosReleasing
    <2> QED BY <2>1, <2>2, <2>3
  <1> QED BY <1>1, <1>2, <1>3, <1>4 DEF ExecIndInv

LEMMA StepReport ==
  ASSUME ExecIndInv, NEW r \in Ranks, Report(r)
  PROVE  ExecIndInv'
  <1> USE ExecAssumptions DEF Design, Sizes, Report, On
  <1> DEFINE e == [ended EXCEPT ![r] = IF done[r] > @ THEN done[r] ELSE @]
             S == {e[rx] : rx \in Ranks}
             level == Min(S)
  <1>0. ended \in [Ranks -> 0..nbatch] /\ done \in [Ranks -> 0..nbatch] /\ word \in 0..nbatch
        /\ nbatch \in Nat
    BY DEF ExecIndInv, ExecTypeInv
  <1>a. e \in [Ranks -> 0..nbatch] /\ \A rx \in Ranks : e[rx] <= done[rx] /\ ended[rx] <= e[rx]
    BY <1>0 DEF ExecIndInv, BatchOrderInv
  <1>b. S \subseteq Nat /\ S # {}
    BY <1>a
  <1>c. level \in S /\ \A y \in S : level <= y
    BY <1>b, MinNatProp
  <1>d. level \in 0..nbatch /\ \A rx \in Ranks : level <= e[rx]
    BY <1>a, <1>c
  <1>e. word' \in 0..nbatch /\ \A rx \in Ranks : word' <= e[rx]
    BY <1>0, <1>a, <1>d DEF ExecIndInv, BatchOrderInv
  <1>1. ExecTypeInv'
    BY <1>a, <1>e DEF ExecIndInv, ExecTypeInv
  <1>2. PoolInv' /\ StampIdInv' /\ TableInv' /\ PendingInv' /\ Isolated'
    BY DEF ExecIndInv, PoolInv, StampIdInv, TableInv, PosFree, PosHeld, PosReleasing, PendingInv, Isolated
  <1>3. BatchOrderInv'
    BY <1>a, <1>e DEF ExecIndInv, BatchOrderInv
  <1> QED BY <1>1, <1>2, <1>3 DEF ExecIndInv

LEMMA ExecStutter ==
  ASSUME ExecIndInv, UNCHANGED vars
  PROVE  ExecIndInv'
  BY DEF vars, ExecIndInv, ExecTypeInv, PoolInv, BatchOrderInv, StampIdInv,
         TableInv, PosFree, PosHeld, PosReleasing, PendingInv, Isolated

THEOREM ExecStep == ExecIndInv /\ [Next]_vars => ExecIndInv'
  <1> SUFFICES ASSUME ExecIndInv, [Next]_vars PROVE ExecIndInv' OBVIOUS
  <1>1. CASE \E p \in Positions, u \in Units : Allocate(p, u)
    BY <1>1, StepAllocate
  <1>2. CASE \E p \in Positions : Release(p)
    BY <1>2, StepRelease
  <1>3. CASE Batch
    BY <1>3, StepBatch
  <1>4. CASE \E i \in 1..Len(jobs) : Submit(i)
    BY <1>4, StepSubmit
  <1>5. CASE \E q \in pending : Take(q)
    BY <1>5, StepTake
  <1>6. CASE \E r \in Ranks :
                \/ Step(r)
                \/ Report(r)
                \/ \E b \in running[r], d \in 0 .. MaxBatch : DeviceEnd(r, b, d)
    <2>1. PICK r \in Ranks :
                \/ Step(r)
                \/ Report(r)
                \/ \E b \in running[r], d \in 0 .. MaxBatch : DeviceEnd(r, b, d)
      BY <1>6
    <2>2. CASE Step(r) BY <2>2, StepRank
    <2>3. CASE Report(r) BY <2>3, StepReport
    <2>4. CASE \E b \in running[r], d \in 0 .. MaxBatch : DeviceEnd(r, b, d)
      BY <2>4, StepDeviceEnd
    <2> QED BY <2>1, <2>2, <2>3, <2>4
  <1>7. CASE UNCHANGED vars
    BY <1>7, ExecStutter
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF Next

THEOREM ExecInvariant == Spec => []ExecIndInv
  <1>1. Init => ExecIndInv BY ExecInitInv
  <1>2. ExecIndInv /\ [Next]_vars => ExecIndInv' BY ExecStep
  <1> QED BY <1>1, <1>2, PTL DEF Spec

THEOREM ExecSafe == Spec => []Safety
  <1>1. ExecIndInv => Safety BY ExecInvSafe
  <1> QED BY <1>1, ExecInvariant, PTL

-----------------------------------------------------------------------------
(* X3: `word` only rises (`Rising == [][word' >= word]_vars`).             *)

WordRises == word' >= word

LEMMA ExecWordRises == ExecIndInv /\ [Next]_vars => [WordRises]_vars
  <1> SUFFICES ASSUME ExecIndInv, [Next]_vars PROVE [WordRises]_vars OBVIOUS
  <1> USE ExecAssumptions DEF Design, Sizes, WordRises
  <1>0. word \in Nat BY DEF ExecIndInv, ExecTypeInv
  <1>1. CASE \E p \in Positions, u \in Units : Allocate(p, u)
    BY <1>1, <1>0 DEF Allocate
  <1>2. CASE \E p \in Positions : Release(p)
    BY <1>2, <1>0 DEF Release
  <1>3. CASE Batch
    BY <1>3, <1>0 DEF Batch
  <1>4. CASE \E i \in 1..Len(jobs) : Submit(i)
    BY <1>4, <1>0 DEF Submit
  <1>5. CASE \E q \in pending : Take(q)
    BY <1>5, <1>0 DEF Take
  <1>6. CASE \E r \in Ranks :
                \/ Step(r)
                \/ \E b \in running[r], d \in 0 .. MaxBatch : DeviceEnd(r, b, d)
    BY <1>6, <1>0 DEF Step, DeviceEnd
  <1>7. CASE \E r \in Ranks : Report(r)
    <2>1. PICK r \in Ranks : Report(r) BY <1>7
    <2> DEFINE e == [ended EXCEPT ![r] = IF done[r] > @ THEN done[r] ELSE @]
               S == {e[rx] : rx \in Ranks}
               level == Min(S)
    <2>2. ended \in [Ranks -> 0..nbatch] /\ done \in [Ranks -> 0..nbatch] /\ nbatch \in Nat
      BY DEF ExecIndInv, ExecTypeInv
    <2>3. e \in [Ranks -> 0..nbatch] BY <2>2
    <2>4. S \subseteq Nat /\ S # {} BY <2>3
    <2>5. level \in Nat BY <2>4, MinNatProp
    <2>6. word' = IF level > word THEN level ELSE word BY <2>1 DEF Report, On
    <2> QED BY <1>0, <2>5, <2>6
  <1>8. CASE UNCHANGED vars
    BY <1>8, <1>0 DEF vars
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF Next

THEOREM ExecRising == Spec => Rising
  <1>1. [][ExecIndInv /\ [Next]_vars => [WordRises]_vars]_vars
    BY ExecWordRises, PTL
  <1>2. Spec => []ExecIndInv /\ [][Next]_vars
    BY ExecInvariant, PTL DEF Spec
  <1>3. Spec => [][WordRises]_vars
    BY <1>1, <1>2, PTL
  <1> QED BY <1>3 DEF Rising, WordRises
=============================================================================
