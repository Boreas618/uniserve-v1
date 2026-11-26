---------------------------- MODULE RequestsStep ----------------------------
(***************************************************************************)
(* Inductive step of Requests for every action of Next, plus assembly:     *)
(*   THEOREM Invariant   == Spec => []IndInv                               *)
(*   THEOREM Safe        == Spec => []Safety         (Q1, Q3, Q4, Q5)      *)
(*   THEOREM AppendOnly  == Spec => Q2_TokensAppendOnly   (Q2)             *)
(*   THEOREM EndsOnce    == Spec => Q5_EndsOnce           (Q5)             *)
(***************************************************************************)
EXTENDS RequestsProof

USE Assumptions DEF Design

(***************************************************************************)
(* Facts about the queue of steps in flight.                               *)
(***************************************************************************)

LEMMA QueueType ==
  ASSUME IndInv, NEW q \in Requests
  PROVE  /\ steps[q] \in Seq(StepRecs)
         /\ Len(steps[q]) \in Nat
         /\ CommittedSum(steps[q]) \in Nat
         /\ \A i \in 1..Len(steps[q]) : steps[q][i] \in StepRecs
  <1>1. steps[q] \in Seq(StepRecs)
    BY DEF IndInv, TypeOK
  <1> QED
    BY <1>1, SumType, LenProperties, ElementOfSeq

\* Steps whose context commits form a prefix sum to nothing when the oldest has none.
LEMMA FifoZero ==
  ASSUME NEW s \in Seq(StepRecs),
         \A i, j \in 1..Len(s) : i < j /\ s[j].ctxDone => s[i].ctxDone,
         \A i \in 1..Len(s) : ~s[i].ctxDone => s[i].committed = 0,
         s = <<>> \/ ~s[1].ctxDone
  PROVE  CommittedSum(s) = 0
  <1>1. \A i \in 1..Len(s) : s[i].committed = 0
    <2> SUFFICES ASSUME NEW i \in 1..Len(s) PROVE ~s[i].ctxDone
      OBVIOUS
    <2>1. s # <<>> /\ ~s[1].ctxDone /\ 1 \in 1..Len(s)
      BY EmptySeq, LenProperties
    <2> QED
      BY <2>1
  <1> QED
    BY <1>1, SumZero

\* The oldest step's committed positions are at most the sum of all of them.
LEMMA HeadSum ==
  ASSUME NEW s \in Seq(StepRecs), s # <<>>
  PROVE  /\ Tail(s) \in Seq(StepRecs)
         /\ Len(Tail(s)) = Len(s) - 1
         /\ \A i \in 1..Len(Tail(s)) : Tail(s)[i] = s[i + 1]
         /\ CommittedSum(s) = s[1].committed + CommittedSum(Tail(s))
         /\ s[1] \in StepRecs /\ Head(s) = s[1]
         /\ s[1].committed \in Nat /\ CommittedSum(Tail(s)) \in Nat
  <1>1. /\ Tail(s) \in Seq(StepRecs)
        /\ Len(Tail(s)) = Len(s) - 1
        /\ \A i \in 1..Len(Tail(s)) : Tail(s)[i] = s[i + 1]
        /\ Head(s) \in StepRecs /\ Head(s) = s[1]
        /\ Len(s) >= 1
    BY HeadTailProperties, EmptySeq, LenProperties DEF Head
  <1>2. CommittedSum(s) = s[1].committed + CommittedSum(Tail(s))
    BY <1>1, SumTail
  <1> QED
    BY <1>1, <1>2, SumType DEF StepRecs

\* The queue facts `StepInv` states for one request.
StepsOf(s) ==
    /\ \A i, j \in 1..Len(s) : i < j /\ s[j].ctxDone => s[i].ctxDone
    /\ \A i \in 1..Len(s) :
          /\ s[i].gen = engineGen
          /\ s[i].bound >= 1
          /\ IF s[i].ctxDone
             THEN /\ s[i].ranks = Ranks
                  /\ s[i].committed \in 1..s[i].bound
             ELSE s[i].committed = 0

LEMMA QueueInv ==
  ASSUME IndInv, NEW q \in Requests
  PROVE  StepsOf(steps[q])
  BY DEF IndInv, StepInv, StepsOf

\* The steps behind the oldest keep the queue facts.
LEMMA TailInv ==
  ASSUME NEW s \in Seq(StepRecs), s # <<>>, StepsOf(s)
  PROVE  StepsOf(Tail(s))
  <1>1. /\ Tail(s) \in Seq(StepRecs) /\ Len(Tail(s)) = Len(s) - 1
        /\ \A i \in 1..Len(Tail(s)) : Tail(s)[i] = s[i + 1]
        /\ Len(s) \in Nat
    BY HeadTailProperties, LenProperties
  <1>2. \A i, j \in 1..Len(Tail(s)) : i < j /\ Tail(s)[j].ctxDone => Tail(s)[i].ctxDone
    <2> SUFFICES ASSUME NEW i \in 1..Len(Tail(s)), NEW j \in 1..Len(Tail(s)), i < j,
                        Tail(s)[j].ctxDone
                 PROVE  Tail(s)[i].ctxDone
      OBVIOUS
    <2>1. i + 1 \in 1..Len(s) /\ j + 1 \in 1..Len(s) /\ i + 1 < j + 1 /\ s[j + 1].ctxDone
      BY <1>1
    <2> QED
      BY <1>1, <2>1 DEF StepsOf
  <1>3. \A i \in 1..Len(Tail(s)) :
          /\ Tail(s)[i].gen = engineGen
          /\ Tail(s)[i].bound >= 1
          /\ IF Tail(s)[i].ctxDone
             THEN /\ Tail(s)[i].ranks = Ranks
                  /\ Tail(s)[i].committed \in 1..Tail(s)[i].bound
             ELSE Tail(s)[i].committed = 0
    <2> SUFFICES ASSUME NEW i \in 1..Len(Tail(s))
                 PROVE  /\ Tail(s)[i].gen = engineGen
                        /\ Tail(s)[i].bound >= 1
                        /\ IF Tail(s)[i].ctxDone
                           THEN /\ Tail(s)[i].ranks = Ranks
                                /\ Tail(s)[i].committed \in 1..Tail(s)[i].bound
                           ELSE Tail(s)[i].committed = 0
      OBVIOUS
    <2>1. i + 1 \in 1..Len(s) /\ Tail(s)[i] = s[i + 1]
      BY <1>1
    <2> QED
      BY <2>1 DEF StepsOf
  <1> QED
    BY <1>2, <1>3 DEF StepsOf

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Q3_PositionCommitted,
         Q4_ResumableAfterLoss, Q5_RunningMeetsNoStop, StepInv, RecordInv, TotalLen, vars

(***************************************************************************)
(* Admission, mounting and a cached prefix.                                *)
(***************************************************************************)

LEMMA StepAdmit ==
  ASSUME IndInv, NEW q \in Requests, NEW pSeq \in [1..PromptLen[q] -> Tokens], NEW s \in Seeds,
         NEW st \in StopChoices, Admit(q, pSeq, s, st)
  PROVE  IndInv'
  <1>1. pSeq \in Seq(Tokens) /\ Len(pSeq) = PromptLen[q]
    BY PromptSeqType
  <1>0. st \in StopRecs
    BY DEF Sizes
  <1>2. TypeOK'
    BY <1>0, <1>1 DEF IndInv, TypeOK, Admit, ReqStates, engineVars
  <1>3. Q1_TokenFromCompletedStep'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Admit
  <1>4. Q3_PositionCommitted'
    BY <1>1 DEF IndInv, TypeOK, Q3_PositionCommitted, RecordInv, StepInv, Admit, TotalLen, engineVars
  <1>5. Q4_ResumableAfterLoss'
    BY <1>1 DEF IndInv, TypeOK, Q4_ResumableAfterLoss, RecordInv, StepInv, Admit, TotalLen, engineVars
  <1>6. StepInv'
    BY <1>1 DEF IndInv, TypeOK, StepInv, Sizes, RecordInv, Admit, TotalLen, engineVars
  <1>7. RecordInv'
    BY <1>1 DEF IndInv, TypeOK, RecordInv, Admit
  <1>8. Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q5_RunningMeetsNoStop, RecordInv, Admit
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF IndInv

LEMMA StepMount ==
  ASSUME IndInv, NEW q \in Requests, Mount(q)
  PROVE  IndInv'
  <1>0. CommittedSum(steps[q]) = 0
    BY SumEmpty DEF Mount
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, Mount, daemonVars
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, Mount, daemonVars
  <1>3. Q3_PositionCommitted'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, Mount, daemonVars, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY DEF IndInv, TypeOK, Q4_ResumableAfterLoss, Mount, daemonVars, TotalLen
  <1>5. StepInv'
    BY <1>0 DEF IndInv, TypeOK, StepInv, Sizes, Mount, daemonVars, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepMapped ==
  ASSUME IndInv, NEW q \in Requests, NEW n \in 1..(PromptLen[q] + MaxGen), Mapped(q, n)
  PROVE  IndInv'
  <1>0. CommittedSum(steps[q]) = 0
    BY SumEmpty DEF Mapped
  <1>1. n \in Nat /\ Max2(durablePos[q], n) \in Nat
        /\ durablePos[q] <= Max2(durablePos[q], n) /\ n <= Max2(durablePos[q], n)
    BY DEF IndInv, TypeOK, Max2, Sizes
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, Mapped
  <1>3. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, Mapped
  <1>4. Q3_PositionCommitted'
    BY <1>1 DEF IndInv, TypeOK, Q3_PositionCommitted, Mapped, TotalLen
  <1>5. Q4_ResumableAfterLoss'
    BY <1>1 DEF IndInv, TypeOK, Q4_ResumableAfterLoss, Mapped, TotalLen
  <1>6. StepInv'
    BY <1>0, <1>1 DEF IndInv, TypeOK, StepInv, Sizes, Mapped, TotalLen
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv

(***************************************************************************)
(* Launch, rank completion and context commit.                             *)
(***************************************************************************)

LEMMA StepLaunch ==
  ASSUME IndInv, NEW q \in Requests, NEW b \in 1..MaxBound, Launch(q, b)
  PROVE  IndInv'
  <1> DEFINE x == NewStep(engineGen, b)
             A == Append(steps[q], x)
  <1>0. /\ steps[q] \in Seq(StepRecs) /\ Len(steps[q]) \in Nat
        /\ CommittedSum(steps[q]) \in Nat
    BY QueueType
  <1>1. x \in StepRecs
    BY DEF IndInv, TypeOK, NewStep, StepRecs
  <1>2. /\ A \in Seq(StepRecs)
        /\ Len(A) = Len(steps[q]) + 1
        /\ \A i \in 1..Len(steps[q]) : A[i] = steps[q][i]
        /\ A[Len(steps[q]) + 1] = x
    BY <1>0, <1>1, AppendProperties
  <1>3. CommittedSum(A) = CommittedSum(steps[q])
    <2>1. CommittedSum(A) = CommittedSum(steps[q]) + A[Len(A)].committed
      BY <1>0, <1>2, SumAppend
    <2>2. A[Len(A)].committed = 0
      BY <1>0, <1>2 DEF x, NewStep
    <2> QED
      BY <1>0, <2>1, <2>2
  <1>a. /\ steps' = [steps EXCEPT ![q] = A]
        /\ engineAlive /\ rstate[q] = "running" /\ mounted[q]
        /\ Len(steps[q]) < MaxInFlight
        /\ UNCHANGED <<daemonVars, engineAlive, engineGen, lossCount, mounted, ctxCommitted, preempts>>
    BY DEF Launch
  <1> HIDE DEF Launch, A, x
  <1>4. TypeOK'
    BY <1>2, <1>a DEF IndInv, TypeOK, daemonVars
  <1>5. Q1_TokenFromCompletedStep' /\ Q4_ResumableAfterLoss' /\ RecordInv'
        /\ Q5_RunningMeetsNoStop'
    BY <1>a DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Q4_ResumableAfterLoss, RecordInv,
           Q5_RunningMeetsNoStop, daemonVars, TotalLen
  <1>6. Q3_PositionCommitted'
    <2> SUFFICES ASSUME NEW r \in Requests, rstate'[r] # "new"
                 PROVE  /\ recPos'[r] <= durablePos'[r]
                        /\ recPos'[r] <= TotalLen(r)'
                        /\ mounted'[r] =>
                               /\ recPos'[r] <= ctxCommitted'[r]
                               /\ ctxCommitted'[r] <= durablePos'[r]
                               /\ (steps'[r] = <<>> \/ ~Head(steps'[r]).ctxDone)
                                      => recPos'[r] = ctxCommitted'[r]
      BY DEF Q3_PositionCommitted
    <2>1. CASE r # q
      BY <1>a, <2>1 DEF IndInv, TypeOK, Q3_PositionCommitted, daemonVars, TotalLen
    <2>2. CASE r = q
      <3>1. A # <<>> /\ Head(A) = A[1]
        <4>1. A # <<>>
          BY <1>0, <1>2, EmptySeq
        <4> QED
          BY <1>2, <4>1, HeadSum
      <3>2. CASE steps[q] = <<>>
        <4>1. CommittedSum(steps[q]) = 0
          BY <3>2, SumEmpty
        <4> QED
          BY <1>a, <2>2, <4>1, <1>3 DEF IndInv, TypeOK, StepInv, Sizes, Q3_PositionCommitted, daemonVars, TotalLen
      <3>3. CASE steps[q] # <<>>
        <4>1. Len(steps[q]) >= 1 /\ A[1] = steps[q][1] /\ Head(steps[q]) = steps[q][1]
          BY <1>0, <1>2, <3>3, EmptySeq DEF Head
        <4> QED
          BY <1>a, <2>2, <3>1, <3>3, <4>1 DEF IndInv, TypeOK, Q3_PositionCommitted, daemonVars, TotalLen
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <2>1, <2>2
  <1>7. StepInv'
    <2> SUFFICES ASSUME NEW r \in Requests
                 PROVE  /\ (mounted'[r] => engineAlive' /\ rstate'[r] = "running")
                        /\ (~mounted'[r] => steps'[r] = <<>>)
                        /\ Len(steps'[r]) <= MaxInFlight
                        /\ (mounted'[r] => ctxCommitted'[r] = recPos'[r] + CommittedSum(steps'[r]))
                        /\ \A i, j \in 1..Len(steps'[r]) :
                               i < j /\ steps'[r][j].ctxDone => steps'[r][i].ctxDone
                        /\ \A i \in 1..Len(steps'[r]) :
                              /\ steps'[r][i].gen = engineGen'
                              /\ steps'[r][i].bound >= 1
                              /\ IF steps'[r][i].ctxDone
                                 THEN /\ steps'[r][i].ranks = Ranks
                                      /\ steps'[r][i].committed \in 1..steps'[r][i].bound
                                 ELSE steps'[r][i].committed = 0
      BY DEF StepInv
    <2>1. CASE r # q
      BY <1>a, <2>1 DEF IndInv, TypeOK, StepInv, Sizes, daemonVars
    <2>2. CASE r = q
      <3>1. steps'[q] = A
        BY <1>a, <1>0 DEF IndInv, TypeOK
      <3>2. \A i \in 1..Len(A) :
              A[i] = IF i = Len(steps[q]) + 1 THEN x ELSE steps[q][i]
        BY <1>0, <1>2
      <3>3. x.gen = engineGen /\ x.bound >= 1 /\ ~x.ctxDone /\ x.committed = 0
        BY DEF x, NewStep
      <3>4. StepsOf(A)
        <4>1. StepsOf(steps[q])
          BY QueueInv
        <4>2. \A i, j \in 1..Len(A) : i < j /\ A[j].ctxDone => A[i].ctxDone
          <5> SUFFICES ASSUME NEW i \in 1..Len(A), NEW j \in 1..Len(A), i < j, A[j].ctxDone
                       PROVE  A[i].ctxDone
            OBVIOUS
          <5>1. j \in 1..Len(steps[q]) /\ i \in 1..Len(steps[q])
            BY <1>0, <1>2, <3>2, <3>3
          <5> QED
            BY <1>2, <4>1, <5>1 DEF StepsOf
        <4>3. \A i \in 1..Len(A) :
                /\ A[i].gen = engineGen
                /\ A[i].bound >= 1
                /\ IF A[i].ctxDone
                   THEN /\ A[i].ranks = Ranks
                        /\ A[i].committed \in 1..A[i].bound
                   ELSE A[i].committed = 0
          <5> SUFFICES ASSUME NEW i \in 1..Len(A)
                       PROVE  /\ A[i].gen = engineGen
                              /\ A[i].bound >= 1
                              /\ IF A[i].ctxDone
                                 THEN /\ A[i].ranks = Ranks
                                      /\ A[i].committed \in 1..A[i].bound
                                 ELSE A[i].committed = 0
            OBVIOUS
          <5>1. CASE i = Len(steps[q]) + 1
            BY <1>2, <3>3, <5>1
          <5>2. CASE i # Len(steps[q]) + 1
            <6>1. i \in 1..Len(steps[q])
              BY <1>0, <1>2, <5>2
            <6> QED
              BY <1>2, <4>1, <6>1 DEF StepsOf
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <4>2, <4>3 DEF StepsOf
      <3>5. Len(A) <= MaxInFlight
        BY <1>0, <1>2, <1>a DEF Sizes
      <3>6. ctxCommitted'[q] = recPos'[q] + CommittedSum(A)
        BY <1>3, <1>a DEF IndInv, TypeOK, StepInv, daemonVars
      <3> QED
        BY <1>a, <2>2, <3>1, <3>4, <3>5, <3>6 DEF StepsOf, daemonVars
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7 DEF IndInv

LEMMA StepRankFinish ==
  ASSUME IndInv, NEW q \in Requests, NEW r \in Ranks, RankFinish(q, r)
  PROVE  IndInv'
  <1>0. /\ steps[q] \in Seq(StepRecs) /\ Len(steps[q]) \in Nat
        /\ \A i \in 1..Len(steps[q]) : steps[q][i] \in StepRecs
    BY QueueType
  <1>1. PICK i \in 1..Len(steps[q]) :
          /\ AwaitsRank(q, r, i)
          /\ steps' = [steps EXCEPT ![q][i].ranks = @ \cup {r}]
    BY DEF RankFinish
  <1> DEFINE y == [steps[q][i] EXCEPT !.ranks = @ \cup {r}]
             U == [steps[q] EXCEPT ![i] = y]
  <1>2. y \in StepRecs /\ y.ctxDone = steps[q][i].ctxDone /\ y.committed = steps[q][i].committed
        /\ y.gen = steps[q][i].gen /\ y.bound = steps[q][i].bound
    BY <1>0 DEF StepRecs
  <1>3. /\ U \in Seq(StepRecs) /\ Len(U) = Len(steps[q])
        /\ \A j \in 1..Len(steps[q]) : U[j] = IF j = i THEN y ELSE steps[q][j]
    BY <1>0, <1>2, ExceptSeq
  <1>4. steps' = [steps EXCEPT ![q] = U]
    BY <1>1 DEF IndInv, TypeOK
  <1>5. CommittedSum(U) = CommittedSum(steps[q])
    BY <1>0, <1>2, <1>3, SumExt
  <1>6. ~steps[q][i].ctxDone
    BY <1>1 DEF AwaitsRank
  <1>a. /\ engineAlive /\ mounted[q]
        /\ UNCHANGED <<daemonVars, engineAlive, engineGen, lossCount, mounted, ctxCommitted, preempts>>
    BY DEF RankFinish
  <1> HIDE DEF RankFinish, U, y
  <1>7. TypeOK'
    BY <1>3, <1>4, <1>a DEF IndInv, TypeOK, daemonVars
  <1>8. Q1_TokenFromCompletedStep' /\ Q4_ResumableAfterLoss' /\ RecordInv'
        /\ Q5_RunningMeetsNoStop'
    BY <1>a DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Q4_ResumableAfterLoss, RecordInv,
           Q5_RunningMeetsNoStop, daemonVars, TotalLen
  <1>9. Q3_PositionCommitted'
    <2> SUFFICES ASSUME NEW p \in Requests, rstate'[p] # "new"
                 PROVE  /\ recPos'[p] <= durablePos'[p]
                        /\ recPos'[p] <= TotalLen(p)'
                        /\ mounted'[p] =>
                               /\ recPos'[p] <= ctxCommitted'[p]
                               /\ ctxCommitted'[p] <= durablePos'[p]
                               /\ (steps'[p] = <<>> \/ ~Head(steps'[p]).ctxDone)
                                      => recPos'[p] = ctxCommitted'[p]
      BY DEF Q3_PositionCommitted
    <2>1. CASE p # q
      BY <1>4, <1>a, <2>1 DEF IndInv, TypeOK, Q3_PositionCommitted, daemonVars, TotalLen
    <2>2. CASE p = q
      <3>1. steps[q] # <<>> /\ U # <<>> /\ Head(U) = U[1] /\ Head(steps[q]) = steps[q][1]
            /\ 1 \in 1..Len(steps[q])
        BY <1>0, <1>3, EmptySeq DEF Head
      <3>2. U[1].ctxDone = steps[q][1].ctxDone
        BY <1>2, <1>3, <3>1
      <3> QED
        BY <1>4, <1>a, <2>2, <3>1, <3>2 DEF IndInv, TypeOK, Q3_PositionCommitted, daemonVars,
           TotalLen
    <2> QED
      BY <2>1, <2>2
  <1>10. StepInv'
    <2> SUFFICES ASSUME NEW p \in Requests
                 PROVE  /\ (mounted'[p] => engineAlive' /\ rstate'[p] = "running")
                        /\ (~mounted'[p] => steps'[p] = <<>>)
                        /\ Len(steps'[p]) <= MaxInFlight
                        /\ (mounted'[p] => ctxCommitted'[p] = recPos'[p] + CommittedSum(steps'[p]))
                        /\ \A a, c \in 1..Len(steps'[p]) :
                               a < c /\ steps'[p][c].ctxDone => steps'[p][a].ctxDone
                        /\ \A a \in 1..Len(steps'[p]) :
                              /\ steps'[p][a].gen = engineGen'
                              /\ steps'[p][a].bound >= 1
                              /\ IF steps'[p][a].ctxDone
                                 THEN /\ steps'[p][a].ranks = Ranks
                                      /\ steps'[p][a].committed \in 1..steps'[p][a].bound
                                 ELSE steps'[p][a].committed = 0
      BY DEF StepInv
    <2>1. CASE p # q
      BY <1>4, <1>a, <2>1 DEF IndInv, TypeOK, StepInv, Sizes, daemonVars
    <2>2. CASE p = q
      <3>1. steps'[q] = U
        BY <1>4, <1>0 DEF IndInv, TypeOK
      <3> QED
        BY <1>2, <1>3, <1>5, <1>6, <1>a, <2>2, <3>1 DEF IndInv, TypeOK, StepInv, Sizes, daemonVars
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>7, <1>8, <1>9, <1>10 DEF IndInv

LEMMA StepContextCommit ==
  ASSUME IndInv, NEW q \in Requests, NEW c \in 1..MaxBound, ContextCommit(q, c)
  PROVE  IndInv'
  <1>0. /\ steps[q] \in Seq(StepRecs) /\ Len(steps[q]) \in Nat
        /\ CommittedSum(steps[q]) \in Nat
        /\ \A i \in 1..Len(steps[q]) : steps[q][i] \in StepRecs
    BY QueueType
  <1>1. PICK i \in 1..Len(steps[q]) :
          /\ ~steps[q][i].ctxDone
          /\ \A j \in 1..(i - 1) : steps[q][j].ctxDone
          /\ steps[q][i].ranks = Ranks
          /\ c \in 1..steps[q][i].bound
          /\ steps' = [steps EXCEPT ![q][i].ctxDone = TRUE, ![q][i].committed = c]
    BY DEF ContextCommit
  <1> DEFINE y == [steps[q][i] EXCEPT !.ctxDone = TRUE, !.committed = c]
             U == [steps[q] EXCEPT ![i] = y]
  <1>2. /\ y \in StepRecs /\ y.ctxDone /\ y.committed = c
        /\ y.gen = steps[q][i].gen /\ y.bound = steps[q][i].bound /\ y.ranks = Ranks
    BY <1>0, <1>1 DEF StepRecs
  <1>3. /\ U \in Seq(StepRecs) /\ Len(U) = Len(steps[q])
        /\ \A j \in 1..Len(steps[q]) : U[j] = IF j = i THEN y ELSE steps[q][j]
    BY <1>0, <1>2, ExceptSeq
  <1>4. steps' = [steps EXCEPT ![q] = U]
    BY <1>1 DEF IndInv, TypeOK
  <1>5. steps[q][i].committed = 0
    BY <1>0, <1>1 DEF IndInv, TypeOK, StepInv, Sizes
  <1>6. CommittedSum(U) = CommittedSum(steps[q]) + c
    BY <1>0, <1>2, <1>3, <1>5, SumUpdate
  <1>a. /\ engineAlive /\ rstate[q] = "running" /\ mounted[q]
        /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = @ + c]
        /\ durablePos' = [durablePos EXCEPT ![q] = Max2(@, ctxCommitted[q] + c)]
        /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, recPos, tokenOrigin,
                       engineAlive, engineGen, lossCount, mounted, preempts>>
    BY DEF ContextCommit
  <1>b. /\ ctxCommitted[q] = recPos[q] + CommittedSum(steps[q])
        /\ ctxCommitted[q] \in Nat /\ durablePos[q] \in Nat /\ recPos[q] \in Nat
        /\ ctxCommitted[q] <= durablePos[q]
        /\ Max2(durablePos[q], ctxCommitted[q] + c) \in Nat
        /\ durablePos[q] <= Max2(durablePos[q], ctxCommitted[q] + c)
        /\ ctxCommitted[q] + c <= Max2(durablePos[q], ctxCommitted[q] + c)
    BY <1>a DEF IndInv, TypeOK, StepInv, Sizes, Q3_PositionCommitted, Max2
  <1> HIDE DEF ContextCommit, U, y
  <1>7. TypeOK'
    BY <1>3, <1>4, <1>a, <1>b DEF IndInv, TypeOK
  <1>8. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY <1>a DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop
  <1>9. Q4_ResumableAfterLoss'
    BY <1>a, <1>b DEF IndInv, TypeOK, Q4_ResumableAfterLoss, TotalLen
  <1>10. Q3_PositionCommitted'
    <2> SUFFICES ASSUME NEW p \in Requests, rstate'[p] # "new"
                 PROVE  /\ recPos'[p] <= durablePos'[p]
                        /\ recPos'[p] <= TotalLen(p)'
                        /\ mounted'[p] =>
                               /\ recPos'[p] <= ctxCommitted'[p]
                               /\ ctxCommitted'[p] <= durablePos'[p]
                               /\ (steps'[p] = <<>> \/ ~Head(steps'[p]).ctxDone)
                                      => recPos'[p] = ctxCommitted'[p]
      BY DEF Q3_PositionCommitted
    <2>1. CASE p # q
      BY <1>4, <1>a, <2>1 DEF IndInv, TypeOK, Q3_PositionCommitted, TotalLen
    <2>2. CASE p = q
      <3>1. U # <<>> /\ Head(U) = U[1] /\ 1 \in 1..Len(steps[q])
        BY <1>0, <1>3, EmptySeq DEF Head
      <3>2. U[1].ctxDone
        <4>1. CASE i = 1
          BY <1>2, <1>3, <3>1, <4>1
        <4>2. CASE i # 1
          BY <1>1, <1>3, <3>1, <4>2
        <4> QED
          BY <4>1, <4>2
      <3>3. steps'[q] = U
        BY <1>4 DEF IndInv, TypeOK
      <3> QED
        BY <1>0, <1>4, <1>a, <1>b, <2>2, <3>1, <3>2, <3>3 DEF IndInv, TypeOK, Q3_PositionCommitted,
           TotalLen
    <2> QED
      BY <2>1, <2>2
  <1>11. StepInv'
    <2> SUFFICES ASSUME NEW p \in Requests
                 PROVE  /\ (mounted'[p] => engineAlive' /\ rstate'[p] = "running")
                        /\ (~mounted'[p] => steps'[p] = <<>>)
                        /\ Len(steps'[p]) <= MaxInFlight
                        /\ (mounted'[p] => ctxCommitted'[p] = recPos'[p] + CommittedSum(steps'[p]))
                        /\ \A a, d \in 1..Len(steps'[p]) :
                               a < d /\ steps'[p][d].ctxDone => steps'[p][a].ctxDone
                        /\ \A a \in 1..Len(steps'[p]) :
                              /\ steps'[p][a].gen = engineGen'
                              /\ steps'[p][a].bound >= 1
                              /\ IF steps'[p][a].ctxDone
                                 THEN /\ steps'[p][a].ranks = Ranks
                                      /\ steps'[p][a].committed \in 1..steps'[p][a].bound
                                 ELSE steps'[p][a].committed = 0
      BY DEF StepInv
    <2>1. CASE p # q
      BY <1>4, <1>a, <2>1 DEF IndInv, TypeOK, StepInv, Sizes
    <2>2. CASE p = q
      <3>1. steps'[q] = U
        BY <1>4 DEF IndInv, TypeOK
      <3>2. \A a, d \in 1..Len(U) : a < d /\ U[d].ctxDone => U[a].ctxDone
        <4> SUFFICES ASSUME NEW a \in 1..Len(U), NEW d \in 1..Len(U), a < d, U[d].ctxDone
                     PROVE  U[a].ctxDone
          OBVIOUS
        <4>1. CASE a = i
          BY <1>2, <1>3, <4>1
        <4>2. CASE d = i
          BY <1>1, <1>3, <4>2
        <4>3. CASE a # i /\ d # i
          BY <1>3, <4>3 DEF IndInv, TypeOK, StepInv, Sizes
        <4> QED
          BY <4>1, <4>2, <4>3
      <3>3. \A a \in 1..Len(U) :
              /\ U[a].gen = engineGen
              /\ U[a].bound >= 1
              /\ IF U[a].ctxDone
                 THEN /\ U[a].ranks = Ranks
                      /\ U[a].committed \in 1..U[a].bound
                 ELSE U[a].committed = 0
        <4> SUFFICES ASSUME NEW a \in 1..Len(U)
                     PROVE  /\ U[a].gen = engineGen
                            /\ U[a].bound >= 1
                            /\ IF U[a].ctxDone
                               THEN /\ U[a].ranks = Ranks
                                    /\ U[a].committed \in 1..U[a].bound
                               ELSE U[a].committed = 0
          OBVIOUS
        <4>1. CASE a = i
          BY <1>1, <1>2, <1>3, <4>1 DEF IndInv, TypeOK, StepInv, Sizes
        <4>2. CASE a # i
          BY <1>3, <4>2 DEF IndInv, TypeOK, StepInv, Sizes
        <4> QED
          BY <4>1, <4>2
      <3>4. Len(U) <= MaxInFlight
        BY <1>3 DEF IndInv, TypeOK, StepInv, Sizes
      <3>5. ctxCommitted'[q] = recPos'[q] + CommittedSum(U)
        <4>1. ctxCommitted'[q] = ctxCommitted[q] + c /\ recPos'[q] = recPos[q]
          BY <1>a DEF IndInv, TypeOK
        <4>2. c \in Nat /\ CommittedSum(steps[q]) \in Nat
          BY <1>0, <1>1
        <4> QED
          BY <1>6, <1>b, <4>1, <4>2
      <3> QED
        BY <1>a, <2>2, <3>1, <3>2, <3>3, <3>4, <3>5
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>7, <1>8, <1>9, <1>10, <1>11 DEF IndInv

(***************************************************************************)
(* Record commits: tokens, a stop, the final step.                         *)
(***************************************************************************)

\* What a record commit of q knows about q's oldest step, its tokens and its provenance.
LEMMA RecordFacts ==
  ASSUME IndInv, NEW q \in Requests, rstate[q] = "running", mounted[q], RecordReady(q)
  PROVE  LET s0 == steps[q][1] IN
         /\ steps[q] # <<>> /\ Head(steps[q]) = s0 /\ s0.ctxDone /\ s0.ranks = Ranks
         /\ s0.committed \in Nat
         /\ NewRecPos(q) = recPos[q] + s0.committed
         /\ NewRecPos(q) \in Nat
         /\ Sampled(q) \in Nat
         /\ (Sampled(q) > 0 => Sampled(q) = NewRecPos(q) - TotalLen(q) + 1)
         /\ (Sampled(q) = 0 => NewRecPos(q) < TotalLen(q))
         /\ recTokens[q] \in Seq(Tokens) /\ tokenOrigin[q] \in Seq(OriginRecs)
         /\ Len(tokenOrigin[q]) = Len(recTokens[q])
         /\ recPos[q] \in Nat /\ durablePos[q] \in Nat /\ ctxCommitted[q] \in Nat
         /\ TotalLen(q) \in Nat
         /\ ctxCommitted[q] = NewRecPos(q) + CommittedSum(Tail(steps[q]))
         /\ CommittedSum(Tail(steps[q])) \in Nat
         /\ NewRecPos(q) <= ctxCommitted[q]
         /\ ctxCommitted[q] <= durablePos[q]
         /\ Tail(steps[q]) \in Seq(StepRecs)
         /\ Len(Tail(steps[q])) = Len(steps[q]) - 1
         /\ \A i \in 1..Len(Tail(steps[q])) : Tail(steps[q])[i] = steps[q][i + 1]
         /\ \A n \in Nat : Origins(q, n) \in Seq(OriginRecs) /\ Len(Origins(q, n)) = n
                           /\ \A i \in 1..n : Origins(q, n)[i] = MakeOrigin(TRUE, q, Ranks)
  <1> DEFINE s0 == steps[q][1]
  <1>0. /\ steps[q] \in Seq(StepRecs) /\ Len(steps[q]) \in Nat
        /\ CommittedSum(steps[q]) \in Nat
    BY QueueType
  <1>1. steps[q] # <<>> /\ Head(steps[q]).ctxDone
    BY DEF RecordReady
  <1>2. /\ Tail(steps[q]) \in Seq(StepRecs)
        /\ Len(Tail(steps[q])) = Len(steps[q]) - 1
        /\ \A i \in 1..Len(Tail(steps[q])) : Tail(steps[q])[i] = steps[q][i + 1]
        /\ CommittedSum(steps[q]) = s0.committed + CommittedSum(Tail(steps[q]))
        /\ s0 \in StepRecs /\ Head(steps[q]) = s0
        /\ s0.committed \in Nat /\ CommittedSum(Tail(steps[q])) \in Nat
    BY <1>0, <1>1, HeadSum
  <1>3. s0.ctxDone /\ s0.ranks = Ranks /\ 1 \in 1..Len(steps[q])
    BY <1>0, <1>1, <1>2, EmptySeq DEF IndInv, TypeOK, StepInv, Sizes
  <1>4. /\ recTokens[q] \in Seq(Tokens) /\ tokenOrigin[q] \in Seq(OriginRecs)
        /\ Len(tokenOrigin[q]) = Len(recTokens[q])
        /\ recPos[q] \in Nat /\ durablePos[q] \in Nat /\ ctxCommitted[q] \in Nat
        /\ prompt[q] \in Seq(Tokens)
        /\ ctxCommitted[q] = recPos[q] + CommittedSum(steps[q])
        /\ ctxCommitted[q] <= durablePos[q]
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, StepInv, Q3_PositionCommitted
  <1>5. TotalLen(q) \in Nat
    BY <1>4, LenProperties DEF TotalLen
  <1>6. NewRecPos(q) = recPos[q] + s0.committed
    BY <1>2, <1>3 DEF NewRecPos
  <1>7. Sampled(q) \in Nat
        /\ (Sampled(q) > 0 => Sampled(q) = NewRecPos(q) - TotalLen(q) + 1)
        /\ (Sampled(q) = 0 => NewRecPos(q) < TotalLen(q))
    BY <1>2, <1>4, <1>5, <1>6 DEF Sampled
  <1>9. \A n \in Nat : Origins(q, n) \in Seq(OriginRecs) /\ Len(Origins(q, n)) = n
                       /\ \A i \in 1..n : Origins(q, n)[i] = MakeOrigin(TRUE, q, Ranks)
    <2> SUFFICES ASSUME NEW n \in Nat
                 PROVE  Origins(q, n) \in Seq(OriginRecs) /\ Len(Origins(q, n)) = n
                        /\ \A i \in 1..n : Origins(q, n)[i] = MakeOrigin(TRUE, q, Ranks)
      OBVIOUS
    <2>1. MakeOrigin(TRUE, q, Ranks) \in OriginRecs
      BY DEF MakeOrigin, OriginRecs
    <2>2. Origins(q, n) \in [1..n -> OriginRecs]
          /\ \A i \in 1..n : Origins(q, n)[i] = MakeOrigin(TRUE, q, Ranks)
      BY <1>2, <1>3, <2>1 DEF Origins
    <2> QED
      BY <2>2, FcnSeqType
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>9

LEMMA StepRecordCommitTokens ==
  ASSUME IndInv, NEW q \in Requests, NEW toks \in [1..Sampled(q) -> Tokens],
         RecordCommitTokens(q, toks)
  PROVE  IndInv'
  <1> DEFINE s0 == steps[q][1]
             n == Len(toks)
             T == recTokens[q] \o toks
             O == tokenOrigin[q] \o Origins(q, n)
             R == Tail(steps[q])
  <1>a. /\ engineAlive /\ rstate[q] = "running" /\ mounted[q] /\ RecordReady(q)
        /\ \A j \in 1..Len(toks) : ~Meets(q, toks, j)
        /\ recPos' = [recPos EXCEPT ![q] = NewRecPos(q)]
        /\ recTokens' = [recTokens EXCEPT ![q] = T]
        /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = O]
        /\ steps' = [steps EXCEPT ![q] = R]
        /\ UNCHANGED <<rstate, prompt, seed, stopOf, durablePos,
                       engineAlive, engineGen, lossCount, mounted, ctxCommitted, preempts>>
    BY DEF RecordCommitTokens
  <1>f. /\ steps[q] # <<>> /\ s0.ctxDone /\ s0.ranks = Ranks /\ s0.committed \in Nat
        /\ NewRecPos(q) = recPos[q] + s0.committed
        /\ Sampled(q) \in Nat
        /\ (Sampled(q) > 0 => Sampled(q) = NewRecPos(q) - TotalLen(q) + 1)
        /\ (Sampled(q) = 0 => NewRecPos(q) < TotalLen(q))
        /\ toks \in Seq(Tokens) /\ n = Sampled(q)
        /\ recTokens[q] \in Seq(Tokens) /\ tokenOrigin[q] \in Seq(OriginRecs)
        /\ Len(tokenOrigin[q]) = Len(recTokens[q])
        /\ recPos[q] \in Nat /\ durablePos[q] \in Nat /\ ctxCommitted[q] \in Nat
        /\ TotalLen(q) \in Nat
        /\ ctxCommitted[q] = NewRecPos(q) + CommittedSum(R)
        /\ CommittedSum(R) \in Nat
        /\ NewRecPos(q) <= ctxCommitted[q]
        /\ ctxCommitted[q] <= durablePos[q]
        /\ R \in Seq(StepRecs) /\ Len(R) = Len(steps[q]) - 1
        /\ \A i \in 1..Len(R) : R[i] = steps[q][i + 1]
        /\ Origins(q, n) \in Seq(OriginRecs) /\ Len(Origins(q, n)) = n
        /\ \A i \in 1..n : Origins(q, n)[i] = MakeOrigin(TRUE, q, Ranks)
    <2>1. Sampled(q) \in Nat
      BY <1>a, RecordFacts
    <2>2. toks \in Seq(Tokens) /\ Len(toks) = Sampled(q)
      BY <2>1, FcnSeqType
    <2> QED
      BY <1>a, <2>1, <2>2, RecordFacts
  <1>g. /\ T \in Seq(Tokens) /\ Len(T) = Len(recTokens[q]) + n
        /\ \A i \in 1..Len(recTokens[q]) + n :
              T[i] = IF i <= Len(recTokens[q]) THEN recTokens[q][i] ELSE toks[i - Len(recTokens[q])]
        /\ O \in Seq(OriginRecs) /\ Len(O) = Len(tokenOrigin[q]) + n
        /\ \A i \in 1..Len(tokenOrigin[q]) + n :
              O[i] = IF i <= Len(tokenOrigin[q]) THEN tokenOrigin[q][i]
                     ELSE Origins(q, n)[i - Len(tokenOrigin[q])]
        /\ Len(recTokens[q]) \in Nat
    BY <1>f, ConcatProperties, LenProperties
  <1>h. NewRecPos(q) <= Len(prompt[q]) + Len(T)
    <2>1. Len(prompt[q]) \in Nat /\ TotalLen(q) = Len(prompt[q]) + Len(recTokens[q])
      BY LenProperties DEF IndInv, TypeOK, TotalLen
    <2>2. CASE Sampled(q) = 0
      BY <1>f, <1>g, <2>1, <2>2
    <2>3. CASE Sampled(q) # 0
      BY <1>f, <1>g, <2>1, <2>3
    <2> QED
      BY <2>2, <2>3
  <1> HIDE DEF RecordCommitTokens, T, O, R, n
  <1>1. TypeOK'
    BY <1>a, <1>f, <1>g DEF IndInv, TypeOK
  <1>2. Q1_TokenFromCompletedStep'
    <2> SUFFICES ASSUME NEW p \in Requests
                 PROVE  /\ Len(tokenOrigin'[p]) = Len(recTokens'[p])
                        /\ \A i \in 1..Len(tokenOrigin'[p]) :
                               /\ tokenOrigin'[p][i].fromLaunch
                               /\ tokenOrigin'[p][i].req = p
                               /\ tokenOrigin'[p][i].ranks = Ranks
      BY DEF Q1_TokenFromCompletedStep
    <2>1. CASE p = q
      <3>1. tokenOrigin'[q] = O /\ recTokens'[q] = T
        BY <1>a DEF IndInv, TypeOK
      <3>2. ASSUME NEW i \in 1..Len(O)
            PROVE  O[i].fromLaunch /\ O[i].req = q /\ O[i].ranks = Ranks
        <4>1. CASE i <= Len(tokenOrigin[q])
          BY <1>f, <1>g, <4>1 DEF IndInv, TypeOK, Q1_TokenFromCompletedStep
        <4>2. CASE ~(i <= Len(tokenOrigin[q]))
          <5>1. i - Len(tokenOrigin[q]) \in 1..n
            BY <1>f, <1>g, <4>2
          <5> QED
            BY <1>f, <1>g, <4>2, <5>1 DEF MakeOrigin
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>f, <1>g, <2>1, <3>1, <3>2
    <2>2. CASE p # q
      BY <1>a, <2>2 DEF IndInv, TypeOK, Q1_TokenFromCompletedStep
    <2> QED
      BY <2>1, <2>2
  <1>3. Q3_PositionCommitted' /\ Q4_ResumableAfterLoss'
    <2> SUFFICES ASSUME NEW p \in Requests
                 PROVE  /\ rstate'[p] # "new" =>
                              /\ recPos'[p] <= durablePos'[p]
                              /\ recPos'[p] <= TotalLen(p)'
                              /\ mounted'[p] =>
                                     /\ recPos'[p] <= ctxCommitted'[p]
                                     /\ ctxCommitted'[p] <= durablePos'[p]
                                     /\ (steps'[p] = <<>> \/ ~Head(steps'[p]).ctxDone)
                                            => recPos'[p] = ctxCommitted'[p]
                        /\ rstate'[p] = "running" =>
                              /\ Len(prompt'[p]) = PromptLen[p]
                              /\ seed'[p] \in Seeds
                              /\ recPos'[p] <= TotalLen(p)'
                              /\ recPos'[p] <= durablePos'[p]
                              /\ (~engineAlive' => ~mounted'[p] /\ steps'[p] = <<>>)
      BY DEF Q3_PositionCommitted, Q4_ResumableAfterLoss
    <2>1. CASE p # q
      BY <1>a, <2>1 DEF IndInv, TypeOK, Q3_PositionCommitted, Q4_ResumableAfterLoss, TotalLen
    <2>2. CASE p = q
      <3>1. recPos'[q] = NewRecPos(q) /\ steps'[q] = R /\ TotalLen(q)' = Len(prompt[q]) + Len(T)
        BY <1>a DEF IndInv, TypeOK, TotalLen
      <3>2. (R = <<>> \/ ~Head(R).ctxDone) => CommittedSum(R) = 0
        <4> SUFFICES ASSUME R = <<>> \/ ~Head(R).ctxDone PROVE CommittedSum(R) = 0
          OBVIOUS
        <4>0. StepsOf(R)
          BY <1>f, QueueInv, QueueType, TailInv DEF R
        <4>1. \A i, j \in 1..Len(R) : i < j /\ R[j].ctxDone => R[i].ctxDone
          BY <4>0 DEF StepsOf
        <4>2. \A i \in 1..Len(R) : ~R[i].ctxDone => R[i].committed = 0
          BY <4>0 DEF StepsOf
        <4>3. R = <<>> \/ ~R[1].ctxDone
          BY <1>f, EmptySeq DEF Head
        <4> QED
          BY <1>f, <4>1, <4>2, <4>3, FifoZero
      <3> QED
        BY <1>a, <1>f, <1>h, <2>2, <3>1, <3>2 DEF IndInv, TypeOK, Q4_ResumableAfterLoss, RecordInv
    <2> QED
      BY <2>1, <2>2
  <1>4. StepInv'
    <2> SUFFICES ASSUME NEW p \in Requests
                 PROVE  /\ (mounted'[p] => engineAlive' /\ rstate'[p] = "running")
                        /\ (~mounted'[p] => steps'[p] = <<>>)
                        /\ Len(steps'[p]) <= MaxInFlight
                        /\ (mounted'[p] => ctxCommitted'[p] = recPos'[p] + CommittedSum(steps'[p]))
                        /\ \A a, d \in 1..Len(steps'[p]) :
                               a < d /\ steps'[p][d].ctxDone => steps'[p][a].ctxDone
                        /\ \A a \in 1..Len(steps'[p]) :
                              /\ steps'[p][a].gen = engineGen'
                              /\ steps'[p][a].bound >= 1
                              /\ IF steps'[p][a].ctxDone
                                 THEN /\ steps'[p][a].ranks = Ranks
                                      /\ steps'[p][a].committed \in 1..steps'[p][a].bound
                                 ELSE steps'[p][a].committed = 0
      BY DEF StepInv
    <2>1. CASE p # q
      BY <1>a, <2>1 DEF IndInv, TypeOK, StepInv, Sizes
    <2>2. CASE p = q
      <3>1. recPos'[q] = NewRecPos(q) /\ steps'[q] = R
        BY <1>a DEF IndInv, TypeOK
      <3>0. StepsOf(R)
        BY <1>f, QueueInv, QueueType, TailInv DEF R
      <3>2. \A a, d \in 1..Len(R) : a < d /\ R[d].ctxDone => R[a].ctxDone
        BY <3>0 DEF StepsOf
      <3>3. \A a \in 1..Len(R) :
              /\ R[a].gen = engineGen
              /\ R[a].bound >= 1
              /\ IF R[a].ctxDone
                 THEN /\ R[a].ranks = Ranks
                      /\ R[a].committed \in 1..R[a].bound
                 ELSE R[a].committed = 0
        BY <3>0 DEF StepsOf
      <3> QED
        BY <1>a, <1>f, <2>2, <3>1, <3>2, <3>3 DEF IndInv, TypeOK, StepInv, Sizes
    <2> QED
      BY <2>1, <2>2
  <1>5. RecordInv'
    BY <1>a DEF IndInv, TypeOK, RecordInv
  <1>6. Q5_RunningMeetsNoStop'
    <2> SUFFICES ASSUME NEW p \in Requests, rstate'[p] = "running",
                        NEW i \in 1..Len(recTokens'[p])
                 PROVE  ~StopAt(stopOf'[p], recTokens'[p], i)
      BY DEF Q5_RunningMeetsNoStop
    <2>1. CASE p = q
      <3>1. recTokens'[q] = T /\ stopOf'[q] = stopOf[q]
        BY <1>a DEF IndInv, TypeOK
      <3>2. CASE i <= Len(recTokens[q])
        <4>1. T[i] = recTokens[q][i]
          BY <1>g, <3>1, <3>2, <2>1
        <4>2. ~StopAt(stopOf[q], recTokens[q], i)
          BY <1>a, <1>g, <3>2 DEF IndInv, TypeOK, Q5_RunningMeetsNoStop
        <4> QED
          BY <2>1, <3>1, <4>1, <4>2 DEF StopAt
      <3>3. CASE ~(i <= Len(recTokens[q]))
        <4> DEFINE j == i - Len(recTokens[q])
        <4>1. j \in 1..Len(toks) /\ T[i] = toks[j] /\ i = Len(recTokens[q]) + j
          BY <1>f, <1>g, <3>1, <3>3, <2>1 DEF n
        <4>2. ~Meets(q, toks, j)
          BY <1>a, <4>1
        <4> QED
          BY <2>1, <3>1, <4>1, <4>2 DEF StopAt, Meets
      <3> QED
        BY <3>2, <3>3
    <2>2. CASE p # q
      BY <1>a, <2>2 DEF IndInv, TypeOK, Q5_RunningMeetsNoStop
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepRecordStop ==
  ASSUME IndInv, NEW q \in Requests, NEW toks \in [1..Sampled(q) -> Tokens],
         NEW j \in 1..Len(toks), RecordStop(q, toks, j)
  PROVE  IndInv'
  <1> DEFINE K == SubSeq(toks, 1, j)
             T == recTokens[q] \o K
             O == tokenOrigin[q] \o Origins(q, j)
  <1>a. /\ engineAlive /\ rstate[q] = "running" /\ mounted[q] /\ RecordReady(q)
        /\ recPos' = [recPos EXCEPT ![q] = TotalLen(q) + j - 1]
        /\ recTokens' = [recTokens EXCEPT ![q] = T]
        /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = O]
        /\ rstate' = [rstate EXCEPT ![q] = "done"]
        /\ mounted' = [mounted EXCEPT ![q] = FALSE]
        /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = 0]
        /\ steps' = [steps EXCEPT ![q] = <<>>]
        /\ UNCHANGED <<prompt, seed, stopOf, durablePos, engineAlive, engineGen, lossCount, preempts>>
    BY DEF RecordStop
  <1>f. /\ Sampled(q) \in Nat /\ NewRecPos(q) \in Nat
        /\ (Sampled(q) > 0 => Sampled(q) = NewRecPos(q) - TotalLen(q) + 1)
        /\ toks \in Seq(Tokens) /\ Len(toks) = Sampled(q)
        /\ recTokens[q] \in Seq(Tokens) /\ tokenOrigin[q] \in Seq(OriginRecs)
        /\ Len(tokenOrigin[q]) = Len(recTokens[q])
        /\ recPos[q] \in Nat /\ durablePos[q] \in Nat /\ ctxCommitted[q] \in Nat
        /\ TotalLen(q) \in Nat
        /\ NewRecPos(q) <= ctxCommitted[q]
        /\ ctxCommitted[q] <= durablePos[q]
        /\ Origins(q, j) \in Seq(OriginRecs) /\ Len(Origins(q, j)) = j
        /\ \A i \in 1..j : Origins(q, j)[i] = MakeOrigin(TRUE, q, Ranks)
    <2>1. Sampled(q) \in Nat
      BY <1>a, RecordFacts
    <2>2. toks \in Seq(Tokens) /\ Len(toks) = Sampled(q)
      BY <2>1, FcnSeqType
    <2> QED
      BY <1>a, <2>1, <2>2, RecordFacts
  <1>k. K \in Seq(Tokens) /\ Len(K) = j
    BY <1>f, SubSeqProperties
  <1>g. /\ T \in Seq(Tokens) /\ Len(T) = Len(recTokens[q]) + j
        /\ O \in Seq(OriginRecs) /\ Len(O) = Len(tokenOrigin[q]) + j
        /\ \A i \in 1..Len(tokenOrigin[q]) + j :
              O[i] = IF i <= Len(tokenOrigin[q]) THEN tokenOrigin[q][i]
                     ELSE Origins(q, j)[i - Len(tokenOrigin[q])]
        /\ Len(recTokens[q]) \in Nat
    BY <1>f, <1>k, ConcatProperties, LenProperties
  <1>h. /\ TotalLen(q) + j - 1 <= durablePos[q]
        /\ TotalLen(q) + j - 1 <= Len(prompt[q]) + Len(T)
        /\ TotalLen(q) + j - 1 \in Nat
    <2>1. Len(prompt[q]) \in Nat /\ TotalLen(q) = Len(prompt[q]) + Len(recTokens[q])
      BY LenProperties DEF IndInv, TypeOK, TotalLen
    <2>2. j \in 1..Sampled(q) /\ Sampled(q) > 0
      BY <1>f
    <2>3. TotalLen(q) + j - 1 <= NewRecPos(q)
      BY <1>f, <2>1, <2>2
    <2> QED
      BY <1>f, <1>g, <2>1, <2>2, <2>3
  <1> HIDE DEF RecordStop, T, O, K
  <1>1. TypeOK'
    BY <1>a, <1>f, <1>g, <1>h, EmptySeq DEF IndInv, TypeOK, ReqStates
  <1>2. Q1_TokenFromCompletedStep'
    <2> SUFFICES ASSUME NEW p \in Requests
                 PROVE  /\ Len(tokenOrigin'[p]) = Len(recTokens'[p])
                        /\ \A i \in 1..Len(tokenOrigin'[p]) :
                               /\ tokenOrigin'[p][i].fromLaunch
                               /\ tokenOrigin'[p][i].req = p
                               /\ tokenOrigin'[p][i].ranks = Ranks
      BY DEF Q1_TokenFromCompletedStep
    <2>1. CASE p = q
      <3>1. tokenOrigin'[q] = O /\ recTokens'[q] = T
        BY <1>a DEF IndInv, TypeOK
      <3>2. ASSUME NEW i \in 1..Len(O)
            PROVE  O[i].fromLaunch /\ O[i].req = q /\ O[i].ranks = Ranks
        <4>1. CASE i <= Len(tokenOrigin[q])
          BY <1>f, <1>g, <4>1 DEF IndInv, TypeOK, Q1_TokenFromCompletedStep
        <4>2. CASE ~(i <= Len(tokenOrigin[q]))
          <5>1. i - Len(tokenOrigin[q]) \in 1..j
            BY <1>f, <1>g, <4>2
          <5> QED
            BY <1>f, <1>g, <4>2, <5>1 DEF MakeOrigin
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>f, <1>g, <2>1, <3>1, <3>2
    <2>2. CASE p # q
      BY <1>a, <2>2 DEF IndInv, TypeOK, Q1_TokenFromCompletedStep
    <2> QED
      BY <2>1, <2>2
  <1>3. Q3_PositionCommitted'
    BY <1>a, <1>h DEF IndInv, TypeOK, Q3_PositionCommitted, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY <1>a DEF IndInv, TypeOK, Q4_ResumableAfterLoss, TotalLen
  <1>5. StepInv'
    BY <1>a, EmptySeq DEF IndInv, TypeOK, StepInv, Sizes
  <1>6. RecordInv' /\ Q5_RunningMeetsNoStop'
    BY <1>a DEF IndInv, TypeOK, RecordInv, Q5_RunningMeetsNoStop
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepRecordFinish ==
  ASSUME IndInv, NEW q \in Requests, RecordFinish(q)
  PROVE  IndInv'
  <1>f. NewRecPos(q) <= ctxCommitted[q] /\ ctxCommitted[q] <= durablePos[q]
        /\ NewRecPos(q) \in Nat
    <2>1. rstate[q] = "running" /\ mounted[q] /\ RecordReady(q)
      BY DEF RecordFinish
    <2> QED
      BY <2>1, RecordFacts
  <1>1. TypeOK'
    BY <1>f, EmptySeq DEF IndInv, TypeOK, RecordFinish, ReqStates
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, RecordFinish
  <1>3. Q3_PositionCommitted'
    BY <1>f DEF IndInv, TypeOK, Q3_PositionCommitted, RecordFinish, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY DEF IndInv, TypeOK, Q4_ResumableAfterLoss, RecordFinish, TotalLen
  <1>5. StepInv'
    BY EmptySeq DEF IndInv, TypeOK, StepInv, Sizes, RecordFinish
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

(***************************************************************************)
(* Discard, forgetting, preemption, losses and recovery.                   *)
(***************************************************************************)

LEMMA StepDiscard ==
  ASSUME IndInv, NEW q \in Requests, Discard(q)
  PROVE  IndInv'
  <1>0. <<>> \in Seq(StepRecs) /\ Len(<<>>) = 0
    BY EmptySeq
  <1>1. TypeOK'
    BY <1>0 DEF IndInv, TypeOK, Discard, ReqStates
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, Discard
  <1>3. Q3_PositionCommitted'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, Discard, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY DEF IndInv, TypeOK, Q4_ResumableAfterLoss, Discard, TotalLen
  <1>5. StepInv'
    BY <1>0 DEF IndInv, TypeOK, StepInv, Sizes, Discard, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepForget ==
  ASSUME IndInv, NEW q \in Requests, Forget(q)
  PROVE  IndInv'
  <1>0. NoStop \in StopRecs /\ <<>> \in Seq(StepRecs) /\ Len(<<>>) = 0
        /\ <<>> \in Seq(Tokens) /\ <<>> \in Seq(OriginRecs)
    BY EmptySeq DEF NoStop, StopRecs
  <1>1. TypeOK'
    BY <1>0 DEF IndInv, TypeOK, Forget, ReqStates
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, Forget
  <1>3. Q3_PositionCommitted'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, Forget, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY DEF IndInv, TypeOK, Q4_ResumableAfterLoss, Forget, TotalLen
  <1>5. StepInv'
    BY <1>0 DEF IndInv, TypeOK, StepInv, Sizes, Forget, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepPreempt ==
  ASSUME IndInv, NEW q \in Requests, Preempt(q)
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, Preempt
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, Preempt
  <1>3. Q3_PositionCommitted'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, Preempt, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY DEF IndInv, TypeOK, Q4_ResumableAfterLoss, Preempt, TotalLen
  <1>5. StepInv'
    BY DEF IndInv, TypeOK, StepInv, Sizes, Preempt, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepLose ==
  ASSUME IndInv, NEW q \in Requests, Lose(q)
  PROVE  IndInv'
  <1>0. "LoseDropsBlocks" \notin Hazards /\ <<>> \in Seq(StepRecs) /\ Len(<<>>) = 0
    BY EmptySeq
  <1>a. /\ lossCount' = lossCount + 1
        /\ mounted' = [mounted EXCEPT ![q] = FALSE]
        /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = 0]
        /\ steps' = [steps EXCEPT ![q] = <<>>]
        /\ durablePos' = durablePos
        /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, recPos, tokenOrigin,
                       engineAlive, engineGen, preempts>>
        /\ engineAlive /\ rstate[q] = "running" /\ mounted[q]
    BY <1>0 DEF Lose
  <1> HIDE DEF Lose
  <1>1. TypeOK'
    BY <1>0, <1>a DEF IndInv, TypeOK, ReqStates
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY <1>a DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop
  <1>3. Q3_PositionCommitted'
    BY <1>a DEF IndInv, TypeOK, Q3_PositionCommitted, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY <1>a DEF IndInv, TypeOK, Q4_ResumableAfterLoss, TotalLen
  <1>5. StepInv'
    BY <1>0, <1>a DEF IndInv, TypeOK, StepInv, Sizes, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepLoseEngine ==
  ASSUME IndInv, LoseEngine
  PROVE  IndInv'
  <1>0. <<>> \in Seq(StepRecs) /\ Len(<<>>) = 0
    BY EmptySeq
  <1>a. /\ engineAlive /\ engineAlive' = FALSE /\ lossCount' = lossCount + 1
        /\ mounted' = [q \in Requests |-> FALSE]
        /\ ctxCommitted' = [q \in Requests |-> 0]
        /\ steps' = [q \in Requests |-> <<>>]
        /\ UNCHANGED daemonVars
        /\ UNCHANGED <<engineGen, preempts>>
    BY DEF LoseEngine
  <1> HIDE DEF LoseEngine
  <1>1. TypeOK'
    BY <1>0, <1>a DEF IndInv, TypeOK, daemonVars
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY <1>a DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, daemonVars
  <1>3. Q3_PositionCommitted'
    BY <1>a DEF IndInv, TypeOK, Q3_PositionCommitted, daemonVars, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY <1>a DEF IndInv, TypeOK, Q4_ResumableAfterLoss, daemonVars, TotalLen
  <1>5. StepInv'
    BY <1>0, <1>a DEF IndInv, TypeOK, StepInv, Sizes, daemonVars
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepRestartEngine ==
  ASSUME IndInv, RestartEngine
  PROVE  IndInv'
  <1>0. \A q \in Requests : steps[q] = <<>> /\ ~mounted[q]
    BY DEF IndInv, TypeOK, StepInv, Sizes, RestartEngine
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, RestartEngine, daemonVars
  <1>2. Q1_TokenFromCompletedStep' /\ Q3_PositionCommitted' /\ Q4_ResumableAfterLoss' /\ RecordInv'
        /\ Q5_RunningMeetsNoStop'
    BY <1>0 DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Q3_PositionCommitted, Q4_ResumableAfterLoss,
           RecordInv, Q5_RunningMeetsNoStop, RestartEngine, daemonVars, TotalLen
  <1>3. StepInv'
    BY <1>0, EmptySeq DEF IndInv, TypeOK, StepInv, Sizes, RestartEngine, daemonVars
  <1> QED
    BY <1>1, <1>2, <1>3 DEF IndInv

LEMMA StepHazards ==
  ASSUME IndInv,
         (\E q \in Requests, tok \in Tokens : HazardUnlaunchedToken(q, tok))
         \/ (\E q, q2 \in Requests, tok \in Tokens : HazardWrongRequestToken(q, q2, tok))
         \/ (\E q \in Requests : HazardOverwriteToken(q))
  PROVE  IndInv'
  BY DEF HazardUnlaunchedToken, HazardWrongRequestToken, HazardOverwriteToken

THEOREM Step == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
    OBVIOUS
  <1>1. CASE \E q \in Requests : \E pSeq \in [1..PromptLen[q] -> Tokens], s \in Seeds, st \in StopChoices :
               Admit(q, pSeq, s, st)
    BY <1>1, StepAdmit
  <1>2. CASE \E q \in Requests : Mount(q)
    BY <1>2, StepMount
  <1>3. CASE \E q \in Requests : \E b \in 1..MaxBound : Launch(q, b)
    BY <1>3, StepLaunch
  <1>4. CASE \E q \in Requests, r \in Ranks : RankFinish(q, r)
    BY <1>4, StepRankFinish
  <1>5. CASE \E q \in Requests : \E c \in 1..MaxBound : ContextCommit(q, c)
    BY <1>5, StepContextCommit
  <1>6. CASE \E q \in Requests : \E k \in 0..MaxBound : \E toks \in [1..k -> Tokens] :
               RecordCommitTokens(q, toks)
    <2> PICK q \in Requests : \E k \in 0..MaxBound : \E toks \in [1..k -> Tokens] :
               RecordCommitTokens(q, toks)
      BY <1>6
    <2> PICK k \in 0..MaxBound : \E toks \in [1..k -> Tokens] : RecordCommitTokens(q, toks)
      OBVIOUS
    <2> PICK toks \in [1..k -> Tokens] : RecordCommitTokens(q, toks)
      OBVIOUS
    <2>1. toks \in [1..Sampled(q) -> Tokens]
      BY DEF RecordCommitTokens
    <2> QED
      BY <2>1, StepRecordCommitTokens
  <1>7. CASE \E q \in Requests : \E k \in 1..MaxBound : \E toks \in [1..k -> Tokens] : \E j \in 1..k :
               RecordStop(q, toks, j)
    <2> PICK q \in Requests : \E k \in 1..MaxBound : \E toks \in [1..k -> Tokens] : \E j \in 1..k :
               RecordStop(q, toks, j)
      BY <1>7
    <2> PICK k \in 1..MaxBound : \E toks \in [1..k -> Tokens] : \E j \in 1..k : RecordStop(q, toks, j)
      OBVIOUS
    <2> PICK toks \in [1..k -> Tokens] : \E j \in 1..k : RecordStop(q, toks, j)
      OBVIOUS
    <2> PICK j \in 1..k : RecordStop(q, toks, j)
      OBVIOUS
    <2>1. toks \in [1..Sampled(q) -> Tokens] /\ j \in 1..Len(toks)
      BY DEF RecordStop
    <2> QED
      BY <2>1, StepRecordStop
  <1>8. CASE \E q \in Requests : RecordFinish(q)
    BY <1>8, StepRecordFinish
  <1>9. CASE LoseEngine \/ RestartEngine
    BY <1>9, StepLoseEngine, StepRestartEngine
  <1>10. CASE (\E q \in Requests, tok \in Tokens : HazardUnlaunchedToken(q, tok))
              \/ (\E q, q2 \in Requests, tok \in Tokens : HazardWrongRequestToken(q, q2, tok))
              \/ (\E q \in Requests : HazardOverwriteToken(q))
    BY <1>10, StepHazards
  <1>11. CASE UNCHANGED vars
    BY <1>11, Stutter
  <1>12. CASE \E q \in Requests : \E n \in 1..(PromptLen[q] + MaxGen) : Mapped(q, n)
    BY <1>12, StepMapped
  <1>13. CASE \E q \in Requests : Discard(q)
    BY <1>13, StepDiscard
  <1>14. CASE \E q \in Requests : Forget(q)
    BY <1>14, StepForget
  <1>15. CASE \E q \in Requests : Preempt(q)
    BY <1>15, StepPreempt
  <1>16. CASE \E q \in Requests : Lose(q)
    BY <1>16, StepLose
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14,
       <1>15, <1>16
    DEF Next

THEOREM Invariant == Spec => []IndInv
  BY InitInv, Step, PTL DEF Spec

THEOREM Safe == Spec => []Safety
  BY Invariant, InvSafe, PTL

(***************************************************************************)
(* Q2: Committed tokens are append-only while a record exists.             *)
(***************************************************************************)

\* A record commit appends a token sequence to q's committed tokens.
LEMMA ConcatPrefix ==
  ASSUME NEW s \in Seq(Tokens), NEW t \in Seq(Tokens)
  PROVE  /\ Len(s) <= Len(s \o t)
         /\ \A i \in 1..Len(s) : (s \o t)[i] = s[i]
  BY ConcatProperties, LenProperties

LEMMA NextAppendOnly ==
  ASSUME IndInv, [Next]_vars
  PROVE  AppendOnlyAction
  <1>1. CASE \/ \E q \in Requests : \E k \in 0..MaxBound : \E toks \in [1..k -> Tokens] :
                  RecordCommitTokens(q, toks)
             \/ \E q \in Requests : \E k \in 1..MaxBound : \E toks \in [1..k -> Tokens] : \E j \in 1..k :
                  RecordStop(q, toks, j)
    <2> PICK q \in Requests, k \in 0..MaxBound :
               \E toks \in [1..k -> Tokens] :
                  \/ RecordCommitTokens(q, toks)
                  \/ \E j \in 1..Len(toks) : RecordStop(q, toks, j)
      <3>1. \A kk \in Nat : \A tt \in [1..kk -> Tokens] : Len(tt) = kk
        BY FcnSeqType
      <3> QED
        BY <1>1, <3>1
    <2> PICK toks \in [1..k -> Tokens] :
               \/ RecordCommitTokens(q, toks)
               \/ \E j \in 1..Len(toks) : RecordStop(q, toks, j)
      OBVIOUS
    <2>0. Sampled(q) \in Nat /\ recTokens[q] \in Seq(Tokens) /\ toks \in [1..Sampled(q) -> Tokens]
      <3>1. rstate[q] = "running" /\ mounted[q] /\ RecordReady(q) /\ toks \in [1..Sampled(q) -> Tokens]
        BY DEF RecordCommitTokens, RecordStop
      <3> QED
        BY <3>1, RecordFacts
    <2>1. toks \in Seq(Tokens) /\ Len(toks) = Sampled(q)
      BY <2>0, FcnSeqType
    <2>2. CASE RecordCommitTokens(q, toks)
      <3>1. recTokens' = [recTokens EXCEPT ![q] = recTokens[q] \o toks]
        BY <2>2 DEF RecordCommitTokens
      <3>2. Len(recTokens[q]) <= Len(recTokens[q] \o toks)
            /\ \A i \in 1..Len(recTokens[q]) : (recTokens[q] \o toks)[i] = recTokens[q][i]
        BY <2>0, <2>1, ConcatPrefix
      <3> QED
        BY <2>2, <3>1, <3>2 DEF IndInv, TypeOK, RecordCommitTokens, AppendOnlyAction
    <2>3. CASE \E j \in 1..Len(toks) : RecordStop(q, toks, j)
      <3> PICK j \in 1..Len(toks) : RecordStop(q, toks, j)
        BY <2>3
      <3>1. recTokens' = [recTokens EXCEPT ![q] = recTokens[q] \o SubSeq(toks, 1, j)]
        BY DEF RecordStop
      <3>2. SubSeq(toks, 1, j) \in Seq(Tokens)
        BY <2>1, SubSeqProperties
      <3>3. Len(recTokens[q]) <= Len(recTokens[q] \o SubSeq(toks, 1, j))
            /\ \A i \in 1..Len(recTokens[q]) :
                  (recTokens[q] \o SubSeq(toks, 1, j))[i] = recTokens[q][i]
        BY <2>0, <3>2, ConcatPrefix
      <3> QED
        BY <3>1, <3>3 DEF IndInv, TypeOK, RecordStop, AppendOnlyAction
    <2> QED
      BY <2>2, <2>3
  <1>2. CASE (\E q \in Requests : \E pSeq \in [1..PromptLen[q] -> Tokens], s \in Seeds, st \in StopChoices :
                Admit(q, pSeq, s, st))
             \/ (\E q \in Requests : Mount(q))
             \/ (\E q \in Requests : \E n \in 1..(PromptLen[q] + MaxGen) : Mapped(q, n))
             \/ (\E q \in Requests : \E b \in 1..MaxBound : Launch(q, b))
             \/ (\E q \in Requests, r \in Ranks : RankFinish(q, r))
             \/ (\E q \in Requests : \E c \in 1..MaxBound : ContextCommit(q, c))
             \/ (\E q \in Requests : RecordFinish(q))
             \/ (\E q \in Requests : Discard(q))
             \/ (\E q \in Requests : Forget(q))
             \/ (\E q \in Requests : Preempt(q))
             \/ LoseEngine \/ RestartEngine
    BY <1>2 DEF IndInv, TypeOK, Admit, Mount, Mapped, Launch, RankFinish, ContextCommit,
                RecordFinish, Discard, Forget, Preempt, LoseEngine, RestartEngine,
                daemonVars, AppendOnlyAction
  <1>5. CASE \E q \in Requests : Lose(q)
    BY <1>5 DEF IndInv, TypeOK, Lose, AppendOnlyAction
  <1>3. CASE (\E q \in Requests, tok \in Tokens : HazardUnlaunchedToken(q, tok))
             \/ (\E q, q2 \in Requests, tok \in Tokens : HazardWrongRequestToken(q, q2, tok))
             \/ (\E q \in Requests : HazardOverwriteToken(q))
    BY <1>3 DEF HazardUnlaunchedToken, HazardWrongRequestToken, HazardOverwriteToken
  <1>4. CASE UNCHANGED vars
    BY <1>4 DEF IndInv, TypeOK, vars, AppendOnlyAction
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF Next

THEOREM AppendOnly == Spec => Q2_TokensAppendOnly
  <1>1. Spec => []IndInv
    BY Invariant
  <1>2. Spec => [][Next]_vars
    BY PTL DEF Spec
  <1>3. []IndInv /\ [][Next]_vars => [][AppendOnlyAction]_vars
    BY NextAppendOnly, PTL
  <1> QED
    BY <1>1, <1>2, <1>3, PTL DEF Q2_TokensAppendOnly

(***************************************************************************)
(* Q5: a record ends once; only an ended record is forgotten.              *)
(***************************************************************************)

LEMMA NextEndsOnce ==
  ASSUME IndInv, [Next]_vars
  PROVE  EndsOnceAction
  <1>1. CASE (\E q \in Requests : \E pSeq \in [1..PromptLen[q] -> Tokens], s \in Seeds, st \in StopChoices :
                Admit(q, pSeq, s, st))
             \/ (\E q \in Requests : Mount(q))
             \/ (\E q \in Requests : \E n \in 1..(PromptLen[q] + MaxGen) : Mapped(q, n))
             \/ (\E q \in Requests : \E b \in 1..MaxBound : Launch(q, b))
             \/ (\E q \in Requests, r \in Ranks : RankFinish(q, r))
             \/ (\E q \in Requests : \E c \in 1..MaxBound : ContextCommit(q, c))
             \/ (\E q \in Requests : RecordFinish(q))
             \/ (\E q \in Requests : Discard(q))
             \/ (\E q \in Requests : Forget(q))
             \/ (\E q \in Requests : Preempt(q))
             \/ (\E q \in Requests : Lose(q))
             \/ LoseEngine \/ RestartEngine
    BY <1>1 DEF IndInv, TypeOK, Admit, Mount, Mapped, Launch, RankFinish, ContextCommit,
                RecordFinish, Discard, Forget, Preempt, Lose, LoseEngine, RestartEngine,
                daemonVars, EndsOnceAction
  <1>4. CASE \/ \E q \in Requests : \E k \in 0..MaxBound : \E toks \in [1..k -> Tokens] :
                  RecordCommitTokens(q, toks)
             \/ \E q \in Requests : \E k \in 1..MaxBound : \E toks \in [1..k -> Tokens] : \E j \in 1..k :
                  RecordStop(q, toks, j)
    BY <1>4 DEF IndInv, TypeOK, RecordCommitTokens, RecordStop, EndsOnceAction
  <1>2. CASE (\E q \in Requests, tok \in Tokens : HazardUnlaunchedToken(q, tok))
             \/ (\E q, q2 \in Requests, tok \in Tokens : HazardWrongRequestToken(q, q2, tok))
             \/ (\E q \in Requests : HazardOverwriteToken(q))
    BY <1>2 DEF HazardUnlaunchedToken, HazardWrongRequestToken, HazardOverwriteToken
  <1>3. CASE UNCHANGED vars
    BY <1>3 DEF vars, EndsOnceAction
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF Next

THEOREM EndsOnce == Spec => Q5_EndsOnce
  <1>1. Spec => []IndInv
    BY Invariant
  <1>2. Spec => [][Next]_vars
    BY PTL DEF Spec
  <1>3. []IndInv /\ [][Next]_vars => [][EndsOnceAction]_vars
    BY NextEndsOnce, PTL
  <1> QED
    BY <1>1, <1>2, <1>3, PTL DEF Q5_EndsOnce
=============================================================================
